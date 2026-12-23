mod cache;
mod changed;
mod discovery;
mod gui;
mod imports;
mod planner;
mod process;
mod progress;
mod pytest_config;
mod reports;
mod runner;
mod scheduler;
mod worker;

use std::env;
use std::ffi::OsString;
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use cache::{
    has_partial_run_flags, load_cache, merge_run_timings, save_cache, scan_pytest_short_flags,
    update_import_costs, update_startup_overhead, update_worker_startup,
};
use changed::discover_changed_tests_with_overrides_and_cache;
use discovery::{
    available_cores, discover_test_files_with_overrides, relative_to_root, split_node_id_target,
};
use gui::{apply_live_display_gui_guard, DisplayEnv};
use planner::{
    choose_workers_and_build_plan, ExecutionPlan, JobsSource, SplitOptions, DEFAULT_SPLIT_THRESHOLD,
};
use process::is_cancelled;
use progress::{ProgressReporter, UnitKind};
use pytest_config::{
    explicit_targets_would_discover_foreign_config, join_ini_args,
    load_fast_pytest_config_with_source, load_pytest_config_with_overrides,
    load_pytest_config_with_overrides_and_source, split_ini_args, PytestOverrides,
};
use reports::{extract_coverage_config_sources, extract_junitxml_arg, extract_junitxml_sources};
use runner::{
    dynamic_plan_fallback, has_fail_fast_flag, resolve_dynamic_dispatch, run_plan, DynamicDispatch,
    PytestCmd, RunConfig, RunOutcome, ShardResult,
};
use scheduler::{resolve_scheduler_mode, SchedulerMode, SchedulerSelection};
use worker::{pytest_cmd_extra_args, with_pytest_cmd_extra_args};

#[derive(Debug)]
struct CliOptions {
    root: PathBuf,
    search_paths: Vec<PathBuf>,
    explicit_jobs: Option<(usize, JobsSource)>,
    changed: bool,
    base_ref: Option<String>,
    serial_patterns: Vec<String>,
    pytest_cmd: Option<PytestCmd>,
    cache_file: PathBuf,
    use_cache: bool,
    junit_output: Option<PathBuf>,
    split_options: SplitOptions,
    scheduler: SchedulerMode,
    dry_run: bool,
    verbose: bool,
    extra_pytest_args: Vec<String>,
    cached_pyproject: Option<String>,
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(err) => {
            if is_cancelled() {
                eprintln!("fast-pytest: interrupted");
                ExitCode::from(130)
            } else {
                eprintln!("fast-pytest: error: {err}");
                ExitCode::from(2)
            }
        }
    }
}

fn empty_discovery_exit_code(changed_mode: bool) -> ExitCode {
    if changed_mode {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(RunOutcome::NoTests.exit_code())
    }
}

fn run() -> Result<ExitCode, String> {
    let Some(opts) = parse_args()? else {
        return Ok(ExitCode::SUCCESS);
    };

    let plan_start = Instant::now();
    let pytest_overrides = PytestOverrides::from_cli_args(&opts.extra_pytest_args);
    let mut tests = if opts.changed {
        discover_changed_tests_with_overrides_and_cache(
            &opts.root,
            &opts.search_paths,
            &opts.serial_patterns,
            opts.base_ref.as_deref(),
            &opts.cache_file,
            opts.cached_pyproject.as_deref(),
            &pytest_overrides,
            opts.use_cache,
        )?
    } else {
        discover_test_files_with_overrides(
            &opts.root,
            &opts.search_paths,
            &opts.serial_patterns,
            opts.cached_pyproject.as_deref(),
            &pytest_overrides,
        )?
    };

    if tests.is_empty() {
        if opts.changed {
            println!("fast-pytest: no affected test files to run.");
        } else {
            println!("fast-pytest: no matching test files found.");
        }
        if !opts.dry_run {
            if let Some(ref junit_output) = opts.junit_output {
                reports::write_merged_junit_xml(&[], junit_output)?;
            }
        }
        return Ok(empty_discovery_exit_code(opts.changed));
    }

    let gui_guard = apply_live_display_gui_guard(&mut tests, &DisplayEnv::from_process_env());

    let mut timing_cache = if opts.use_cache {
        load_cache(&opts.cache_file)
    } else {
        Default::default()
    };

    let cores = available_cores();
    let (worker_selection, plan) = choose_workers_and_build_plan(
        &tests,
        &timing_cache,
        opts.explicit_jobs,
        cores,
        cfg!(windows),
        opts.split_options,
    );
    let plan_ms = plan_start.elapsed().as_secs_f64() * 1000.0;
    let scheduler_selection = resolve_scheduler_mode(
        opts.scheduler,
        &tests,
        &timing_cache,
        &plan,
        worker_selection.jobs,
    );

    let mut resolved_pytest_cmd = opts.pytest_cmd;
    let mut dynamic_dispatch = if scheduler_selection.mode == SchedulerMode::Dynamic {
        if let Some(reason) = dynamic_plan_fallback(&plan) {
            DynamicDispatch::Fallback(reason)
        } else {
            let cmd = resolved_pytest_cmd.get_or_insert_with(|| detect_pytest_cmd(&opts.root));
            resolve_dynamic_dispatch(scheduler_selection.mode, &plan, cmd)
        }
    } else {
        DynamicDispatch::NotRequested
    };
    let dynamic_fallback = match &dynamic_dispatch {
        DynamicDispatch::Fallback(reason) => Some(*reason),
        DynamicDispatch::Enabled(_) | DynamicDispatch::NotRequested => None,
    };
    let dynamic_enabled = matches!(dynamic_dispatch, DynamicDispatch::Enabled(_));

    println!(
        "{}",
        format_plan_summary(tests.len(), &plan, dynamic_enabled, plan_ms)
    );
    if let Some(notice) = gui_guard.format_notice() {
        println!("{notice}");
    }

    if opts.dry_run || opts.verbose {
        println!("  workers: {}", worker_selection.describe());
        println!(
            "  scheduler: {}",
            format_scheduler_description(&scheduler_selection, dynamic_fallback)
        );
        print!("{}", format_plan_details(&plan, dynamic_enabled));
        if opts.dry_run {
            return Ok(ExitCode::SUCCESS);
        }
    }

    let mut pytest_cmd = resolved_pytest_cmd.unwrap_or_else(|| detect_pytest_cmd(&opts.root));

    let env_addopts_raw = env::var("PYTEST_ADDOPTS").ok();
    let env_addopts_args = env_addopts_raw
        .as_deref()
        .map(split_ini_args)
        .unwrap_or_default();
    let cmd_pytest_args = pytest_cmd_extra_args(&pytest_cmd);
    let mut combined_cli_args = Vec::with_capacity(
        env_addopts_args.len() + cmd_pytest_args.len() + opts.extra_pytest_args.len(),
    );
    combined_cli_args.extend(env_addopts_args.iter().cloned());
    combined_cli_args.extend(cmd_pytest_args.iter().cloned());
    combined_cli_args.extend(opts.extra_pytest_args.iter().cloned());
    let combined_overrides = PytestOverrides::from_cli_args(&combined_cli_args);
    let (effective_cfg, selected_root_config) = load_pytest_config_with_overrides_and_source(
        &opts.root,
        opts.cached_pyproject.as_deref(),
        &combined_overrides,
    );
    let effective_addopts = effective_cfg.addopts;

    // Effective pytest argument sources in evaluation order: config addopts (including
    // `-o addopts=...` overrides), PYTEST_ADDOPTS, embedded `pytest_cmd` args, forwarded `--`
    // args. Isolate coverage/JUnit flags across all of them (#153).
    let sources = vec![
        effective_addopts.clone(),
        env_addopts_args.clone(),
        cmd_pytest_args.clone(),
        opts.extra_pytest_args.clone(),
    ];
    let (extracted_junit, sources_after_junit) = extract_junitxml_sources(&sources)?;
    let junit_output = opts
        .junit_output
        .or_else(|| extracted_junit.map(|p| resolve_path(Path::new(&p), &opts.root)));
    let (coverage, mut sanitized_sources) = extract_coverage_config_sources(&sources_after_junit);
    let forwarded_after = sanitized_sources.pop().unwrap_or_default();
    let cmd_after = sanitized_sources.pop().unwrap_or_default();
    let env_after = sanitized_sources.pop().unwrap_or_default();
    let addopts_after = sanitized_sources.pop().unwrap_or_default();

    if cmd_after != cmd_pytest_args {
        pytest_cmd = with_pytest_cmd_extra_args(&pytest_cmd, cmd_after.clone());
        if matches!(dynamic_dispatch, DynamicDispatch::Enabled(_)) {
            dynamic_dispatch = resolve_dynamic_dispatch(SchedulerMode::Dynamic, &plan, &pytest_cmd);
        }
    }
    let pytest_addopts_env = if env_addopts_raw.is_some() && env_after != env_addopts_args {
        Some(join_ini_args(&env_after))
    } else {
        None
    };

    let preparse_sources = [
        env_after.as_slice(),
        cmd_after.as_slice(),
        forwarded_after.as_slice(),
    ];
    let mut shard_extra_args = build_pytest_config_pin_args(
        &opts.root,
        tests.iter().map(|t| t.key.as_str()),
        &combined_overrides,
        selected_root_config.as_deref(),
        &preparse_sources,
        &addopts_after,
    );
    shard_extra_args.extend(forwarded_after);
    if addopts_after != effective_addopts {
        shard_extra_args.push("-o".to_string());
        shard_extra_args.push(format!("addopts={}", join_ini_args(&addopts_after)));
    }
    if coverage.is_some() {
        shard_extra_args.push("--cov-report=".to_string());
    }

    let extra_flag_sources = collect_extra_pytest_flag_sources(
        &opts.root,
        opts.cached_pyproject.as_deref(),
        &opts.extra_pytest_args,
        &pytest_cmd,
        env_addopts_raw.as_deref(),
    );
    let fail_fast = flag_sources_match(&extra_flag_sources, &shard_extra_args, has_fail_fast_flag);
    let record_timings = opts.use_cache
        && !flag_sources_match(
            &extra_flag_sources,
            &shard_extra_args,
            has_partial_run_flags,
        );

    let explicit_files: Vec<String> = opts
        .search_paths
        .iter()
        .filter(|p| p.is_file())
        .map(|p| match relative_to_root(&opts.root, p) {
            Some(rel) => opts.root.join(rel.as_ref()),
            None => p.clone(),
        })
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    let config = RunConfig {
        root: opts.root.clone(),
        pytest_cmd,
        extra_args: shard_extra_args,
        record_timings,
        junit_output,
        coverage,
        fail_fast,
        scheduler: if dynamic_enabled {
            SchedulerMode::Dynamic
        } else {
            SchedulerMode::Static
        },
        explicit_files,
        pytest_addopts_env,
    };

    let verbose = opts.verbose;
    let total_workers = plan.parallel_buckets.len() + usize::from(plan.has_gui_lane());
    let (total_units, unit_kind) = if dynamic_enabled {
        (
            plan.work_units.len() + usize::from(plan.has_gui_lane()),
            UnitKind::Units,
        )
    } else {
        (total_workers, UnitKind::Shards)
    };
    let progress = ProgressReporter::start_if_tty(total_workers, total_units, unit_kind);
    let summary = run_plan(
        &plan,
        &config,
        Some(&dynamic_dispatch),
        Some(&progress),
        |sr| progress.suspend(|| print_shard_result(sr, verbose)),
    )?;
    progress.finish();

    if record_timings
        && (!summary.updated_timings.is_empty()
            || !summary.updated_test_timings.is_empty()
            || !summary.worker_startups.is_empty()
            || !summary.startup_overheads.is_empty()
            || !summary.collection_samples.is_empty())
    {
        merge_run_timings(
            &mut timing_cache,
            &summary.updated_timings,
            &summary.updated_test_timings,
        );
        update_worker_startup(&mut timing_cache, &summary.worker_startups);
        update_startup_overhead(&mut timing_cache, &summary.startup_overheads);
        update_import_costs(&mut timing_cache, &summary.collection_samples);
        if let Err(e) = save_cache(&opts.cache_file, &timing_cache) {
            eprintln!("fast-pytest: warning: {e}");
        }
    }

    if let Some(counts_str) = summary.counts.format_summary() {
        println!(
            "fast-pytest: {} ({counts_str}) in {:.2}s wall time",
            summary.outcome.verdict(),
            summary.wall_elapsed.as_secs_f64()
        );
    } else {
        println!(
            "fast-pytest: {} in {:.2}s wall time",
            summary.outcome.verdict(),
            summary.wall_elapsed.as_secs_f64()
        );
    }

    Ok(ExitCode::from(summary.outcome.exit_code()))
}

/// Pin pytest's config-file/rootdir selection on worker invocations.
///
/// Workers receive explicit test file targets, so without pinning pytest may walk up
/// from each target and pick a nested config (e.g. `tests/pytest.ini`) or an ancestor
/// config instead of the root config that fast-pytest parsed. When no root config exists,
/// only force pytest's no-config mode if explicit targets would otherwise discover a
/// foreign config.
fn build_pytest_config_pin_args<'a>(
    root: &Path,
    tests: impl IntoIterator<Item = &'a str>,
    combined_overrides: &PytestOverrides,
    selected_root_config: Option<&str>,
    preparse_sources: &[&[String]],
    configured_addopts: &[String],
) -> Vec<String> {
    if combined_overrides.config_file.is_some() {
        return Vec::new();
    }
    if let Some(filename) = selected_root_config {
        return vec![
            "-c".to_string(),
            root.join(filename).to_string_lossy().into_owned(),
        ];
    }
    if !explicit_targets_would_discover_foreign_config(root, tests) {
        return Vec::new();
    }
    let mut args = vec![
        "-c".to_string(),
        if cfg!(windows) {
            "NUL".to_string()
        } else {
            "/dev/null".to_string()
        },
    ];
    let rootdir_override = last_pytest_long_option_value(preparse_sources, "--rootdir");
    if rootdir_override.is_none() {
        args.push(format!("--rootdir={}", root.display()));
    }
    let has_confcutdir_override = preparse_sources_use_option(preparse_sources, "--confcutdir")
        || last_pytest_long_option_value(&[configured_addopts], "--confcutdir").is_some();
    if !has_confcutdir_override {
        let confcutdir = rootdir_override
            .as_deref()
            .map(str::to_owned)
            .unwrap_or_else(|| root.to_string_lossy().into_owned());
        args.push(format!("--confcutdir={confcutdir}"));
    }
    args
}

fn preparse_sources_use_option(sources: &[&[String]], long_name: &str) -> bool {
    last_pytest_long_option_value(sources, long_name).is_some()
}

/// Return the last value for a long pytest option (`--name value` or `--name=value`)
/// across the given argument sources in evaluation order.
fn last_pytest_long_option_value(sources: &[&[String]], long_name: &str) -> Option<String> {
    let mut value = None;
    for args in sources {
        let mut iter = args.iter();
        while let Some(arg) = iter.next() {
            let s = arg.as_str();
            if s == "--" {
                break;
            }
            if s == "-o" || s == "--override-ini" {
                iter.next();
                continue;
            }
            if s == long_name {
                if let Some(next) = iter.next() {
                    value = Some(next.clone());
                }
                continue;
            }
            if let Some(rest) = s.strip_prefix(long_name).and_then(|r| r.strip_prefix('=')) {
                value = Some(rest.to_string());
                continue;
            }
            if scan_pytest_short_flags(s).consumes_next {
                iter.next();
            }
        }
    }
    value
}

fn collect_extra_pytest_flag_sources(
    root: &Path,
    cached_pyproject: Option<&str>,
    forwarded: &[String],
    pytest_cmd: &PytestCmd,
    env_addopts: Option<&str>,
) -> Vec<Vec<String>> {
    let mut sources = vec![forwarded.to_vec()];
    let cmd_args = pytest_cmd_extra_args(pytest_cmd);
    if !cmd_args.is_empty() {
        sources.push(cmd_args);
    }
    let overrides = PytestOverrides::from_cli_args(forwarded);
    let cfg = load_pytest_config_with_overrides(root, cached_pyproject, &overrides);
    if !cfg.addopts.is_empty() {
        sources.push(cfg.addopts);
    }
    if let Some(raw) = env_addopts.map(str::trim).filter(|s| !s.is_empty()) {
        sources.push(split_ini_args(raw));
    }
    sources
}

fn flag_sources_match(
    sources: &[Vec<String>],
    shard_extra_args: &[String],
    predicate: fn(&[String]) -> bool,
) -> bool {
    sources.iter().any(|args| predicate(args)) || predicate(shard_extra_args)
}

fn format_scheduler_description(
    selection: &SchedulerSelection,
    fallback_reason: Option<&str>,
) -> String {
    match fallback_reason {
        Some(reason) if selection.reason == "explicit" || selection.reason.is_empty() => {
            format!("static (fallback from dynamic: {reason})")
        }
        Some(reason) => {
            format!(
                "static (fallback from dynamic: {reason}; {})",
                selection.reason
            )
        }
        None => selection.describe(),
    }
}

fn format_plan_summary(
    file_count: usize,
    plan: &ExecutionPlan,
    dynamic_enabled: bool,
    plan_ms: f64,
) -> String {
    let split_note = if plan.split_files > 0 {
        format!(
            " ({} split into {} tests)",
            plan.split_files, plan.split_test_count
        )
    } else {
        String::new()
    };
    let gui_lane_count = format_gui_lane_count(plan);
    let parallel_note = if plan.parallel_buckets.is_empty() && plan.has_gui_lane() {
        format!("into 1 gui lane ({gui_lane_count})")
    } else if dynamic_enabled {
        format!("across {} dynamic worker(s)", plan.parallel_buckets.len())
    } else {
        format!("into {} parallel shard(s)", plan.parallel_buckets.len())
    };
    let gui_note = if !plan.parallel_buckets.is_empty() && plan.has_gui_lane() {
        format!(" + 1 gui lane ({gui_lane_count})")
    } else {
        String::new()
    };
    let serial_note = if plan.serial_files.is_empty() {
        String::new()
    } else {
        format!(" + {} serial file(s)", plan.serial_files.len())
    };
    format!(
        "fast-pytest: planned {file_count} test file(s){split_note} {parallel_note}{gui_note}{serial_note} in {plan_ms:.1} ms"
    )
}

fn format_gui_lane_count(plan: &ExecutionPlan) -> String {
    if plan.gui_folded_files.is_empty() {
        format!("{} file(s)", plan.gui_files.len())
    } else {
        format!(
            "{} gui + {} non-gui file(s)",
            plan.gui_files.len(),
            plan.gui_folded_files.len()
        )
    }
}

fn format_plan_details(plan: &ExecutionPlan, dynamic_enabled: bool) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    if dynamic_enabled {
        let unit_label = if plan.work_units.iter().any(|u| u.target.contains("::")) {
            "items"
        } else {
            "files"
        };
        let _ = writeln!(
            out,
            "  work queue ({} {unit_label} across {} dynamic workers, LPT order; pulled at runtime):",
            plan.work_units.len(),
            plan.parallel_buckets.len()
        );
        for unit in &plan.work_units {
            let _ = writeln!(
                out,
                "    - {} (est {:.2}s, affinity: {})",
                unit.target,
                unit.estimated_secs,
                unit.affinity_summary()
            );
        }
    } else {
        for b in &plan.parallel_buckets {
            let unit_label = if b.files.iter().any(|f| f.contains("::")) {
                "items"
            } else {
                "files"
            };
            let import_note = if b.import_overhead_secs >= 0.01 {
                format!(" + {:.2}s imports", b.import_overhead_secs)
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "  shard-{} ({} {unit_label}, est {:.2}s{import_note}, affinity: {}):",
                b.id,
                b.files.len(),
                b.estimated_secs,
                b.affinity_groups.join(", ")
            );
            for f in &b.files {
                let _ = writeln!(out, "    - {f}");
            }
        }
    }
    if plan.has_gui_lane() {
        let _ = writeln!(out, "  gui lane ({}):", format_gui_lane_count(plan));
        for f in &plan.gui_files {
            let _ = writeln!(out, "    - {f}");
        }
        for f in &plan.gui_folded_files {
            let _ = writeln!(out, "    - {f} (folded non-gui)");
        }
    }
    if !plan.serial_files.is_empty() {
        let _ = writeln!(out, "  serial ({} files):", plan.serial_files.len());
        for f in &plan.serial_files {
            let _ = writeln!(out, "    - {f}");
        }
    }
    out
}

fn print_shard_result(sr: &ShardResult, verbose: bool) {
    println!(
        "[{}] {} ({:.2}s)",
        sr.outcome.shard_label(),
        sr.label,
        sr.elapsed.as_secs_f64()
    );
    if sr.outcome.is_failure() || verbose {
        if !sr.stdout.trim().is_empty() {
            println!("{}", sr.stdout.trim_end());
        }
        if !sr.stderr.trim().is_empty() {
            eprintln!("{}", sr.stderr.trim_end());
        }
    } else if let Some(last_line) = sr.stdout.lines().rev().find(|l| !l.trim().is_empty()) {
        println!("  {}", last_line.trim());
    }
    let _ = io::stdout().flush();
}

fn find_venv_pytest(venv_dir: &Path) -> Option<PathBuf> {
    let candidates = if cfg!(windows) {
        [
            venv_dir.join("Scripts").join("pytest.exe"),
            venv_dir.join("Scripts").join("pytest"),
        ]
    } else {
        [
            venv_dir.join("bin").join("pytest"),
            venv_dir.join("bin").join("pytest.exe"),
        ]
    };
    candidates.into_iter().find(|p| p.is_file())
}

fn command_exists_on_path(name: &str) -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    let exe_name;
    let candidates: [&str; 2] = if cfg!(windows) && !name.ends_with(".exe") {
        exe_name = format!("{name}.exe");
        [exe_name.as_str(), name]
    } else {
        [name, name]
    };
    for dir in env::split_paths(&path_var) {
        if candidates.iter().any(|c| dir.join(c).is_file()) {
            return true;
        }
    }
    false
}

fn detect_pytest_cmd(root: &Path) -> PytestCmd {
    // 1. Prefer an existing project-local virtual environment to avoid uv re-sync races
    //    and spawn overhead across parallel workers.
    for venv_name in [".venv", "venv"] {
        if let Some(bin) = find_venv_pytest(&root.join(venv_name)) {
            return PytestCmd::new(bin, Vec::new());
        }
    }

    // 2. Respect an already-activated VIRTUAL_ENV if it provides pytest.
    if let Ok(active_venv) = env::var("VIRTUAL_ENV") {
        if !active_venv.trim().is_empty() {
            if let Some(bin) = find_venv_pytest(Path::new(&active_venv)) {
                return PytestCmd::new(bin, Vec::new());
            }
        }
    }

    // 3. Only use `uv run --no-sync pytest` for actual uv-managed projects (uv.lock present).
    if root.join("uv.lock").is_file() && command_exists_on_path("uv") {
        return PytestCmd::new(
            "uv",
            vec![
                "run".to_string(),
                "--no-sync".to_string(),
                "pytest".to_string(),
            ],
        );
    }

    PytestCmd::new("pytest", Vec::new())
}

fn resolve_path(path: &Path, base: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    };
    let mut normalized = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(
                    normalized.components().next_back(),
                    Some(Component::Normal(_))
                ) {
                    normalized.pop();
                }
            }
            other => normalized.push(other),
        }
    }
    normalized
}

fn resolve_root(raw: &Path, cwd: &Path) -> Result<PathBuf, String> {
    let resolved = resolve_path(raw, cwd);
    if !resolved.is_dir() {
        return Err(format!(
            "root path does not exist or is not a directory: {}",
            resolved.display()
        ));
    }
    Ok(resolved)
}

fn parse_args() -> Result<Option<CliOptions>, String> {
    let cwd = env::current_dir().map_err(|e| format!("failed to get cwd: {e}"))?;
    parse_args_from_os(env::args_os().skip(1), &cwd)
}

fn parse_args_from_os<I>(args: I, cwd: &Path) -> Result<Option<CliOptions>, String>
where
    I: IntoIterator<Item = OsString>,
{
    let mut strings = Vec::new();
    for arg in args {
        let arg = arg.into_string().map_err(|bad| {
            format!(
                "command-line argument is not valid Unicode: {}",
                bad.to_string_lossy()
            )
        })?;
        strings.push(arg);
    }
    parse_args_from(strings, cwd)
}

fn parse_args_from<I>(args: I, cwd: &Path) -> Result<Option<CliOptions>, String>
where
    I: IntoIterator<Item = String>,
{
    let mut args = args.into_iter();
    let mut raw_root = cwd.to_path_buf();
    let mut search_paths = Vec::new();
    let mut cli_jobs: Option<usize> = None;
    let mut changed = false;
    let mut base_ref = None;
    let mut cli_serial_patterns = Vec::new();
    let mut cli_pytest_cmd = None;
    let mut cache_file_override: Option<PathBuf> = None;
    let mut cli_no_cache = false;
    let mut cli_no_split = false;
    let mut cli_split_threshold: Option<f64> = None;
    let mut cli_scheduler: Option<SchedulerMode> = None;
    let mut junit_output_override: Option<PathBuf> = None;
    let mut dry_run = false;
    let mut verbose = false;
    let mut extra_pytest_args = Vec::new();

    while let Some(arg) = args.next() {
        if arg == "--" {
            extra_pytest_args.extend(args);
            break;
        }
        if let Some(raw) = arg.strip_prefix("-j").filter(|r| !r.is_empty()) {
            let val = raw.strip_prefix('=').unwrap_or(raw);
            cli_jobs = Some(parse_jobs_value(val)?);
            continue;
        }

        let (flag, inline_val) = if arg.starts_with("--") {
            match arg.split_once('=') {
                Some((f, v)) => (f, Some(v)),
                None => (arg.as_str(), None),
            }
        } else {
            (arg.as_str(), None)
        };

        match flag {
            "-h" | "--help" if inline_val.is_none() => {
                print_help();
                return Ok(None);
            }
            "-V" | "--version" if inline_val.is_none() => {
                println!("{}", version_string());
                return Ok(None);
            }
            "-j" | "--jobs" => {
                let val = take_flag_value("--jobs", inline_val, &mut args)?;
                cli_jobs = Some(parse_jobs_value(&val)?);
            }
            "--root" => {
                let val = take_flag_value("--root", inline_val, &mut args)?;
                raw_root = PathBuf::from(val);
            }
            "--changed" if inline_val.is_none() => {
                changed = true;
            }
            "--base" => {
                let val = take_flag_value("--base", inline_val, &mut args)?;
                changed::validate_base_ref(&val)?;
                base_ref = Some(val);
                changed = true;
            }
            "--serial-pattern" => {
                let val = take_flag_value("--serial-pattern", inline_val, &mut args)?;
                cli_serial_patterns.push(val);
            }
            "--pytest" => {
                let val = take_flag_value("--pytest", inline_val, &mut args)?;
                cli_pytest_cmd = Some(parse_pytest_cmd(&val)?);
            }
            "--cache-file" => {
                let val = take_flag_value("--cache-file", inline_val, &mut args)?;
                cache_file_override = Some(PathBuf::from(val));
            }
            "--no-cache" if inline_val.is_none() => {
                cli_no_cache = true;
            }
            "--no-split" if inline_val.is_none() => {
                cli_no_split = true;
            }
            "--split-threshold" => {
                let val = take_flag_value("--split-threshold", inline_val, &mut args)?;
                cli_split_threshold = Some(parse_split_threshold(&val)?);
            }
            "--scheduler" => {
                let val = take_flag_value("--scheduler", inline_val, &mut args)?;
                cli_scheduler = Some(parse_scheduler_mode(&val)?);
            }
            "--static" if inline_val.is_none() => {
                cli_scheduler = Some(SchedulerMode::Static);
            }
            "--dynamic" if inline_val.is_none() => {
                cli_scheduler = Some(SchedulerMode::Dynamic);
            }
            "--junitxml" | "--junit-xml" => {
                let val = take_flag_value(flag, inline_val, &mut args)?;
                junit_output_override = Some(PathBuf::from(val));
            }
            "--dry-run" if inline_val.is_none() => {
                dry_run = true;
            }
            "-v" | "--verbose" if inline_val.is_none() => {
                verbose = true;
            }
            _ if arg.starts_with('-') => {
                return Err(format!(
                    "unknown option '{arg}' (pass extra pytest flags after `--`)"
                ));
            }
            _ => {
                let (path_part, node_suffix) = split_node_id_target(&arg);
                let resolved = resolve_path(Path::new(path_part), cwd);
                if let Some(node_suffix) = node_suffix {
                    search_paths.push(PathBuf::from(format!(
                        "{}{}",
                        resolved.to_string_lossy(),
                        node_suffix
                    )));
                } else {
                    search_paths.push(resolved);
                }
            }
        }
    }

    let (forwarded_junit, extra_pytest_args) = extract_junitxml_arg(&extra_pytest_args)?;
    let root = resolve_root(&raw_root, cwd)?;
    let (project_cfg, cached_pyproject) = load_fast_pytest_config_with_source(&root)?;

    let explicit_jobs = cli_jobs
        .map(|j| (j, JobsSource::Cli))
        .or_else(|| project_cfg.jobs.map(|j| (j, JobsSource::Config)));

    let mut serial_patterns = project_cfg.serial_patterns;
    serial_patterns.extend(cli_serial_patterns);

    let pytest_cmd = match cli_pytest_cmd {
        Some(cmd) => Some(cmd),
        None => match project_cfg.pytest {
            Some(raw) => Some(parse_pytest_cmd(&raw)?),
            None => None,
        },
    };

    let cache_file = match cache_file_override {
        Some(path) => resolve_path(&path, cwd),
        None => match project_cfg.cache_file {
            Some(cfg_path) => resolve_path(Path::new(&cfg_path), &root),
            None => root.join(".fast-pytest-cache.json"),
        },
    };

    let use_cache = if cli_no_cache {
        false
    } else {
        !project_cfg.no_cache.unwrap_or(false)
    };

    let junit_output = match junit_output_override {
        Some(path) => Some(resolve_path(&path, cwd)),
        None => match project_cfg.junitxml {
            Some(cfg_path) => Some(resolve_path(Path::new(&cfg_path), &root)),
            None => forwarded_junit.map(|p| resolve_path(Path::new(&p), &root)),
        },
    };

    let split_options = SplitOptions {
        enabled: if cli_no_split {
            false
        } else {
            project_cfg.split_outliers.unwrap_or(true)
        },
        threshold: cli_split_threshold
            .or(project_cfg.split_threshold)
            .unwrap_or(DEFAULT_SPLIT_THRESHOLD),
    };

    let scheduler = cli_scheduler.or(project_cfg.scheduler).unwrap_or_default();

    Ok(Some(CliOptions {
        root,
        search_paths,
        explicit_jobs,
        changed,
        base_ref,
        serial_patterns,
        pytest_cmd,
        cache_file,
        use_cache,
        junit_output,
        split_options,
        scheduler,
        dry_run,
        verbose,
        extra_pytest_args,
        cached_pyproject,
    }))
}

fn take_flag_value<I>(flag: &str, inline_val: Option<&str>, args: &mut I) -> Result<String, String>
where
    I: Iterator<Item = String>,
{
    let val = match inline_val {
        Some(v) => v.to_string(),
        None => {
            let next = args
                .next()
                .ok_or_else(|| format!("missing value for {flag}"))?;
            if next.starts_with('-') {
                return Err(format!("missing value for {flag}"));
            }
            next
        }
    };
    if val.trim().is_empty() {
        return Err(format!("missing value for {flag}"));
    }
    Ok(val)
}

fn parse_jobs_value(val: &str) -> Result<usize, String> {
    let jobs = val
        .parse::<usize>()
        .map_err(|_| format!("invalid --jobs value: {val}"))?;
    if jobs == 0 {
        return Err("--jobs must be at least 1".to_string());
    }
    Ok(jobs)
}

fn parse_split_threshold(val: &str) -> Result<f64, String> {
    let threshold = val
        .parse::<f64>()
        .map_err(|_| format!("invalid --split-threshold value: {val}"))?;
    if !threshold.is_finite() || threshold < 1.0 {
        return Err("--split-threshold must be >= 1.0".to_string());
    }
    Ok(threshold)
}

fn parse_scheduler_mode(val: &str) -> Result<SchedulerMode, String> {
    SchedulerMode::parse(val).ok_or_else(|| {
        format!("invalid --scheduler value: {val} (expected \"auto\", \"dynamic\", or \"static\")")
    })
}

fn parse_pytest_cmd(raw: &str) -> Result<PytestCmd, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("--pytest command cannot be empty".to_string());
    }
    // If the entire value points to an existing executable (e.g. a path containing spaces),
    // use it directly without splitting.
    if Path::new(trimmed).is_file() {
        return Ok(PytestCmd::new(trimmed, Vec::new()));
    }

    let parts = split_command_line(trimmed)?;
    let mut iter = parts.into_iter();
    let Some(program) = iter.next() else {
        return Err("--pytest command cannot be empty".to_string());
    };
    if program.trim().is_empty() {
        return Err("--pytest command cannot be empty".to_string());
    }
    Ok(PytestCmd::new(program, iter.collect()))
}

fn split_command_line(input: &str) -> Result<Vec<String>, String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        match quote {
            Some(q) => {
                if ch == '\\' && q == '"' && matches!(chars.peek(), Some('"' | '\\')) {
                    if let Some(escaped) = chars.next() {
                        current.push(escaped);
                    }
                } else if ch == q {
                    quote = None;
                } else {
                    current.push(ch);
                }
            }
            None => match ch {
                '"' | '\'' => {
                    quote = Some(ch);
                    in_token = true;
                }
                c if c.is_whitespace() => {
                    if in_token {
                        tokens.push(std::mem::take(&mut current));
                        in_token = false;
                    }
                }
                c => {
                    current.push(c);
                    in_token = true;
                }
            },
        }
    }

    if quote.is_some() {
        return Err("unclosed quote in --pytest command".to_string());
    }
    if in_token {
        tokens.push(current);
    }

    Ok(tokens)
}

fn version_string() -> &'static str {
    concat!("fast-pytest ", env!("CARGO_PKG_VERSION"))
}

fn print_help() {
    println!(
        "\
fast-pytest - Smart parallel pytest runner (import-affinity + LPT bucketing)

USAGE:
  fast-pytest [OPTIONS] [PATHS...] [-- <PYTEST_ARGS>...]

OPTIONS:
  -j, --jobs <N>             Number of parallel pytest workers (default: auto-tuned from cache)
      --root <DIR>           Project root directory (default: current directory)
      --changed              Only run tests affected by uncommitted Git changes
      --base <REF>           Implies --changed; also include changes since <REF>...HEAD
      --serial-pattern <PAT> Glob pattern for tests that must run serially (repeatable)
      --pytest <CMD>         Override pytest command (e.g. \"python -m pytest\" or \"uv run pytest\")
      --cache-file <PATH>    Path to timing cache JSON (default: <root>/.fast-pytest-cache.json)
      --no-cache             Disable reading/writing the timing cache
      --no-split             Disable splitting slow outlier files into individual test node IDs
      --split-threshold <F>  Outlier multiplier over target shard time to trigger splitting (default: 1.25)
      --scheduler <MODE>     Parallel scheduling mode: auto (default), dynamic, or static
      --static               Force classic static pre-assigned shards (alias for --scheduler static)
      --dynamic              Force dynamic work-stealing workers (alias for --scheduler dynamic)
      --junitxml <PATH>      Write a merged JUnit XML report across all shards
      --dry-run              Print planned shards and exit without running pytest
  -v, --verbose              Show full shard output even on passing shards
  -V, --version              Show version information and exit
  -h, --help                 Show this help message

NOTES:
  - Project defaults can be configured under [tool.fast-pytest] in pyproject.toml
    (jobs, serial_patterns, cache_file, no_cache, junitxml, pytest, split_outliers, split_threshold, scheduler).
  - Tests decorated with @pytest.mark.serial or matching --serial-pattern run in a dedicated
    serial lane after parallel shards, preventing file-lock collisions (e.g. shared Excel files).
  - Passing --cov after `--` isolates COVERAGE_FILE per shard and combines coverage at the end.
  - Passing -x / --exitfirst / --maxfail=1 after `--` cancels sibling shards on first failure.
  - Each worker receives PYTEST_SHARD_ID and PYTEST_SHARD_COUNT environment variables."
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn make_temp_dir() -> crate::process::TempDir {
        crate::process::TempDir::create().expect("create test temp dir")
    }

    #[test]
    fn resolve_path_should_absolutize_and_normalize_dot_segments() {
        let base = if cfg!(windows) {
            PathBuf::from(r"D:\workspace\repo\sub")
        } else {
            PathBuf::from("/workspace/repo/sub")
        };

        let resolved = resolve_path(Path::new("../backend/./tests/.."), &base);
        let expected = if cfg!(windows) {
            PathBuf::from(r"D:\workspace\repo\backend")
        } else {
            PathBuf::from("/workspace/repo/backend")
        };
        assert_eq!(resolved, expected);
        assert!(resolved.is_absolute());
        assert!(!resolved.to_string_lossy().starts_with(r"\\?\"));
    }

    #[test]
    fn parse_args_from_should_normalize_relative_root_and_cache_file() {
        let tmp = make_temp_dir();
        let backend = tmp.path().join("backend");
        fs::create_dir_all(&backend).unwrap();

        let opts = parse_args_from(
            [
                "--root".to_string(),
                "./backend".to_string(),
                "--cache-file".to_string(),
                "backend/.custom-cache.json".to_string(),
            ],
            tmp.path(),
        )
        .unwrap()
        .expect("expected CliOptions");

        assert!(opts.root.is_absolute());
        assert_eq!(opts.root, resolve_path(Path::new("backend"), tmp.path()));
        assert!(opts.cache_file.is_absolute());
        assert_eq!(
            opts.cache_file.strip_prefix(&opts.root).unwrap(),
            Path::new(".custom-cache.json")
        );
    }

    #[test]
    fn parse_args_from_should_reject_missing_root_directory() {
        let tmp = make_temp_dir();
        let err = parse_args_from(
            ["--root".to_string(), "does-not-exist".to_string()],
            tmp.path(),
        )
        .expect_err("expected error for missing --root");

        assert!(
            err.contains("root path does not exist or is not a directory"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn detect_pytest_cmd_should_return_absolute_venv_path_for_normalized_root() {
        let tmp = make_temp_dir();
        let backend = tmp.path().join("backend");
        let venv_pytest = if cfg!(windows) {
            backend.join(".venv").join("Scripts").join("pytest.exe")
        } else {
            backend.join(".venv").join("bin").join("pytest")
        };
        fs::create_dir_all(venv_pytest.parent().unwrap()).unwrap();
        fs::write(&venv_pytest, "").unwrap();

        let opts = parse_args_from(["--root".to_string(), "backend".to_string()], tmp.path())
            .unwrap()
            .expect("expected CliOptions");
        let cmd = detect_pytest_cmd(&opts.root);

        assert!(cmd.program.is_absolute());
        assert_eq!(cmd.program, resolve_path(&venv_pytest, tmp.path()));
    }

    #[test]
    fn parse_pytest_cmd_should_support_quoted_paths_with_spaces_and_direct_file_paths() {
        let cmd = parse_pytest_cmd(r#""C:\Program Files\Python312\python.exe" -m pytest"#)
            .expect("parse quoted Windows path");
        assert_eq!(
            cmd.program,
            PathBuf::from(r"C:\Program Files\Python312\python.exe")
        );
        assert_eq!(cmd.args, vec!["-m", "pytest"]);

        let single =
            parse_pytest_cmd("'/opt/my python/bin/python' -m pytest").expect("parse single quotes");
        assert_eq!(single.program, PathBuf::from("/opt/my python/bin/python"));
        assert_eq!(single.args, vec!["-m", "pytest"]);

        let tmp = make_temp_dir();
        let spaced_dir = tmp.path().join("Program Files").join("Python");
        fs::create_dir_all(&spaced_dir).unwrap();
        let exe = spaced_dir.join("pytest.exe");
        fs::write(&exe, "").unwrap();
        let direct =
            parse_pytest_cmd(&exe.to_string_lossy()).expect("parse existing unquoted file path");
        assert_eq!(direct.program, exe);
        assert!(direct.args.is_empty());
    }

    #[test]
    fn parse_args_from_should_support_equals_and_compact_jobs_syntax() {
        let tmp = make_temp_dir();
        let backend = tmp.path().join("backend");
        fs::create_dir_all(&backend).unwrap();

        let opts = parse_args_from(
            [
                "--jobs=6".to_string(),
                "--root=backend".to_string(),
                "--base=main".to_string(),
                "--serial-pattern=*excel*".to_string(),
                "--cache-file=custom.json".to_string(),
                "--pytest=python -m pytest".to_string(),
            ],
            tmp.path(),
        )
        .unwrap()
        .expect("expected CliOptions");

        assert_eq!(opts.explicit_jobs, Some((6, JobsSource::Cli)));
        assert_eq!(opts.root, resolve_path(Path::new("backend"), tmp.path()));
        assert!(opts.changed);
        assert_eq!(opts.base_ref.as_deref(), Some("main"));
        assert_eq!(opts.serial_patterns, vec!["*excel*".to_string()]);
        assert_eq!(
            opts.cache_file,
            resolve_path(Path::new("custom.json"), tmp.path())
        );
        let cmd = opts.pytest_cmd.expect("expected pytest_cmd");
        assert_eq!(cmd.program, PathBuf::from("python"));
        assert_eq!(cmd.args, vec!["-m", "pytest"]);

        let compact = parse_args_from(["-j3".to_string()], tmp.path())
            .unwrap()
            .expect("expected CliOptions for -j3");
        assert_eq!(compact.explicit_jobs, Some((3, JobsSource::Cli)));

        for empty_flag in [
            "--root=",
            "--base=",
            "--serial-pattern=",
            "--cache-file=",
            "--pytest=",
            "--jobs=",
            "-j=",
        ] {
            let err = parse_args_from([empty_flag.to_string()], tmp.path())
                .expect_err(&format!("expected error for {empty_flag}"));
            assert!(
                err.contains("missing value") || err.contains("invalid --jobs"),
                "unexpected error for {empty_flag}: {err}"
            );
        }
        let err = parse_args_from(["--base=--output=/tmp/pwn".to_string()], tmp.path())
            .expect_err("expected leading-dash --base error");
        assert!(
            err.contains("must not start with '-'"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn empty_discovery_exit_code_should_be_5_outside_changed_mode_and_0_in_changed_mode() {
        assert_eq!(empty_discovery_exit_code(false), ExitCode::from(5));
        assert_eq!(empty_discovery_exit_code(true), ExitCode::SUCCESS);
    }

    #[test]
    fn parse_args_from_should_apply_pyproject_config_and_allow_cli_overrides() {
        let tmp = make_temp_dir();
        let proj = tmp.path().join("proj");
        fs::create_dir_all(&proj).unwrap();
        fs::write(
            proj.join("pyproject.toml"),
            r#"
[tool.fast-pytest]
jobs = 3
serial_patterns = ["*excel*"]
cache_file = ".cache/timings.json"
no_cache = false
junitxml = "reports/junit.xml"
pytest = "python -m pytest"
"#,
        )
        .unwrap();

        // 1. Defaults come from [tool.fast-pytest].
        let opts = parse_args_from(["--root".to_string(), "proj".to_string()], tmp.path())
            .unwrap()
            .expect("expected CliOptions");
        assert_eq!(opts.explicit_jobs, Some((3, JobsSource::Config)));
        assert_eq!(opts.serial_patterns, vec!["*excel*"]);
        assert_eq!(
            opts.cache_file,
            resolve_path(Path::new("proj/.cache/timings.json"), tmp.path())
        );
        assert!(opts.use_cache);
        assert_eq!(
            opts.junit_output,
            Some(resolve_path(
                Path::new("proj/reports/junit.xml"),
                tmp.path()
            ))
        );
        let cmd = opts.pytest_cmd.expect("expected pytest_cmd from config");
        assert_eq!(cmd.program, PathBuf::from("python"));
        assert_eq!(cmd.args, vec!["-m", "pytest"]);

        // 2. CLI flags override scalar config options and append serial patterns.
        let opts2 = parse_args_from(
            [
                "--root=proj".to_string(),
                "-j5".to_string(),
                "--serial-pattern=tests/db/*".to_string(),
                "--no-cache".to_string(),
                "--junitxml=custom.xml".to_string(),
            ],
            tmp.path(),
        )
        .unwrap()
        .expect("expected overridden CliOptions");
        assert_eq!(opts2.explicit_jobs, Some((5, JobsSource::Cli)));
        assert_eq!(opts2.serial_patterns, vec!["*excel*", "tests/db/*"]);
        assert!(!opts2.use_cache);
        assert_eq!(
            opts2.junit_output,
            Some(resolve_path(Path::new("custom.xml"), tmp.path()))
        );
    }

    #[test]
    fn parse_args_from_should_handle_version_flags() {
        let tmp = make_temp_dir();
        assert!(parse_args_from(["-V".to_string()], tmp.path())
            .unwrap()
            .is_none());
        assert!(parse_args_from(["--version".to_string()], tmp.path())
            .unwrap()
            .is_none());
        assert_eq!(
            version_string(),
            format!("fast-pytest {}", env!("CARGO_PKG_VERSION"))
        );

        let err = parse_args_from(["--version=1".to_string()], tmp.path())
            .expect_err("expected error for --version=1");
        assert!(err.contains("unknown option"), "unexpected error: {err}");
    }

    #[test]
    fn parse_args_from_should_parse_scheduler_flags_and_config_override() {
        let tmp = make_temp_dir();
        let proj = tmp.path().join("proj");
        fs::create_dir_all(&proj).unwrap();
        fs::write(
            proj.join("pyproject.toml"),
            "[tool.fast-pytest]\nscheduler = \"static\"\n",
        )
        .unwrap();

        let from_cfg = parse_args_from(["--root=proj".to_string()], tmp.path())
            .unwrap()
            .expect("opts from config");
        assert_eq!(from_cfg.scheduler, SchedulerMode::Static);

        let cli_override = parse_args_from(
            ["--root=proj".to_string(), "--scheduler=dynamic".to_string()],
            tmp.path(),
        )
        .unwrap()
        .expect("opts overridden to dynamic");
        assert_eq!(cli_override.scheduler, SchedulerMode::Dynamic);

        let static_alias = parse_args_from(["--static".to_string()], tmp.path())
            .unwrap()
            .expect("opts with --static");
        assert_eq!(static_alias.scheduler, SchedulerMode::Static);

        let err = parse_args_from(["--scheduler=invalid".to_string()], tmp.path())
            .expect_err("expected error for invalid --scheduler");
        assert!(
            err.contains("invalid --scheduler"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn take_flag_value_should_reject_missing_value_before_option_like_tokens() {
        let tmp = make_temp_dir();
        let cases = [
            ("--root", "--dry-run", "--root"),
            ("--jobs", "--dry-run", "--jobs"),
            ("-j", "--dry-run", "--jobs"),
            ("--base", "--dry-run", "--base"),
            ("--serial-pattern", "--dry-run", "--serial-pattern"),
            ("--serial-pattern", "--", "--serial-pattern"),
            ("--pytest", "--dry-run", "--pytest"),
            ("--cache-file", "--dry-run", "--cache-file"),
            ("--split-threshold", "--dry-run", "--split-threshold"),
            ("--scheduler", "-v", "--scheduler"),
            ("--junitxml", "--dry-run", "--junitxml"),
            ("--junitxml", "--changed", "--junitxml"),
            ("--junit-xml", "-v", "--junit-xml"),
        ];
        for (flag, next, label) in cases {
            let err = parse_args_from([flag.to_string(), next.to_string()], tmp.path())
                .expect_err(&format!("expected error for {flag} {next}"));
            assert_eq!(
                err,
                format!("missing value for {label}"),
                "unexpected error for {flag} {next}"
            );
        }
    }

    #[test]
    fn take_flag_value_should_accept_inline_values_starting_with_dash() {
        let tmp = make_temp_dir();
        let opts = parse_args_from(["--serial-pattern=-weird".to_string()], tmp.path())
            .unwrap()
            .expect("expected CliOptions");
        assert_eq!(opts.serial_patterns, vec!["-weird".to_string()]);

        let err = parse_args_from(["--scheduler=-weird".to_string()], tmp.path())
            .expect_err("expected downstream scheduler validation error");
        assert!(
            err.contains("invalid --scheduler value: -weird"),
            "unexpected error: {err}"
        );

        let err = parse_args_from(["--split-threshold=-1".to_string()], tmp.path())
            .expect_err("expected downstream split-threshold validation error");
        assert!(
            err.contains("--split-threshold must be >= 1.0"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn parse_pytest_cmd_should_reject_empty_program_tokens_but_keep_empty_args() {
        for raw in [r#""""#, "''", r#""   ""#, "'   '", "\"\" -q"] {
            let err = parse_pytest_cmd(raw)
                .expect_err(&format!("expected empty program error for {raw:?}"));
            assert!(
                err.contains("--pytest command cannot be empty"),
                "unexpected error for {raw:?}: {err}"
            );
        }

        let cmd = parse_pytest_cmd(r#"python -c """#).expect("empty later argument allowed");
        assert_eq!(cmd.program, PathBuf::from("python"));
        assert_eq!(cmd.args, vec!["-c", ""]);
    }

    #[test]
    fn parse_args_from_should_reject_empty_pytest_option_values() {
        let tmp = make_temp_dir();
        let cases = [
            vec!["--pytest".to_string(), String::new()],
            vec!["--pytest=".to_string()],
            vec!["--pytest".to_string(), r#""""#.to_string()],
            vec!["--pytest".to_string(), "''".to_string()],
            vec!["--pytest=\"\"".to_string()],
        ];
        for args in cases {
            let err = parse_args_from(args.clone(), tmp.path())
                .expect_err(&format!("expected error for {args:?}"));
            assert!(
                err.contains("missing value for --pytest")
                    || err.contains("--pytest command cannot be empty"),
                "unexpected error for {args:?}: {err}"
            );
        }
    }

    #[test]
    fn parse_args_from_should_validate_forwarded_junitxml_arguments() {
        let tmp = make_temp_dir();
        let cases: &[&[&str]] = &[
            &["--junitxml"],
            &["--junitxml", ""],
            &["--junitxml="],
            &["--junitxml", "--dry-run"],
            &["--junit-xml"],
            &["--junit-xml", "   "],
        ];
        for extra in cases {
            let mut args = vec!["--dry-run".to_string(), "--".to_string()];
            args.extend(extra.iter().map(|s| (*s).to_string()));
            let err = parse_args_from(args.clone(), tmp.path())
                .expect_err(&format!("expected error for {args:?}"));
            assert_eq!(
                err, "missing value for --junitxml",
                "unexpected error for {args:?}"
            );
        }
    }

    #[test]
    fn parse_args_from_should_resolve_forwarded_junitxml_against_root() {
        let tmp = make_temp_dir();
        let proj = tmp.path().join("proj");
        fs::create_dir_all(&proj).unwrap();

        let opts = parse_args_from(
            [
                "--dry-run".to_string(),
                "--root=proj".to_string(),
                "--".to_string(),
                "--junitxml=forwarded.xml".to_string(),
                "-q".to_string(),
            ],
            tmp.path(),
        )
        .unwrap()
        .expect("expected CliOptions");
        assert_eq!(
            opts.junit_output,
            Some(resolve_path(Path::new("forwarded.xml"), &proj))
        );
        assert_eq!(opts.extra_pytest_args, vec!["-q".to_string()]);
    }

    #[test]
    fn parse_args_from_os_should_return_clean_error_for_non_unicode_argv() {
        let tmp = make_temp_dir();
        let bad = non_unicode_arg();
        let err = parse_args_from_os([bad], tmp.path())
            .expect_err("expected clean non-Unicode argument error");
        assert!(
            err.contains("command-line argument is not valid Unicode"),
            "unexpected error: {err}"
        );
    }

    #[cfg(unix)]
    fn non_unicode_arg() -> OsString {
        use std::os::unix::ffi::OsStringExt;
        OsString::from_vec(vec![0xff])
    }

    #[cfg(windows)]
    fn non_unicode_arg() -> OsString {
        use std::os::windows::ffi::OsStringExt;
        OsString::from_wide(&[0xD800])
    }

    #[test]
    fn parse_args_from_should_resolve_relative_positional_paths_against_cwd() {
        let tmp = make_temp_dir();
        let proj = tmp.path().join("sub");
        fs::create_dir_all(proj.join("tests")).unwrap();
        fs::write(proj.join("tests").join("test_a.py"), "def test_a(): pass\n").unwrap();

        let opts = parse_args_from(
            [
                "--root".to_string(),
                "sub".to_string(),
                "./sub/tests/../tests/test_a.py".to_string(),
            ],
            tmp.path(),
        )
        .unwrap()
        .expect("expected CliOptions");
        assert_eq!(opts.root, resolve_path(Path::new("sub"), tmp.path()));
        assert_eq!(
            opts.search_paths,
            vec![resolve_path(Path::new("sub/tests/test_a.py"), tmp.path())]
        );
        assert!(opts.search_paths[0].is_absolute());
    }

    fn make_sample_plan() -> ExecutionPlan {
        ExecutionPlan {
            parallel_buckets: vec![
                planner::Bucket {
                    id: 0,
                    files: vec!["tests/test_a.py".to_string()],
                    estimated_secs: 2.0,
                    import_overhead_secs: 0.0,
                    affinity_groups: vec!["pandas".to_string()],
                },
                planner::Bucket {
                    id: 1,
                    files: vec!["tests/test_b.py".to_string(), "tests/test_c.py".to_string()],
                    estimated_secs: 1.5,
                    import_overhead_secs: 0.0,
                    affinity_groups: vec!["pure-unit".to_string()],
                },
            ],
            work_units: vec![
                planner::WorkUnit {
                    target: "tests/test_a.py".to_string(),
                    estimated_secs: 2.0,
                    affinity_imports: std::sync::Arc::from(["pandas".to_string()]),
                    conftest_dir: String::new(),
                },
                planner::WorkUnit {
                    target: "tests/test_b.py".to_string(),
                    estimated_secs: 1.0,
                    affinity_imports: std::sync::Arc::from([]),
                    conftest_dir: "tests".to_string(),
                },
                planner::WorkUnit {
                    target: "tests/test_c.py".to_string(),
                    estimated_secs: 0.5,
                    affinity_imports: std::sync::Arc::from([]),
                    conftest_dir: String::new(),
                },
            ],
            gui_files: Vec::new(),
            gui_folded_files: Vec::new(),
            serial_files: vec!["tests/test_serial.py".to_string()],
            serial_affinity_imports: Vec::new(),
            split_files: 0,
            split_test_count: 0,
            has_cold_estimates: false,
        }
    }

    #[test]
    fn format_scheduler_description_should_include_fallback_and_auto_reason() {
        let explicit_dyn = SchedulerSelection {
            mode: SchedulerMode::Dynamic,
            reason: "explicit".to_string(),
        };
        assert_eq!(
            format_scheduler_description(&explicit_dyn, None),
            "dynamic (explicit)"
        );
        assert_eq!(
            format_scheduler_description(&explicit_dyn, Some("non-Python pytest command")),
            "static (fallback from dynamic: non-Python pytest command)"
        );

        let auto_dyn = SchedulerSelection {
            mode: SchedulerMode::Dynamic,
            reason: "auto: 0/3 parallel files cached (<80%)".to_string(),
        };
        assert_eq!(
            format_scheduler_description(&auto_dyn, Some("only 1 parallel worker")),
            "static (fallback from dynamic: only 1 parallel worker; auto: 0/3 parallel files cached (<80%))"
        );
    }

    #[test]
    fn format_plan_summary_and_details_should_show_work_queue_in_dynamic_mode() {
        let plan = make_sample_plan();
        let summary = format_plan_summary(4, &plan, true, 1.2);
        assert_eq!(
            summary,
            "fast-pytest: planned 4 test file(s) across 2 dynamic worker(s) + 1 serial file(s) in 1.2 ms"
        );

        let details = format_plan_details(&plan, true);
        assert!(details.contains(
            "work queue (3 files across 2 dynamic workers, LPT order; pulled at runtime):"
        ));
        assert!(details.contains("- tests/test_a.py (est 2.00s, affinity: pandas)"));
        assert!(details.contains("- tests/test_b.py (est 1.00s, affinity: conftest:tests)"));
        assert!(details.contains("- tests/test_c.py (est 0.50s, affinity: pure-unit)"));
        assert!(details.contains("serial (1 files):"));
        assert!(!details.contains("shard-0"));
    }

    #[test]
    fn format_plan_summary_and_details_should_show_shards_in_static_mode() {
        let plan = make_sample_plan();
        let summary = format_plan_summary(4, &plan, false, 1.2);
        assert_eq!(
            summary,
            "fast-pytest: planned 4 test file(s) into 2 parallel shard(s) + 1 serial file(s) in 1.2 ms"
        );

        let details = format_plan_details(&plan, false);
        assert!(details.contains("shard-0 (1 files, est 2.00s, affinity: pandas):"));
        assert!(details.contains("shard-1 (2 files, est 1.50s, affinity: pure-unit):"));
        assert!(details.contains("serial (1 files):"));
        assert!(!details.contains("work queue"));
    }

    #[test]
    fn format_plan_summary_and_details_should_label_folded_non_gui_files_separately() {
        let mut plan = make_sample_plan();
        plan.parallel_buckets.clear();
        plan.work_units.clear();
        plan.gui_files = vec!["tests/test_ui.py".to_string()];
        plan.gui_folded_files = vec![
            "tests/test_unit_a.py".to_string(),
            "tests/test_unit_b.py".to_string(),
        ];

        let summary = format_plan_summary(4, &plan, false, 1.2);
        assert_eq!(
            summary,
            "fast-pytest: planned 4 test file(s) into 1 gui lane (1 gui + 2 non-gui file(s)) + 1 serial file(s) in 1.2 ms"
        );

        let details = format_plan_details(&plan, false);
        assert!(
            details.contains("gui lane (1 gui + 2 non-gui file(s)):"),
            "{details}"
        );
        assert!(details.contains("- tests/test_ui.py\n"), "{details}");
        assert!(
            details.contains("- tests/test_unit_a.py (folded non-gui)\n"),
            "{details}"
        );
        assert!(
            details.contains("- tests/test_unit_b.py (folded non-gui)\n"),
            "{details}"
        );
    }

    #[test]
    fn format_plan_summary_should_show_plain_gui_lane_when_nothing_folded() {
        let mut plan = make_sample_plan();
        plan.parallel_buckets.clear();
        plan.work_units.clear();
        plan.gui_files = vec!["tests/test_ui.py".to_string()];

        let summary = format_plan_summary(4, &plan, false, 1.2);
        assert_eq!(
            summary,
            "fast-pytest: planned 4 test file(s) into 1 gui lane (1 file(s)) + 1 serial file(s) in 1.2 ms"
        );

        let details = format_plan_details(&plan, false);
        assert!(details.contains("gui lane (1 file(s)):"), "{details}");
        assert!(!details.contains("folded non-gui"), "{details}");
    }

    #[test]
    fn collect_extra_pytest_flag_sources_should_include_pytest_cmd_addopts_and_env() {
        let tmp = make_temp_dir();
        let root = tmp.path();
        fs::write(
            root.join("pyproject.toml"),
            "[tool.pytest.ini_options]\naddopts = [\"-k\", \"from_config\"]\n",
        )
        .unwrap();
        let forwarded = vec!["--deselect=test_b.py::test_two".to_string()];
        let pytest_cmd = PytestCmd::new(
            "python",
            vec![
                "-m".to_string(),
                "pytest".to_string(),
                "-x".to_string(),
                "--markers".to_string(),
            ],
        );

        let sources = collect_extra_pytest_flag_sources(
            root,
            None,
            &forwarded,
            &pytest_cmd,
            Some("-m smoke --lf"),
        );

        assert!(sources.iter().any(|s| s == &forwarded));
        assert!(sources
            .iter()
            .any(|s| s == &vec!["-x".to_string(), "--markers".to_string()]));
        assert!(sources
            .iter()
            .any(|s| s == &vec!["-k".to_string(), "from_config".to_string()]));
        assert!(sources
            .iter()
            .any(|s| s == &vec!["-m".to_string(), "smoke".to_string(), "--lf".to_string()]));
        assert!(flag_sources_match(&sources, &[], has_partial_run_flags));
        assert!(flag_sources_match(&sources, &[], has_fail_fast_flag));
    }

    #[test]
    fn build_pytest_config_pin_args_should_pin_root_config_and_isolate_foreign_configs() {
        let tmp = make_temp_dir();
        let root = tmp.path();
        let no_sources: [&[String]; 0] = [];
        let default_overrides = PytestOverrides::default();
        let tests = ["tests/test_a.py"];

        let pinned = build_pytest_config_pin_args(
            root,
            tests,
            &default_overrides,
            Some("pytest.ini"),
            &no_sources,
            &[],
        );
        assert_eq!(
            pinned,
            vec![
                "-c".to_string(),
                root.join("pytest.ini").to_string_lossy().into_owned()
            ]
        );

        let explicit_config = PytestOverrides {
            config_file: Some("custom.ini".to_string()),
            ..Default::default()
        };
        assert!(build_pytest_config_pin_args(
            root,
            tests,
            &explicit_config,
            Some("pytest.ini"),
            &no_sources,
            &[]
        )
        .is_empty());

        fs::create_dir_all(root.join("tests")).unwrap();
        fs::write(root.join("tests").join("pytest.ini"), "[pytest]\n").unwrap();

        let pinned =
            build_pytest_config_pin_args(root, tests, &default_overrides, None, &no_sources, &[]);
        let no_config = if cfg!(windows) { "NUL" } else { "/dev/null" };
        assert_eq!(pinned[0], "-c");
        assert_eq!(pinned[1], no_config);
        assert!(pinned.contains(&format!("--rootdir={}", root.display())));
        assert!(pinned.contains(&format!("--confcutdir={}", root.display())));

        let rootdir_args = vec!["--rootdir".to_string(), "custom-root".to_string()];
        let sources = [rootdir_args.as_slice()];
        let pinned =
            build_pytest_config_pin_args(root, tests, &default_overrides, None, &sources, &[]);
        assert!(!pinned.iter().any(|arg| arg.starts_with("--rootdir")));
        assert!(pinned.contains(&"--confcutdir=custom-root".to_string()));

        let addopts = vec!["--confcutdir".to_string(), "from-addopts".to_string()];
        let pinned = build_pytest_config_pin_args(
            root,
            tests,
            &default_overrides,
            None,
            &no_sources,
            &addopts,
        );
        assert!(!pinned.iter().any(|arg| arg.starts_with("--confcutdir")));
    }

    #[test]
    fn last_pytest_long_option_value_should_ignore_override_ini_values() {
        let args = vec![
            "-o".to_string(),
            "--rootdir=not-an-option".to_string(),
            "--rootdir=first".to_string(),
            "--rootdir".to_string(),
            "second".to_string(),
        ];
        let sources = [args.as_slice()];
        assert_eq!(
            last_pytest_long_option_value(&sources, "--rootdir").as_deref(),
            Some("second")
        );
    }

    #[test]
    fn collect_extra_pytest_flag_sources_should_compose_forwarded_cli_overrides() {
        let tmp = make_temp_dir();
        let root = tmp.path();
        fs::write(root.join("pytest.ini"), "[pytest]\naddopts = -q\n").unwrap();
        let forwarded = vec!["-o".to_string(), "addopts=--cache-show -q".to_string()];
        let pytest_cmd = PytestCmd::new("pytest", Vec::new());

        let sources = collect_extra_pytest_flag_sources(root, None, &forwarded, &pytest_cmd, None);
        assert!(
            flag_sources_match(&sources, &[], has_partial_run_flags),
            "forwarded -o addopts override should mark run as partial: {sources:?}"
        );
        let empty_cmd = PytestCmd::new("pytest", vec!["--cache-show=*".to_string()]);
        let sources = collect_extra_pytest_flag_sources(root, None, &[], &empty_cmd, None);
        assert!(flag_sources_match(&sources, &[], has_partial_run_flags));
        assert!(!flag_sources_match(&sources, &[], has_fail_fast_flag));
    }
}
