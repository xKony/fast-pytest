mod cache;
mod changed;
mod cli;
mod discovery;
mod gui;
mod imports;
mod json;
mod planner;
mod pool_daemon;
mod process;
mod progress;
mod pytest_config;
mod reports;
mod runner;
mod scheduler;
mod worker;

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use cache::{
    config_addopts_fingerprint, has_non_cacheable_config_flags, has_partial_run_flags, load_cache,
    merge_file_collect_timings, merge_param_timings, merge_run_timings, save_cache,
    set_cache_config_addopts_fp, sync_cache_config_addopts, target_file_key,
    update_import_costs_excluding, update_startup_overhead, update_worker_startup,
};
use changed::{discover_changed_tests_detailed, ChangedDiscoveryOptions};
use cli::{
    format_plan_details, format_plan_summary, format_scheduler_description, parse_args,
    print_shard_result, resolve_path,
};
use discovery::{
    available_cores, detect_local_test_packages, discover_test_files_with_overrides,
    extract_simple_k_terms, filter_tests_by_k_terms, relative_to_root, split_node_id_target,
};
use gui::{apply_live_display_gui_guard, DisplayEnv};
use planner::choose_workers_and_build_plan;
use process::is_cancelled;
use progress::{ProgressReporter, UnitKind};
use pytest_config::{
    explicit_targets_would_discover_foreign_config, join_ini_args,
    load_pytest_config_with_overrides, load_pytest_config_with_overrides_and_source,
    scan_pytest_short_flags, split_ini_args, PytestOverrides,
};
use reports::{extract_coverage_config_sources, extract_junitxml_sources};
use runner::{
    dynamic_plan_fallback, has_continue_on_collection_errors_flag, has_fail_fast_flag,
    resolve_dynamic_dispatch, run_plan, DynamicDispatch, PytestCmd, RunConfig, RunOutcome,
};
use scheduler::{resolve_scheduler_mode, SchedulerMode};
use worker::{pytest_cmd_extra_args, with_pytest_cmd_extra_args};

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

/// Render `-v --changed` selection provenance: detected changed files and, for each
/// selected test, the reason and shortest dependency chain that caused its selection.
fn print_changed_selection(discovery: &changed::ChangedDiscovery) {
    println!("  changed files ({}):", discovery.changed_files.len());
    for file in &discovery.changed_files {
        println!("    - {file}");
    }
    if let Some(trigger) = &discovery.full_run_trigger {
        if discovery.full_run_chain.len() > 1 {
            println!(
                "  full-run trigger: {} ({})",
                discovery.full_run_chain.join(" -> "),
                trigger
            );
        } else {
            println!("  full-run trigger: {trigger}");
        }
    }
    if discovery.selection.is_empty() {
        return;
    }
    println!("  selected tests ({}):", discovery.selection.len());
    for item in &discovery.selection {
        if item.chain.is_empty() {
            println!("    - {} [{}]", item.test_key, item.reason.label());
        } else {
            println!(
                "    - {} [{}: {}]",
                item.test_key,
                item.reason.label(),
                item.chain.join(" -> ")
            );
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    if raw_args.first().map(String::as_str) == Some(pool_daemon::INTERNAL_POOL_FLAG) {
        pool_daemon::run_pool_daemon(&raw_args[1..])?;
        return Ok(ExitCode::SUCCESS);
    }

    let Some(opts) = parse_args()? else {
        return Ok(ExitCode::SUCCESS);
    };
    if opts.pool_stop {
        let cmd = opts
            .pytest_cmd
            .clone()
            .unwrap_or_else(|| detect_pytest_cmd(&opts.root));
        if let Some(py_cmd) = worker::resolve_python_worker_cmd(&cmd) {
            if pool_daemon::stop_pool(&opts.root, &py_cmd) {
                println!("fast-pytest: stopped standby pool.");
            } else {
                println!("fast-pytest: no standby pool running for this project.");
            }
        }
        return Ok(ExitCode::SUCCESS);
    }

    let plan_start = Instant::now();
    let pytest_overrides = PytestOverrides::from_cli_args(&opts.extra_pytest_args);
    let changed_discovery = if opts.changed {
        Some(discover_changed_tests_detailed(&ChangedDiscoveryOptions {
            root: &opts.root,
            search_paths: &opts.search_paths,
            serial_patterns: &opts.serial_patterns,
            base_ref: opts.base_ref.as_deref(),
            cache_file: &opts.cache_file,
            cached_pyproject: opts.cached_pyproject.as_deref(),
            overrides: &pytest_overrides,
            use_persistent_cache: opts.use_cache,
            explain: opts.verbose,
        })?)
    } else {
        None
    };
    let mut tests = if let Some(discovery) = &changed_discovery {
        discovery.tests.clone()
    } else {
        discover_test_files_with_overrides(
            &opts.root,
            &opts.search_paths,
            &opts.serial_patterns,
            opts.cached_pyproject.as_deref(),
            &pytest_overrides,
        )?
    };

    if opts.verbose {
        if let Some(discovery) = &changed_discovery {
            print_changed_selection(discovery);
        }
    }

    let env_addopts_raw = env::var("PYTEST_ADDOPTS").ok();
    let env_addopts_args = env_addopts_raw
        .as_deref()
        .map(split_ini_args)
        .unwrap_or_default();
    let mut k_prefilter_skipped = 0usize;
    let has_explicit_file_or_node_target = opts.search_paths.iter().any(|p| {
        p.is_file()
            || p.to_str()
                .is_some_and(|s| split_node_id_target(s).1.is_some())
    });
    if !tests.is_empty() && !has_explicit_file_or_node_target {
        let initial_cmd_args = opts
            .pytest_cmd
            .as_ref()
            .map(pytest_cmd_extra_args)
            .unwrap_or_default();
        let (_, prefilter_cfg, _) = resolve_effective_pytest_config(
            &opts.root,
            opts.cached_pyproject.as_deref(),
            &env_addopts_args,
            &initial_cmd_args,
            &opts.extra_pytest_args,
        );
        if let Some(k_terms) = extract_simple_k_terms(&[
            prefilter_cfg.addopts.as_slice(),
            env_addopts_args.as_slice(),
            initial_cmd_args.as_slice(),
            opts.extra_pytest_args.as_slice(),
        ]) {
            let (filtered, skipped) = filter_tests_by_k_terms(&opts.root, tests, &k_terms);
            tests = filtered;
            k_prefilter_skipped = skipped;
        }
    }

    if tests.is_empty() {
        if k_prefilter_skipped > 0 {
            if opts.dry_run || opts.verbose {
                println!(
                    "  -k pre-filter: skipped {} non-matching file(s)",
                    k_prefilter_skipped
                );
            }
            if !opts.dry_run {
                if let Some(ref junit_output) = opts.junit_output {
                    reports::write_merged_junit_xml(&[], junit_output)?;
                }
            }
            println!(
                "fast-pytest: {} in {:.2}s wall time",
                RunOutcome::NoTests.verdict(),
                plan_start.elapsed().as_secs_f64()
            );
            return Ok(ExitCode::from(RunOutcome::NoTests.exit_code()));
        }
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

    let baseline_config_fp = if opts.use_cache
        && pytest_overrides.addopts.is_none()
        && pytest_overrides.config_file.is_none()
    {
        let baseline_cfg = load_pytest_config_with_overrides(
            &opts.root,
            opts.cached_pyproject.as_deref(),
            &pytest_overrides,
        );
        config_addopts_fingerprint(&baseline_cfg.addopts)
    } else {
        None
    };

    let mut timing_cache = if opts.use_cache {
        let mut cache = load_cache(&opts.cache_file);
        if pytest_overrides.addopts.is_none() && pytest_overrides.config_file.is_none() {
            sync_cache_config_addopts(&mut cache, baseline_config_fp);
        }
        cache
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
        Some(&opts.root),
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

    let total_workers = plan.parallel_buckets.len() + usize::from(plan.has_gui_lane());
    if opts.dry_run || opts.verbose {
        if k_prefilter_skipped > 0 {
            println!(
                "  -k pre-filter: skipped {} non-matching file(s)",
                k_prefilter_skipped
            );
        }
        println!("  workers: {}", worker_selection.describe());
        println!(
            "  scheduler: {}",
            format_scheduler_description(&scheduler_selection, dynamic_fallback)
        );
        if let Some(note) = opts.threads_per_worker.describe(total_workers, cores) {
            println!("  threads/worker: {note}");
        }
        print!("{}", format_plan_details(&plan, dynamic_enabled));
        if opts.dry_run {
            return Ok(ExitCode::SUCCESS);
        }
    }

    let mut pytest_cmd = resolved_pytest_cmd.unwrap_or_else(|| detect_pytest_cmd(&opts.root));

    let cmd_pytest_args = pytest_cmd_extra_args(&pytest_cmd);
    let (combined_overrides, effective_cfg, selected_root_config) = resolve_effective_pytest_config(
        &opts.root,
        opts.cached_pyproject.as_deref(),
        &env_addopts_args,
        &cmd_pytest_args,
        &opts.extra_pytest_args,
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

    let extra_flag_sources = [
        effective_addopts.as_slice(),
        env_addopts_args.as_slice(),
        cmd_pytest_args.as_slice(),
        opts.extra_pytest_args.as_slice(),
        shard_extra_args.as_slice(),
    ];
    let fail_fast = flag_sources_match(&extra_flag_sources, has_fail_fast_flag);
    let continue_on_collection_errors =
        flag_sources_match(&extra_flag_sources, has_continue_on_collection_errors_flag);
    let config_addopts_is_default =
        combined_overrides.addopts.is_none() && combined_overrides.config_file.is_none();
    let record_timings = opts.use_cache
        && should_record_timings_for_sources(
            &effective_addopts,
            config_addopts_is_default,
            &[
                opts.extra_pytest_args.as_slice(),
                cmd_pytest_args.as_slice(),
                env_addopts_args.as_slice(),
                shard_extra_args.as_slice(),
            ],
        );
    let save_config_addopts_fp = if config_addopts_is_default {
        config_addopts_fingerprint(&effective_addopts)
    } else {
        None
    };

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
        continue_on_collection_errors,
        scheduler: if dynamic_enabled {
            SchedulerMode::Dynamic
        } else {
            SchedulerMode::Static
        },
        explicit_files,
        pytest_addopts_env,
        threads_per_worker: opts.threads_per_worker,
        use_pool: opts.use_pool,
    };

    let verbose = opts.verbose;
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
            || !summary.updated_file_collect_timings.is_empty()
            || !summary.updated_test_timings.is_empty()
            || !summary.updated_param_timings.is_empty()
            || !summary.invalidated_param_bases.is_empty()
            || !summary.worker_startups.is_empty()
            || !summary.startup_overheads.is_empty()
            || !summary.collection_samples.is_empty())
    {
        merge_run_timings(
            &mut timing_cache,
            &summary.updated_timings,
            &summary.updated_test_timings,
        );
        if !summary.updated_file_collect_timings.is_empty() {
            merge_file_collect_timings(&mut timing_cache, &summary.updated_file_collect_timings);
        }
        let updated_file_keys: std::collections::HashSet<&str> = summary
            .updated_test_timings
            .keys()
            .map(|k| target_file_key(k))
            .chain(
                summary
                    .updated_param_timings
                    .keys()
                    .map(|k| target_file_key(k)),
            )
            .collect();
        let split_param_bases: std::collections::HashSet<&str> = plan
            .expected_param_sets
            .keys()
            .map(String::as_str)
            .collect();
        if !summary.updated_param_timings.is_empty()
            || !summary.invalidated_param_bases.is_empty()
            || !updated_file_keys.is_empty()
        {
            merge_param_timings(
                &mut timing_cache,
                &opts.root,
                &updated_file_keys,
                &split_param_bases,
                &summary.invalidated_param_bases,
                &summary.updated_param_timings,
            );
        }
        update_worker_startup(&mut timing_cache, &summary.worker_startups);
        update_startup_overhead(&mut timing_cache, &summary.startup_overheads);
        let excluded_import_cost_libs = detect_local_test_packages(&opts.root, &tests);
        update_import_costs_excluding(
            &mut timing_cache,
            &summary.collection_samples,
            &excluded_import_cost_libs,
        );
        set_cache_config_addopts_fp(&mut timing_cache, save_config_addopts_fp);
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

fn resolve_effective_pytest_config(
    root: &Path,
    cached_pyproject: Option<&str>,
    env_addopts_args: &[String],
    cmd_pytest_args: &[String],
    forwarded: &[String],
) -> (PytestOverrides, pytest_config::PytestConfig, Option<String>) {
    let mut combined_cli_args =
        Vec::with_capacity(env_addopts_args.len() + cmd_pytest_args.len() + forwarded.len());
    combined_cli_args.extend(env_addopts_args.iter().cloned());
    combined_cli_args.extend(cmd_pytest_args.iter().cloned());
    combined_cli_args.extend(forwarded.iter().cloned());
    let combined_overrides = PytestOverrides::from_cli_args(&combined_cli_args);
    let (effective_cfg, selected_root_config) =
        load_pytest_config_with_overrides_and_source(root, cached_pyproject, &combined_overrides);
    (combined_overrides, effective_cfg, selected_root_config)
}

fn flag_sources_match(sources: &[&[String]], predicate: fn(&[String]) -> bool) -> bool {
    sources.iter().any(|args| predicate(args))
}

/// Decide whether timing cache writes should be enabled for this invocation (#181).
///
/// Project-config `addopts` selection filters (such as `addopts = "-m 'not stress'"` in
/// `pyproject.toml`) define the repository's default test suite and remain cacheable
/// (fingerprinted via `CONFIG_ADDOPTS_FP_KEY`), whereas CLI/env selection overrides and
/// any fail-fast/inspection/dry-run flags disable timing recording.
fn should_record_timings_for_sources(
    effective_addopts: &[String],
    config_addopts_is_default: bool,
    invocation_sources: &[&[String]],
) -> bool {
    // Never mutate or clear the fingerprinted default timing cache when `-o addopts=...`
    // or `-c <file>` overrides the project's default config (#207).
    if !config_addopts_is_default {
        return false;
    }
    if invocation_sources
        .iter()
        .any(|args| has_partial_run_flags(args))
    {
        return false;
    }
    !has_non_cacheable_config_flags(effective_addopts)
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

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    fn make_temp_dir() -> process::TempDir {
        process::TempDir::create().expect("create test temp dir")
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

        let opts = cli::parse_args_from(["--root".to_string(), "backend".to_string()], tmp.path())
            .unwrap()
            .expect("expected CliOptions");
        let cmd = detect_pytest_cmd(&opts.root);

        assert!(cmd.program.is_absolute());
        assert_eq!(cmd.program, resolve_path(&venv_pytest, tmp.path()));
    }

    #[test]
    fn empty_discovery_exit_code_should_be_5_outside_changed_mode_and_0_in_changed_mode() {
        assert_eq!(empty_discovery_exit_code(false), ExitCode::from(5));
        assert_eq!(empty_discovery_exit_code(true), ExitCode::SUCCESS);
    }

    #[test]
    fn resolve_effective_pytest_config_should_include_pytest_cmd_addopts_and_env() {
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
        let env_args = split_ini_args("-m smoke --lf");
        let cmd_args = pytest_cmd_extra_args(&pytest_cmd);

        let (_, cfg, _) =
            resolve_effective_pytest_config(root, None, &env_args, &cmd_args, &forwarded);
        let sources = [
            cfg.addopts.as_slice(),
            env_args.as_slice(),
            cmd_args.as_slice(),
            forwarded.as_slice(),
        ];

        assert_eq!(
            cfg.addopts,
            vec!["-k".to_string(), "from_config".to_string()]
        );
        assert!(flag_sources_match(&sources, has_partial_run_flags));
        assert!(flag_sources_match(&sources, has_fail_fast_flag));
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
    fn resolve_effective_pytest_config_should_compose_env_cmd_and_forwarded_overrides() {
        let tmp = make_temp_dir();
        let root = tmp.path();
        fs::write(root.join("pytest.ini"), "[pytest]\naddopts = -q\n").unwrap();
        fs::write(
            root.join("alt.ini"),
            "[pytest]\naddopts = -x --continue-on-collection-errors\n",
        )
        .unwrap();

        let forwarded = vec!["-o".to_string(), "addopts=--cache-show -q".to_string()];
        let (_, cfg, _) = resolve_effective_pytest_config(root, None, &[], &[], &forwarded);
        let sources = [cfg.addopts.as_slice(), forwarded.as_slice()];
        assert!(
            flag_sources_match(&sources, has_partial_run_flags),
            "forwarded -o addopts override should mark run as partial: {:?}",
            cfg.addopts
        );

        // `-c alt.ini` via PYTEST_ADDOPTS must expose `-x` and `--continue-on-collection-errors`.
        let env_alt = split_ini_args("-c alt.ini");
        let (_, cfg_env, _) = resolve_effective_pytest_config(root, None, &env_alt, &[], &[]);
        let env_sources = [cfg_env.addopts.as_slice(), env_alt.as_slice()];
        assert!(flag_sources_match(&env_sources, has_fail_fast_flag));
        assert!(flag_sources_match(
            &env_sources,
            has_continue_on_collection_errors_flag
        ));

        // `-o addopts=...` via embedded pytest_cmd must also be respected.
        let cmd_override = vec![
            "-o".to_string(),
            "addopts=--continue-on-collection-errors".to_string(),
        ];
        let (_, cfg_cmd, _) = resolve_effective_pytest_config(root, None, &[], &cmd_override, &[]);
        let cmd_sources = [cfg_cmd.addopts.as_slice(), cmd_override.as_slice()];
        assert!(flag_sources_match(
            &cmd_sources,
            has_continue_on_collection_errors_flag
        ));
        assert!(!flag_sources_match(&cmd_sources, has_fail_fast_flag));
    }

    #[test]
    fn should_record_timings_should_allow_default_config_selection_but_block_cli_overrides() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let config_marker = to_vec(&["-m", "not stress"]);
        let config_fail_fast = to_vec(&["-x"]);
        let cli_marker = to_vec(&["-m", "smoke"]);
        let empty: Vec<String> = Vec::new();

        // Project config `addopts = "-m 'not stress'"` is the default suite -> cacheable.
        assert!(should_record_timings_for_sources(
            &config_marker,
            true,
            &[empty.as_slice()]
        ));
        // Project config `addopts = "-x"` is fail-fast -> never cacheable.
        assert!(!should_record_timings_for_sources(
            &config_fail_fast,
            true,
            &[empty.as_slice()]
        ));
        // Explicit `-o addopts="-m not stress"` or `-c custom.ini` -> non-default -> not cacheable.
        assert!(!should_record_timings_for_sources(
            &config_marker,
            false,
            &[empty.as_slice()]
        ));
        // Explicit `-o addopts=-q` or `-c unfiltered.ini` (no selection flags) must also
        // refuse mutating the default fingerprinted cache (#207).
        let quiet_only = to_vec(&["-q"]);
        assert!(!should_record_timings_for_sources(
            &quiet_only,
            false,
            &[empty.as_slice()]
        ));
        // CLI `-- -m smoke` override -> not cacheable.
        assert!(!should_record_timings_for_sources(
            &config_marker,
            true,
            &[cli_marker.as_slice()]
        ));
    }
}
