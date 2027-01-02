use std::env;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::io::{self, Write as _};
use std::path::{Component, Path, PathBuf};

use crate::changed;
use crate::discovery::split_node_id_target;
use crate::planner::{ExecutionPlan, JobsSource, SplitOptions, DEFAULT_SPLIT_THRESHOLD};
use crate::pytest_config::load_fast_pytest_config_with_source;
use crate::reports::extract_junitxml_arg;
use crate::runner::{PytestCmd, ShardResult};
use crate::scheduler::{SchedulerMode, SchedulerSelection};
use crate::worker::ThreadsPerWorker;

#[cfg(test)]
mod tests;

#[derive(Debug)]
pub(crate) struct CliOptions {
    pub(crate) root: PathBuf,
    pub(crate) search_paths: Vec<PathBuf>,
    pub(crate) explicit_jobs: Option<(usize, JobsSource)>,
    pub(crate) changed: bool,
    pub(crate) base_ref: Option<String>,
    pub(crate) serial_patterns: Vec<String>,
    pub(crate) pytest_cmd: Option<PytestCmd>,
    pub(crate) cache_file: PathBuf,
    pub(crate) use_cache: bool,
    pub(crate) junit_output: Option<PathBuf>,
    pub(crate) split_options: SplitOptions,
    pub(crate) scheduler: SchedulerMode,
    pub(crate) threads_per_worker: ThreadsPerWorker,
    pub(crate) use_pool: bool,
    pub(crate) pool_stop: bool,
    pub(crate) dry_run: bool,
    pub(crate) verbose: bool,
    pub(crate) extra_pytest_args: Vec<String>,
    pub(crate) cached_pyproject: Option<String>,
}

pub(crate) fn format_scheduler_description(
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

pub(crate) fn format_plan_summary(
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

pub(crate) fn format_plan_details(plan: &ExecutionPlan, dynamic_enabled: bool) -> String {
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
            let group_note = if unit.grouped_targets.is_empty() {
                String::new()
            } else {
                format!(" (+{} grouped)", unit.grouped_targets.len())
            };
            let _ = writeln!(
                out,
                "    - {}{group_note} (est {:.2}s, affinity: {})",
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

pub(crate) fn print_shard_result(sr: &ShardResult, verbose: bool) {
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

pub(crate) fn resolve_path(path: &Path, base: &Path) -> PathBuf {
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

pub(crate) fn parse_args() -> Result<Option<CliOptions>, String> {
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

pub(crate) fn parse_args_from<I>(args: I, cwd: &Path) -> Result<Option<CliOptions>, String>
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
    let mut cli_threads_per_worker: Option<ThreadsPerWorker> = None;
    let mut use_pool = false;
    let mut pool_stop = false;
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
            "--threads-per-worker" => {
                let val = take_flag_value("--threads-per-worker", inline_val, &mut args)?;
                cli_threads_per_worker = Some(parse_threads_per_worker(&val)?);
            }
            "--pool" if inline_val.is_none() => {
                use_pool = true;
            }
            "--pool-stop" if inline_val.is_none() => {
                pool_stop = true;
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
    let threads_per_worker = cli_threads_per_worker
        .or(project_cfg.threads_per_worker)
        .unwrap_or_default();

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
        threads_per_worker,
        use_pool,
        pool_stop,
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

fn parse_threads_per_worker(val: &str) -> Result<ThreadsPerWorker, String> {
    ThreadsPerWorker::parse(val).ok_or_else(|| {
        format!(
            "invalid --threads-per-worker value: {val} (expected \"auto\", \"off\", or an integer >= 1)"
        )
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
      --threads-per-worker <VAL>
                             Cap unset native thread-pool env vars per worker: auto (default), N (>=1), or off
      --pool                 Use clean pre-warmed standby Python workers (syncs caller env;
                             skips pool when explicit file targets are passed)
      --pool-stop            Stop the background standby pool for this project and exit
      --junitxml <PATH>      Write a merged JUnit XML report across all shards
      --dry-run              Print planned shards and exit without running pytest
  -v, --verbose              Show full shard output even on passing shards; with --changed,
                             explain why each test was selected
  -V, --version              Show version information and exit
  -h, --help                 Show this help message

NOTES:
  - Project defaults can be configured under [tool.fast-pytest] in pyproject.toml
    (jobs, serial_patterns, cache_file, no_cache, junitxml, pytest, split_outliers, split_threshold, scheduler, threads_per_worker).
  - Tests decorated with @pytest.mark.serial or matching --serial-pattern run in a dedicated
    serial lane after parallel shards, preventing file-lock collisions (e.g. shared Excel files).
  - Passing --cov after `--` isolates COVERAGE_FILE per shard and combines coverage at the end.
  - Passing -x / --exitfirst / --maxfail=1 after `--` cancels sibling shards on first failure.
  - Each worker receives PYTEST_SHARD_ID and PYTEST_SHARD_COUNT environment variables."
    );
}
