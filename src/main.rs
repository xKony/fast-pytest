mod cache;
mod discovery;
mod planner;
mod runner;

use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::thread;
use std::time::Instant;

use cache::{load_cache, save_cache};
use discovery::{discover_test_files, filter_changed_tests};
use planner::build_plan;
use runner::{run_plan, RunConfig};

struct CliOptions {
    root: PathBuf,
    search_paths: Vec<PathBuf>,
    jobs: usize,
    changed: bool,
    base_ref: Option<String>,
    serial_patterns: Vec<String>,
    pytest_cmd: Option<Vec<String>>,
    cache_file: PathBuf,
    use_cache: bool,
    dry_run: bool,
    verbose: bool,
    extra_pytest_args: Vec<String>,
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("fast-pytest: error: {err}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let Some(opts) = parse_args()? else {
        return Ok(ExitCode::SUCCESS);
    };

    let plan_start = Instant::now();
    let mut tests = discover_test_files(&opts.root, &opts.search_paths, &opts.serial_patterns)?;

    if opts.changed {
        tests = filter_changed_tests(&opts.root, tests, opts.base_ref.as_deref())?;
    }

    if tests.is_empty() {
        println!("fast-pytest: no matching test files to run.");
        return Ok(ExitCode::SUCCESS);
    }

    let mut timing_cache = if opts.use_cache {
        load_cache(&opts.cache_file)
    } else {
        Default::default()
    };

    let plan = build_plan(&tests, &timing_cache, opts.jobs);
    let plan_ms = plan_start.elapsed().as_secs_f64() * 1000.0;

    println!(
        "fast-pytest: planned {} test file(s) into {} parallel shard(s){} in {:.1} ms",
        tests.len(),
        plan.parallel_buckets.len(),
        if plan.serial_files.is_empty() {
            String::new()
        } else {
            format!(" + {} serial file(s)", plan.serial_files.len())
        },
        plan_ms
    );

    if opts.dry_run || opts.verbose {
        for b in &plan.parallel_buckets {
            println!(
                "  shard-{} ({} files, est {:.2}s, affinity: {}):",
                b.id,
                b.files.len(),
                b.estimated_secs,
                b.affinity_groups.join(", ")
            );
            for f in &b.files {
                println!("    - {f}");
            }
        }
        if !plan.serial_files.is_empty() {
            println!("  serial ({} files):", plan.serial_files.len());
            for f in &plan.serial_files {
                println!("    - {f}");
            }
        }
        if opts.dry_run {
            return Ok(ExitCode::SUCCESS);
        }
    }

    let pytest_cmd = match opts.pytest_cmd {
        Some(cmd) => cmd,
        None => detect_pytest_cmd(&opts.root),
    };

    let config = RunConfig {
        root: opts.root.clone(),
        pytest_cmd,
        extra_args: opts.extra_pytest_args,
        record_timings: opts.use_cache,
    };

    let summary = run_plan(&plan, &config)?;

    for sr in &summary.shard_results {
        let status = match sr.exit_code {
            0 => "PASS",
            5 => "SKIP",
            _ => "FAIL",
        };
        println!(
            "[{}] {} ({:.2}s)",
            status,
            sr.label,
            sr.elapsed.as_secs_f64()
        );
        if (sr.exit_code != 0 && sr.exit_code != 5) || opts.verbose {
            if !sr.stdout.trim().is_empty() {
                println!("{}", sr.stdout.trim_end());
            }
            if !sr.stderr.trim().is_empty() {
                eprintln!("{}", sr.stderr.trim_end());
            }
        } else if let Some(last_line) = sr.stdout.lines().rev().find(|l| !l.trim().is_empty()) {
            println!("  {}", last_line.trim());
        }
    }

    if opts.use_cache && !summary.updated_timings.is_empty() {
        for (k, v) in summary.updated_timings {
            timing_cache.insert(k, v);
        }
        if let Err(e) = save_cache(&opts.cache_file, &timing_cache) {
            eprintln!("fast-pytest: warning: {e}");
        }
    }

    let verdict = match summary.exit_code {
        0 => "PASSED",
        5 => "NO TESTS COLLECTED",
        _ => "FAILED",
    };
    println!(
        "fast-pytest: {} in {:.2}s wall time",
        verdict,
        summary.wall_elapsed.as_secs_f64()
    );

    Ok(ExitCode::from(summary.exit_code))
}

fn default_jobs() -> usize {
    let cores = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    // Cap default workers at 4 on Windows to avoid Python spawn/import thrashing.
    if cfg!(windows) {
        cores.min(4)
    } else {
        cores.min(8)
    }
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

fn detect_pytest_cmd(root: &Path) -> Vec<String> {
    // 1. Prefer an existing project-local virtual environment to avoid uv re-sync races
    //    and spawn overhead across parallel workers.
    for venv_name in [".venv", "venv"] {
        if let Some(bin) = find_venv_pytest(&root.join(venv_name)) {
            return vec![bin.to_string_lossy().into_owned()];
        }
    }

    // 2. Respect an already-activated VIRTUAL_ENV if it provides pytest.
    if let Ok(active_venv) = env::var("VIRTUAL_ENV") {
        if !active_venv.trim().is_empty() {
            if let Some(bin) = find_venv_pytest(Path::new(&active_venv)) {
                return vec![bin.to_string_lossy().into_owned()];
            }
        }
    }

    // 3. Only use `uv run --no-sync pytest` for actual uv-managed projects (uv.lock present).
    if root.join("uv.lock").is_file()
        && Command::new("uv")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    {
        return vec![
            "uv".to_string(),
            "run".to_string(),
            "--no-sync".to_string(),
            "pytest".to_string(),
        ];
    }

    vec!["pytest".to_string()]
}

fn parse_args() -> Result<Option<CliOptions>, String> {
    let mut args = env::args().skip(1);
    let mut root = env::current_dir().map_err(|e| format!("failed to get cwd: {e}"))?;
    let mut search_paths = Vec::new();
    let mut jobs = default_jobs();
    let mut changed = false;
    let mut base_ref = None;
    let mut serial_patterns = Vec::new();
    let mut pytest_cmd = None;
    let mut cache_file_override: Option<PathBuf> = None;
    let mut use_cache = true;
    let mut dry_run = false;
    let mut verbose = false;
    let mut extra_pytest_args = Vec::new();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "--" => {
                extra_pytest_args.extend(args);
                break;
            }
            "-j" | "--jobs" => {
                let val = args
                    .next()
                    .ok_or_else(|| "missing value for --jobs".to_string())?;
                jobs = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --jobs value: {val}"))?;
                if jobs == 0 {
                    return Err("--jobs must be at least 1".to_string());
                }
            }
            "--root" => {
                let val = args
                    .next()
                    .ok_or_else(|| "missing value for --root".to_string())?;
                root = PathBuf::from(val);
            }
            "--changed" => {
                changed = true;
            }
            "--base" => {
                let val = args
                    .next()
                    .ok_or_else(|| "missing value for --base".to_string())?;
                base_ref = Some(val);
                changed = true;
            }
            "--serial-pattern" => {
                let val = args
                    .next()
                    .ok_or_else(|| "missing value for --serial-pattern".to_string())?;
                serial_patterns.push(val);
            }
            "--pytest" => {
                let val = args
                    .next()
                    .ok_or_else(|| "missing value for --pytest".to_string())?;
                let parts: Vec<String> = val.split_whitespace().map(String::from).collect();
                if parts.is_empty() {
                    return Err("--pytest command cannot be empty".to_string());
                }
                pytest_cmd = Some(parts);
            }
            "--cache-file" => {
                let val = args
                    .next()
                    .ok_or_else(|| "missing value for --cache-file".to_string())?;
                cache_file_override = Some(PathBuf::from(val));
            }
            "--no-cache" => {
                use_cache = false;
            }
            "--dry-run" => {
                dry_run = true;
            }
            "-v" | "--verbose" => {
                verbose = true;
            }
            other if other.starts_with('-') => {
                return Err(format!(
                    "unknown option '{other}' (pass extra pytest flags after `--`)"
                ));
            }
            path_arg => {
                search_paths.push(PathBuf::from(path_arg));
            }
        }
    }

    let cache_file = cache_file_override.unwrap_or_else(|| root.join(".fast-pytest-cache.json"));

    Ok(Some(CliOptions {
        root,
        search_paths,
        jobs,
        changed,
        base_ref,
        serial_patterns,
        pytest_cmd,
        cache_file,
        use_cache,
        dry_run,
        verbose,
        extra_pytest_args,
    }))
}

fn print_help() {
    println!(
        "\
fast-pytest - Smart parallel pytest runner (import-affinity + LPT bucketing)

USAGE:
  fast-pytest [OPTIONS] [PATHS...] [-- <PYTEST_ARGS>...]

OPTIONS:
  -j, --jobs <N>             Number of parallel pytest workers (default: min(cores, 4) on Windows)
      --root <DIR>           Project root directory (default: current directory)
      --changed              Only run tests affected by uncommitted Git changes
      --base <REF>           Implies --changed; also include changes since <REF>...HEAD
      --serial-pattern <PAT> Glob pattern for tests that must run serially (repeatable)
      --pytest <CMD>         Override pytest command (e.g. \"python -m pytest\" or \"uv run pytest\")
      --cache-file <PATH>    Path to timing cache JSON (default: <root>/.fast-pytest-cache.json)
      --no-cache             Disable reading/writing the timing cache
      --dry-run              Print planned shards and exit without running pytest
  -v, --verbose              Show full shard output even on passing shards
  -h, --help                 Show this help message

NOTES:
  - Tests decorated with @pytest.mark.serial or matching --serial-pattern run in a dedicated
    serial lane after parallel shards, preventing file-lock collisions (e.g. shared Excel files).
  - Each worker receives PYTEST_SHARD_ID and PYTEST_SHARD_COUNT environment variables."
    );
}
