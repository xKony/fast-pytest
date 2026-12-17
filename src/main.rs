mod cache;
mod changed;
mod discovery;
mod imports;
mod planner;
mod pytest_config;
mod runner;

use std::env;
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode};
use std::thread;
use std::time::Instant;

use cache::{has_partial_run_flags, load_cache, save_cache};
use changed::discover_changed_tests;
use discovery::discover_test_files;
use planner::build_plan;
use runner::{is_cancelled, run_plan, PytestCmd, RunConfig, RunOutcome, ShardResult};

struct CliOptions {
    root: PathBuf,
    search_paths: Vec<PathBuf>,
    jobs: usize,
    changed: bool,
    base_ref: Option<String>,
    serial_patterns: Vec<String>,
    pytest_cmd: Option<PytestCmd>,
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
    let tests = if opts.changed {
        discover_changed_tests(
            &opts.root,
            &opts.search_paths,
            &opts.serial_patterns,
            opts.base_ref.as_deref(),
            &opts.cache_file,
        )?
    } else {
        discover_test_files(&opts.root, &opts.search_paths, &opts.serial_patterns)?
    };

    if tests.is_empty() {
        if opts.changed {
            println!("fast-pytest: no affected test files to run.");
        } else {
            println!("fast-pytest: no matching test files found.");
        }
        return Ok(empty_discovery_exit_code(opts.changed));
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

    let pytest_cmd = opts
        .pytest_cmd
        .unwrap_or_else(|| detect_pytest_cmd(&opts.root));

    let record_timings = opts.use_cache && !has_partial_run_flags(&opts.extra_pytest_args);

    let config = RunConfig {
        root: opts.root.clone(),
        pytest_cmd,
        extra_args: opts.extra_pytest_args,
        record_timings,
    };

    let verbose = opts.verbose;
    let summary = run_plan(&plan, &config, |sr| print_shard_result(sr, verbose))?;

    if record_timings && !summary.updated_timings.is_empty() {
        for (k, v) in summary.updated_timings {
            timing_cache.insert(k, v);
        }
        if let Err(e) = save_cache(&opts.cache_file, &timing_cache) {
            eprintln!("fast-pytest: warning: {e}");
        }
    }

    println!(
        "fast-pytest: {} in {:.2}s wall time",
        summary.outcome.verdict(),
        summary.wall_elapsed.as_secs_f64()
    );

    Ok(ExitCode::from(summary.outcome.exit_code()))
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
    if root.join("uv.lock").is_file()
        && Command::new("uv")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    {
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
    parse_args_from(env::args().skip(1), &cwd)
}

fn parse_args_from<I>(args: I, cwd: &Path) -> Result<Option<CliOptions>, String>
where
    I: IntoIterator<Item = String>,
{
    let mut args = args.into_iter();
    let mut raw_root = cwd.to_path_buf();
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
                jobs = parse_jobs_value(&val)?;
            }
            "--root" => {
                let val = args
                    .next()
                    .ok_or_else(|| "missing value for --root".to_string())?;
                raw_root = PathBuf::from(val);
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
                pytest_cmd = Some(parse_pytest_cmd(&val)?);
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
            other if other.starts_with("-j") && other.len() > 2 => {
                let raw = &other[2..];
                let val = raw.strip_prefix('=').unwrap_or(raw);
                jobs = parse_jobs_value(val)?;
            }
            other if other.starts_with("--") && other.contains('=') => {
                let Some((flag, val)) = other.split_once('=') else {
                    unreachable!();
                };
                match flag {
                    "--jobs" => jobs = parse_jobs_value(val)?,
                    "--root" => raw_root = PathBuf::from(val),
                    "--base" => {
                        base_ref = Some(val.to_string());
                        changed = true;
                    }
                    "--serial-pattern" => serial_patterns.push(val.to_string()),
                    "--pytest" => pytest_cmd = Some(parse_pytest_cmd(val)?),
                    "--cache-file" => cache_file_override = Some(PathBuf::from(val)),
                    _ => {
                        return Err(format!(
                            "unknown option '{other}' (pass extra pytest flags after `--`)"
                        ));
                    }
                }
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

    let root = resolve_root(&raw_root, cwd)?;
    let cache_file = match cache_file_override {
        Some(path) => resolve_path(&path, cwd),
        None => root.join(".fast-pytest-cache.json"),
    };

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

fn parse_jobs_value(val: &str) -> Result<usize, String> {
    let jobs = val
        .parse::<usize>()
        .map_err(|_| format!("invalid --jobs value: {val}"))?;
    if jobs == 0 {
        return Err("--jobs must be at least 1".to_string());
    }
    Ok(jobs)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let dir = std::env::temp_dir().join(format!(
                "fast-pytest-main-{tag}-{}-{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("create test temp dir");
            Self(dir)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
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
        let tmp = TestDir::new("rel-root");
        let backend = tmp.0.join("backend");
        fs::create_dir_all(&backend).unwrap();

        let opts = parse_args_from(
            [
                "--root".to_string(),
                "./backend".to_string(),
                "--cache-file".to_string(),
                "backend/.custom-cache.json".to_string(),
            ],
            &tmp.0,
        )
        .unwrap()
        .expect("expected CliOptions");

        assert!(opts.root.is_absolute());
        assert_eq!(opts.root, resolve_path(Path::new("backend"), &tmp.0));
        assert!(opts.cache_file.is_absolute());
        assert_eq!(
            opts.cache_file.strip_prefix(&opts.root).unwrap(),
            Path::new(".custom-cache.json")
        );
    }

    #[test]
    fn parse_args_from_should_reject_missing_root_directory() {
        let tmp = TestDir::new("missing-root");
        let err = parse_args_from(["--root".to_string(), "does-not-exist".to_string()], &tmp.0)
            .err()
            .expect("expected error for missing --root");

        assert!(
            err.contains("root path does not exist or is not a directory"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn detect_pytest_cmd_should_return_absolute_venv_path_for_normalized_root() {
        let tmp = TestDir::new("venv-abs");
        let backend = tmp.0.join("backend");
        let venv_pytest = if cfg!(windows) {
            backend.join(".venv").join("Scripts").join("pytest.exe")
        } else {
            backend.join(".venv").join("bin").join("pytest")
        };
        fs::create_dir_all(venv_pytest.parent().unwrap()).unwrap();
        fs::write(&venv_pytest, "").unwrap();

        let opts = parse_args_from(["--root".to_string(), "backend".to_string()], &tmp.0)
            .unwrap()
            .expect("expected CliOptions");
        let cmd = detect_pytest_cmd(&opts.root);

        assert!(cmd.program.is_absolute());
        assert_eq!(cmd.program, resolve_path(&venv_pytest, &tmp.0));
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

        let tmp = TestDir::new("spaced-pytest-bin");
        let spaced_dir = tmp.0.join("Program Files").join("Python");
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
        let tmp = TestDir::new("equals-flags");
        let backend = tmp.0.join("backend");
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
            &tmp.0,
        )
        .unwrap()
        .expect("expected CliOptions");

        assert_eq!(opts.jobs, 6);
        assert_eq!(opts.root, resolve_path(Path::new("backend"), &tmp.0));
        assert!(opts.changed);
        assert_eq!(opts.base_ref.as_deref(), Some("main"));
        assert_eq!(opts.serial_patterns, vec!["*excel*".to_string()]);
        assert_eq!(opts.cache_file, resolve_path(Path::new("custom.json"), &tmp.0));
        let cmd = opts.pytest_cmd.expect("expected pytest_cmd");
        assert_eq!(cmd.program, PathBuf::from("python"));
        assert_eq!(cmd.args, vec!["-m", "pytest"]);

        let compact = parse_args_from(["-j3".to_string()], &tmp.0)
            .unwrap()
            .expect("expected CliOptions for -j3");
        assert_eq!(compact.jobs, 3);
    }

    #[test]
    fn empty_discovery_exit_code_should_be_5_outside_changed_mode_and_0_in_changed_mode() {
        assert_eq!(empty_discovery_exit_code(false), ExitCode::from(5));
        assert_eq!(empty_discovery_exit_code(true), ExitCode::SUCCESS);
    }
}
