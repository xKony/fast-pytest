use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicBool;

use crate::json::push_json_string;
use crate::process::run_child_cancellable_with_stdin;
use crate::runner::{PytestCmd, MAX_CMDLINE_LEN};
use crate::worker::{resolve_python_worker_cmd, PythonWorkerCmd};

use super::coverage_cli::finalize_coverage_cli_with_budget;
use super::coverage_config::{resolve_target_coverage_file, CoverageConfig};
use super::COVERAGE_FINALIZE_SCRIPT;

/// Exit code returned by [`COVERAGE_FINALIZE_SCRIPT`] (and `coverage report`) when
/// coverage finishes successfully except `--cov-fail-under` was not met.
const COVERAGE_FAIL_UNDER_EXIT_CODE: i32 = 2;

fn encode_coverage_payload(cov_cfg: &CoverageConfig, data_files: &[&PathBuf]) -> String {
    let mut json = String::with_capacity(256 + data_files.len() * 64);
    json.push_str(r#"{"data_files":["#);
    for (i, path) in data_files.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        push_json_string(&mut json, &path.to_string_lossy());
    }
    json.push_str(r#"],"append":"#);
    json.push_str(if cov_cfg.append { "true" } else { "false" });
    json.push_str(r#","rcfile":"#);
    match &cov_cfg.rcfile {
        Some(rc) => push_json_string(&mut json, rc),
        None => json.push_str("null"),
    }
    json.push_str(r#","fail_under":"#);
    match &cov_cfg.fail_under {
        Some(min) => push_json_string(&mut json, min),
        None => json.push_str("null"),
    }
    json.push_str(r#","precision":"#);
    match &cov_cfg.precision {
        Some(p) => push_json_string(&mut json, p),
        None => json.push_str("null"),
    }
    json.push_str(r#","reports":["#);
    for (i, spec) in cov_cfg.reports.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        let (kind, target) = match spec.split_once(':') {
            Some((k, t)) => (k, Some(t)),
            None => (spec.as_str(), None),
        };
        json.push_str(r#"{"kind":"#);
        push_json_string(&mut json, kind);
        json.push_str(r#","target":"#);
        match target {
            Some(t) => push_json_string(&mut json, t),
            None => json.push_str("null"),
        }
        json.push('}');
    }
    json.push_str("]}");
    json
}

fn finalize_coverage_single_process(
    py_cmd: &PythonWorkerCmd,
    cov_cfg: &CoverageConfig,
    existing: &[&PathBuf],
    root: &Path,
    temp_dir: &Path,
    cancel: &AtomicBool,
) -> Result<bool, String> {
    let script_path = temp_dir.join("fast_pytest_coverage.py");
    fs::write(&script_path, COVERAGE_FINALIZE_SCRIPT).map_err(|e| {
        format!(
            "failed to write coverage finalizer script {}: {e}",
            script_path.display()
        )
    })?;

    let payload = encode_coverage_payload(cov_cfg, existing);

    let mut cmd = Command::new(&py_cmd.program);
    cmd.args(&py_cmd.prefix_args);
    cmd.arg(&script_path);
    cmd.current_dir(root);
    cmd.env("PYTHONUTF8", "1");

    let abort = AtomicBool::new(false);
    let Some((status, stdout_bytes, stderr_bytes)) = run_child_cancellable_with_stdin(
        &mut cmd,
        "coverage finalizer",
        &py_cmd.program,
        Some(payload.as_bytes()),
        cancel,
        &abort,
    )?
    else {
        return Err("coverage finalization aborted".to_string());
    };

    let stdout = String::from_utf8_lossy(&stdout_bytes);
    let stderr = String::from_utf8_lossy(&stderr_bytes);
    if !stdout.trim().is_empty() {
        println!("{}", stdout.trim_end());
    }
    if !stderr.trim().is_empty() {
        eprintln!("{}", stderr.trim_end());
    }

    if status.success() || is_coverage_no_data_message(&format!("{stderr} {stdout}")) {
        return Ok(true);
    }
    if status.code() == Some(COVERAGE_FAIL_UNDER_EXIT_CODE) {
        return Ok(false);
    }
    Err(format!(
        "coverage finalization failed with status {status}: {}{}",
        stderr.trim(),
        if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            ""
        }
    ))
}

/// Combine isolated per-shard coverage files into the target `.coverage` file and render
/// any requested `--cov-report` outputs.
///
/// Uses a single Python process via the `coverage.Coverage` API when a Python interpreter
/// can be resolved from `pytest_cmd`, falling back to chunked `coverage` CLI invocations
/// for custom wrappers.
///
/// Returns `Ok(true)` if coverage succeeded (and met `--cov-fail-under` if set), or
/// `Ok(false)` if `--cov-fail-under` failed.
pub fn finalize_coverage(
    cov_cfg: &CoverageConfig,
    data_files: &[PathBuf],
    root: &Path,
    pytest_cmd: &PytestCmd,
    resolved_python: Option<&PythonWorkerCmd>,
    temp_dir: &Path,
    cancel: &AtomicBool,
) -> Result<bool, String> {
    let existing: Vec<&PathBuf> = data_files.iter().filter(|p| p.is_file()).collect();
    if existing.is_empty() {
        println!("\nWARNING: Failed to generate report: No data to report.\n");
        return Ok(true);
    }

    let owned_py;
    let py_cmd = match resolved_python {
        Some(cmd) => Some(cmd),
        None => {
            owned_py = resolve_python_worker_cmd(pytest_cmd);
            owned_py.as_ref()
        }
    };
    if let Some(py_cmd) = py_cmd {
        return finalize_coverage_single_process(
            py_cmd, cov_cfg, &existing, root, temp_dir, cancel,
        );
    }

    let target_cov_file = resolve_target_coverage_file(root, cov_cfg.rcfile.as_deref());
    finalize_coverage_cli_with_budget(
        cov_cfg,
        &existing,
        &target_cov_file,
        root,
        pytest_cmd,
        MAX_CMDLINE_LEN,
        cancel,
    )
}

pub(super) fn is_coverage_no_data_message(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("no data to report")
        || lower.contains("no data to combine")
        || lower.contains("no usable data files")
}

#[cfg(test)]
mod tests {
    use std::env;

    use super::*;

    #[test]
    fn encode_coverage_payload_should_escape_paths_and_serialize_all_fields() {
        let p1 = PathBuf::from(r"C:\tmp\cov-0");
        let p2 = PathBuf::from(r#"C:\tmp\cov "1""#);
        let refs = [&p1, &p2];
        let cfg = CoverageConfig {
            reports: vec![
                "term-missing:skip-covered".to_string(),
                "xml:reports/cov.xml".to_string(),
                "html".to_string(),
            ],
            fail_under: Some("80".to_string()),
            append: true,
            rcfile: Some("pyproject.toml".to_string()),
            no_cov_on_fail: false,
            precision: Some("2".to_string()),
        };

        let json = encode_coverage_payload(&cfg, &refs);
        assert!(json.contains(r#""data_files":["C:\\tmp\\cov-0","C:\\tmp\\cov \"1\""]"#));
        assert!(json.contains(r#""append":true"#));
        assert!(json.contains(r#""rcfile":"pyproject.toml""#));
        assert!(json.contains(r#""fail_under":"80""#));
        assert!(json.contains(r#""precision":"2""#));
        assert!(json.contains(r#"{"kind":"term-missing","target":"skip-covered"}"#));
        assert!(json.contains(r#"{"kind":"xml","target":"reports/cov.xml"}"#));
        assert!(json.contains(r#"{"kind":"html","target":null}"#));
    }

    #[test]
    fn finalize_coverage_single_process_should_combine_render_all_reports_and_check_fail_under() {
        let python = if Command::new("python").arg("--version").output().is_ok() {
            "python"
        } else if Command::new("python3").arg("--version").output().is_ok() {
            "python3"
        } else {
            eprintln!("skipping python single-process coverage test: python not found");
            return;
        };

        let dir = crate::process::TempDir::create().expect("create temp dir");
        let pkg_dir = dir.path().join("coverage");
        fs::create_dir_all(&pkg_dir).expect("create fake coverage pkg");
        let log_path = dir.path().join("calls.json");

        fs::write(
            pkg_dir.join("results.py"),
            "def should_fail_under(total, fail_under, precision):\n    return round(total, precision) < fail_under\n",
        )
        .expect("write fake results.py");
        fs::write(
            pkg_dir.join("__init__.py"),
            r#"import json, os, types

class Coverage:
    def __init__(self, data_file=None, config_file=True):
        self.data_file = data_file or ".coverage"
        self.config_file = config_file
        cfg_fail_under = float(os.environ.get("FAKE_COV_CONFIG_FAIL_UNDER", "0"))
        self.config = types.SimpleNamespace(precision=1, fail_under=cfg_fail_under, data_file=self.data_file)
        self.calls = []
        self._total = float(os.environ.get("FAKE_COV_TOTAL", "85.0"))

    def _record(self, name, **kwargs):
        self.calls.append({"op": name, **kwargs})
        with open(os.environ["FAKE_COV_LOG"], "w", encoding="utf-8") as fh:
            json.dump({"data_file": self.data_file, "config_file": self.config_file, "calls": self.calls}, fh)

    def load(self):
        self._record("load")

    def combine(self, data_paths=None, strict=False, keep=False):
        if os.environ.get("FAKE_COV_COMBINE_FAIL") == "1":
            raise RuntimeError("boom combine")
        self._record("combine", data_paths=list(data_paths or []), strict=strict, keep=keep)

    def save(self):
        self._record("save")

    def report(self, file=None, show_missing=False, skip_covered=False, precision=None, output_format=None):
        self._record(
            "report",
            show_missing=show_missing,
            skip_covered=skip_covered,
            precision=precision,
            output_format=output_format,
        )
        if file is not None:
            if output_format == "markdown":
                file.write("| Name | Stmts | Miss | Cover |\n")
            else:
                file.write(f"TOTAL {self._total:.1f}%\n")
        return self._total

    def xml_report(self, outfile=None):
        self._record("xml_report", outfile=outfile)
        return self._total

    def html_report(self, directory=None, precision=None):
        self._record("html_report", directory=directory, precision=precision)
        return self._total

    def json_report(self, outfile=None):
        self._record("json_report", outfile=outfile)
        return self._total

    def lcov_report(self, outfile=None):
        self._record("lcov_report", outfile=outfile)
        return self._total

    def annotate(self, directory=None):
        self._record("annotate", directory=directory)
"#,
        )
        .expect("write fake coverage/__init__.py");

        let d0 = dir.path().join("cov-0");
        let d1 = dir.path().join("cov-1");
        fs::write(&d0, b"0").expect("write cov-0");
        fs::write(&d1, b"1").expect("write cov-1");
        let target = dir.path().join(".coverage");
        fs::write(&target, b"existing").expect("write existing .coverage");

        // Run directly via python with PYTHONPATH pointing to our fake package.
        let prev_pythonpath = env::var_os("PYTHONPATH");
        let prev_log = env::var_os("FAKE_COV_LOG");
        let prev_total = env::var_os("FAKE_COV_TOTAL");
        let prev_fail = env::var_os("FAKE_COV_COMBINE_FAIL");
        let prev_cfg_fail_under = env::var_os("FAKE_COV_CONFIG_FAIL_UNDER");

        env::set_var("PYTHONPATH", dir.path());
        env::set_var("FAKE_COV_LOG", &log_path);
        env::set_var("FAKE_COV_TOTAL", "85.0");
        env::remove_var("FAKE_COV_COMBINE_FAIL");
        env::remove_var("FAKE_COV_CONFIG_FAIL_UNDER");

        let py_cmd = PythonWorkerCmd {
            program: PathBuf::from(python),
            prefix_args: Vec::new(),
            extra_pytest_args: Vec::new(),
        };
        let cfg = CoverageConfig {
            reports: vec![
                "term-missing:skip-covered".to_string(),
                "xml:reports/cov.xml".to_string(),
                "html:htmlcov".to_string(),
                "json:cov.json".to_string(),
                "lcov:cov.lcov".to_string(),
                "annotate:ann".to_string(),
            ],
            fail_under: Some("80".to_string()),
            append: true,
            rcfile: Some("pyproject.toml".to_string()),
            no_cov_on_fail: false,
            precision: Some("2".to_string()),
        };

        let cancel = AtomicBool::new(false);
        let ok = finalize_coverage_single_process(
            &py_cmd,
            &cfg,
            &[&d0, &d1],
            dir.path(),
            dir.path(),
            &cancel,
        )
        .expect("single-process coverage pass");
        assert!(ok);

        let log_json = fs::read_to_string(&log_path).expect("read fake coverage log");
        let ops: Vec<&str> = log_json
            .split("\"op\": \"")
            .skip(1)
            .filter_map(|part| part.split('"').next())
            .collect();
        assert_eq!(
            ops,
            vec![
                "load",
                "combine",
                "save",
                "report",
                "xml_report",
                "html_report",
                "json_report",
                "lcov_report",
                "annotate",
            ]
        );
        assert!(log_json.contains("\"config_file\": \"pyproject.toml\""));
        assert!(log_json.contains("\"show_missing\": true"));
        assert!(log_json.contains("\"skip_covered\": true"));
        assert!(log_json.contains("\"outfile\": \"reports/cov.xml\""));
        assert!(log_json.contains("\"directory\": \"htmlcov\""));
        assert!(log_json.contains("\"outfile\": \"cov.json\""));
        assert!(log_json.contains("\"outfile\": \"cov.lcov\""));
        assert!(log_json.contains("\"directory\": \"ann\""));

        // Verify silent fail-under check (no term report) returns Ok(false).
        env::set_var("FAKE_COV_TOTAL", "50.0");
        let silent_cfg = CoverageConfig {
            reports: vec!["xml:reports/cov.xml".to_string()],
            fail_under: Some("80".to_string()),
            append: false,
            rcfile: None,
            no_cov_on_fail: false,
            precision: None,
        };
        let threshold_ok = finalize_coverage_single_process(
            &py_cmd,
            &silent_cfg,
            &[&d0],
            dir.path(),
            dir.path(),
            &cancel,
        )
        .expect("silent fail-under check should return Ok(false)");
        assert!(!threshold_ok);

        // Verify fail_under from coverage config file is honored when CLI flag is omitted.
        env::set_var("FAKE_COV_CONFIG_FAIL_UNDER", "80.0");
        let config_threshold_cfg = CoverageConfig {
            reports: vec!["xml:reports/cov.xml".to_string()],
            fail_under: None,
            append: false,
            rcfile: None,
            no_cov_on_fail: false,
            precision: None,
        };
        let config_threshold_ok = finalize_coverage_single_process(
            &py_cmd,
            &config_threshold_cfg,
            &[&d0],
            dir.path(),
            dir.path(),
            &cancel,
        )
        .expect("config fail_under check should return Ok(false)");
        assert!(!config_threshold_ok);
        env::remove_var("FAKE_COV_CONFIG_FAIL_UNDER");

        // Verify combine errors propagate as Err.
        env::set_var("FAKE_COV_COMBINE_FAIL", "1");
        let err = finalize_coverage_single_process(
            &py_cmd,
            &silent_cfg,
            &[&d0],
            dir.path(),
            dir.path(),
            &cancel,
        )
        .expect_err("combine failure should return Err");
        assert!(err.contains("boom combine"), "unexpected error: {err}");

        // Verify cancellation returns interrupted error without spawning.
        let cancelled = AtomicBool::new(true);
        let cancel_err = finalize_coverage_single_process(
            &py_cmd,
            &silent_cfg,
            &[&d0],
            dir.path(),
            dir.path(),
            &cancelled,
        )
        .expect_err("cancelled coverage finalizer should return Err");
        assert!(
            cancel_err.contains("interrupted"),
            "unexpected error: {cancel_err}"
        );

        match prev_pythonpath {
            Some(v) => env::set_var("PYTHONPATH", v),
            None => env::remove_var("PYTHONPATH"),
        }
        match prev_log {
            Some(v) => env::set_var("FAKE_COV_LOG", v),
            None => env::remove_var("FAKE_COV_LOG"),
        }
        match prev_total {
            Some(v) => env::set_var("FAKE_COV_TOTAL", v),
            None => env::remove_var("FAKE_COV_TOTAL"),
        }
        match prev_fail {
            Some(v) => env::set_var("FAKE_COV_COMBINE_FAIL", v),
            None => env::remove_var("FAKE_COV_COMBINE_FAIL"),
        }
        match prev_cfg_fail_under {
            Some(v) => env::set_var("FAKE_COV_CONFIG_FAIL_UNDER", v),
            None => env::remove_var("FAKE_COV_CONFIG_FAIL_UNDER"),
        }
    }
}
