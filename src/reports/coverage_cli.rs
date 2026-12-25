use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicBool;

use crate::process::run_child_cancellable;
use crate::runner::{chunk_for_cmdline, PytestCmd};
use crate::worker::resolve_python_worker_cmd;

use super::coverage_config::CoverageConfig;
use super::coverage_finalize::is_coverage_no_data_message;

/// Derive a `python -m coverage` (or `coverage`) command matching the active `PytestCmd`.
fn build_coverage_cmd(pytest_cmd: &PytestCmd) -> (PathBuf, Vec<String>) {
    if let Some(mut py) = resolve_python_worker_cmd(pytest_cmd) {
        py.prefix_args.push("-m".to_string());
        py.prefix_args.push("coverage".to_string());
        return (py.program, py.prefix_args);
    }

    // Fallback to `coverage` on PATH.
    (PathBuf::from("coverage"), Vec::new())
}

pub(super) fn finalize_coverage_cli_with_budget(
    cov_cfg: &CoverageConfig,
    existing: &[&PathBuf],
    target_cov_file: &Path,
    root: &Path,
    pytest_cmd: &PytestCmd,
    max_cmdline_len: usize,
    cancel: &AtomicBool,
) -> Result<bool, String> {
    let (cov_prog, cov_prefix_args) = build_coverage_cmd(pytest_cmd);
    let abort = AtomicBool::new(false);

    // 1. Combine shard coverage files into the target coverage file, chunking invocations
    //    within `max_cmdline_len` so large suites never exceed OS command-line limits.
    let base_len = cov_prog.as_os_str().len()
        + cov_prefix_args.iter().map(|a| a.len() + 3).sum::<usize>()
        + " combine --append ".len()
        + cov_cfg
            .rcfile
            .as_ref()
            .map_or(0, |rc| "--rcfile=".len() + rc.len() + 3);
    let chunks = chunk_for_cmdline(existing, base_len, max_cmdline_len, |p| p.as_os_str().len());

    for (chunk_idx, chunk) in chunks.into_iter().enumerate() {
        let mut combine = Command::new(&cov_prog);
        combine.args(&cov_prefix_args);
        combine.arg("combine");
        if cov_cfg.append || chunk_idx > 0 {
            combine.arg("--append");
        }
        if let Some(rc) = &cov_cfg.rcfile {
            combine.arg(format!("--rcfile={rc}"));
        }
        for file in chunk {
            combine.arg(file);
        }
        combine.current_dir(root);
        combine.env("COVERAGE_FILE", target_cov_file);
        combine.env("PYTHONUTF8", "1");

        let Some((combine_status, combine_stdout, combine_stderr)) =
            run_child_cancellable(&mut combine, "coverage combine", &cov_prog, cancel, &abort)?
        else {
            return Err("coverage combine aborted".to_string());
        };
        if !combine_status.success() {
            let stderr = String::from_utf8_lossy(&combine_stderr);
            let stdout = String::from_utf8_lossy(&combine_stdout);
            if is_coverage_no_data_message(&format!("{stderr} {stdout}")) {
                println!("\nWARNING: Failed to generate report: No data to report.\n");
                return Ok(true);
            }
            return Err(format!(
                "coverage combine failed: {}{}",
                stderr.trim(),
                if stderr.trim().is_empty() {
                    stdout.trim()
                } else {
                    ""
                }
            ));
        }
    }

    // 2. Render requested reports (and enforce --cov-fail-under if set).
    let mut passed_threshold = true;
    let mut checked_fail_under = false;

    for spec in &cov_cfg.reports {
        let (kind, target) = match spec.split_once(':') {
            Some((k, t)) => (k, Some(t)),
            None => (spec.as_str(), None),
        };

        let mut cmd = Command::new(&cov_prog);
        cmd.args(&cov_prefix_args);
        cmd.current_dir(root);
        cmd.env("COVERAGE_FILE", target_cov_file);
        cmd.env("PYTHONUTF8", "1");

        match kind {
            "term" | "term-missing" => {
                cmd.arg("report");
                if kind == "term-missing" {
                    cmd.arg("-m");
                }
                if target == Some("skip-covered") {
                    cmd.arg("--skip-covered");
                }
                if let Some(p) = &cov_cfg.precision {
                    cmd.arg(format!("--precision={p}"));
                }
                if let Some(min) = &cov_cfg.fail_under {
                    cmd.arg(format!("--fail-under={min}"));
                    checked_fail_under = true;
                }
            }
            "markdown" | "markdown-append" => {
                cmd.arg("report").arg("--format=markdown");
                if let Some(p) = &cov_cfg.precision {
                    cmd.arg(format!("--precision={p}"));
                }
            }
            "xml" => {
                cmd.arg("xml");
                if let Some(out_file) = target {
                    cmd.arg("-o").arg(out_file);
                }
            }
            "html" => {
                cmd.arg("html");
                if let Some(out_dir) = target {
                    cmd.arg("-d").arg(out_dir);
                }
            }
            "json" => {
                cmd.arg("json");
                if let Some(out_file) = target {
                    cmd.arg("-o").arg(out_file);
                }
            }
            "lcov" => {
                cmd.arg("lcov");
                if let Some(out_file) = target {
                    cmd.arg("-o").arg(out_file);
                }
            }
            "annotate" => {
                cmd.arg("annotate");
                if let Some(out_dir) = target {
                    cmd.arg("-d").arg(out_dir);
                }
            }
            _ => continue,
        }

        if let Some(rc) = &cov_cfg.rcfile {
            cmd.arg(format!("--rcfile={rc}"));
        }

        let label = format!("coverage {kind}");
        let Some((status, stdout_bytes, stderr_bytes)) =
            run_child_cancellable(&mut cmd, &label, &cov_prog, cancel, &abort)?
        else {
            return Err(format!("coverage {kind} aborted"));
        };
        let stdout = String::from_utf8_lossy(&stdout_bytes);
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        if is_coverage_no_data_message(&format!("{stderr} {stdout}")) {
            println!("\nWARNING: Failed to generate report: No data to report.\n");
            return Ok(true);
        }
        if matches!(kind, "markdown" | "markdown-append") && status.success() {
            let report_path = target.unwrap_or("coverage.md");
            let write_result = if kind == "markdown-append" {
                fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(root.join(report_path))
                    .and_then(|mut f| f.write_all(stdout.as_bytes()))
            } else {
                fs::write(root.join(report_path), stdout.as_bytes())
            };
            write_result
                .map_err(|e| format!("failed to write markdown report {report_path}: {e}"))?;
        } else if !stdout.trim().is_empty() {
            println!("{}", stdout.trim_end());
        }
        if !stderr.trim().is_empty() {
            eprintln!("{}", stderr.trim_end());
        }
        if !status.success() {
            if matches!(kind, "term" | "term-missing") && cov_cfg.fail_under.is_some() {
                passed_threshold = false;
            } else {
                return Err(format!("coverage {kind} failed with status {status}"));
            }
        }
    }

    // If --cov-fail-under was set without a term report, run a silent threshold check.
    if let Some(min) = &cov_cfg.fail_under {
        if !checked_fail_under {
            let mut cmd = Command::new(&cov_prog);
            cmd.args(&cov_prefix_args);
            cmd.arg("report").arg(format!("--fail-under={min}"));
            if let Some(rc) = &cov_cfg.rcfile {
                cmd.arg(format!("--rcfile={rc}"));
            }
            cmd.current_dir(root);
            cmd.env("COVERAGE_FILE", target_cov_file);
            cmd.env("PYTHONUTF8", "1");
            let Some((status, stdout_bytes, stderr_bytes)) = run_child_cancellable(
                &mut cmd,
                "coverage threshold check",
                &cov_prog,
                cancel,
                &abort,
            )?
            else {
                return Err("coverage threshold check aborted".to_string());
            };
            let stdout = String::from_utf8_lossy(&stdout_bytes);
            let stderr = String::from_utf8_lossy(&stderr_bytes);
            if is_coverage_no_data_message(&format!("{stderr} {stdout}")) {
                println!("\nWARNING: Failed to generate report: No data to report.\n");
                return Ok(true);
            }
            if !status.success() {
                if !stdout.trim().is_empty() {
                    println!("{}", stdout.trim_end());
                }
                passed_threshold = false;
            }
        }
    }

    Ok(passed_threshold)
}

#[cfg(test)]
mod tests {
    use super::super::coverage_config::resolve_target_coverage_file;
    use super::*;

    fn chunk_paths_for_cmdline<'a>(
        paths: &'a [&'a PathBuf],
        base_len: usize,
        max_cmdline_len: usize,
    ) -> Vec<&'a [&'a PathBuf]> {
        chunk_for_cmdline(paths, base_len, max_cmdline_len, |p| p.as_os_str().len())
    }

    fn finalize_coverage_with_budget(
        cov_cfg: &CoverageConfig,
        data_files: &[PathBuf],
        root: &Path,
        pytest_cmd: &PytestCmd,
        max_cmdline_len: usize,
    ) -> Result<bool, String> {
        let existing: Vec<&PathBuf> = data_files.iter().filter(|p| p.is_file()).collect();
        if existing.is_empty() {
            return Ok(true);
        }
        let target_cov_file = resolve_target_coverage_file(root, cov_cfg.rcfile.as_deref());
        let cancel = AtomicBool::new(false);
        finalize_coverage_cli_with_budget(
            cov_cfg,
            &existing,
            &target_cov_file,
            root,
            pytest_cmd,
            max_cmdline_len,
            &cancel,
        )
    }

    #[test]
    fn chunk_paths_for_cmdline_should_respect_budget_and_preserve_all_paths() {
        let owned: Vec<PathBuf> = (0..10)
            .map(|i| PathBuf::from(format!("/tmp/fast-pytest/coverage-w0-u{i:03}")))
            .collect();
        let refs: Vec<&PathBuf> = owned.iter().collect();

        // Each path is 34 chars + 3 = 37 chars; base 30 + 2 paths = 104 <= 110, 3 paths = 141 > 110.
        let chunks = chunk_paths_for_cmdline(&refs, 30, 110);
        assert_eq!(chunks.len(), 5);
        assert!(chunks.iter().all(|c| c.len() == 2));
        let flattened: Vec<&PathBuf> = chunks.into_iter().flat_map(|c| c.iter().copied()).collect();
        assert_eq!(flattened, refs);
    }

    #[test]
    fn finalize_coverage_should_chunk_combine_invocations_and_append_subsequent_chunks() {
        let temp_dir = crate::process::TempDir::create().expect("create temp dir");
        let dir = temp_dir.path();

        let log_file = dir.join("combine-calls.log");
        let stub = if cfg!(windows) {
            let script = dir.join("fake_python.cmd");
            let body = format!(
                "@echo off\r\necho %*>>\"{}\"\r\nexit /b 0\r\n",
                log_file.display()
            );
            fs::write(&script, body).expect("write fake_python.cmd");
            script
        } else {
            #[cfg(unix)]
            use std::os::unix::fs::PermissionsExt;
            let script = dir.join("fake_python.sh");
            let body = format!(
                "#!/bin/sh\necho \"$*\" >> \"{}\"\nexit 0\n",
                log_file.display()
            );
            fs::write(&script, body).expect("write fake_python.sh");
            #[cfg(unix)]
            fs::set_permissions(&script, fs::Permissions::from_mode(0o755))
                .expect("chmod fake_python.sh");
            script
        };

        let mut data_files = Vec::new();
        for i in 0..8 {
            let path = dir.join(format!("coverage-shard-{i:02}"));
            fs::write(&path, b"cov").expect("write dummy cov file");
            data_files.push(path);
        }

        let cov_cfg = CoverageConfig {
            reports: Vec::new(),
            fail_under: None,
            append: false,
            rcfile: None,
            no_cov_on_fail: false,
            precision: None,
        };
        let pytest_cmd = PytestCmd::new(&stub, vec!["-m".to_string(), "pytest".to_string()]);

        // Small budget forces multiple `coverage combine` invocations.
        let ok = finalize_coverage_with_budget(&cov_cfg, &data_files, dir, &pytest_cmd, 180)
            .expect("finalize_coverage_with_budget");
        assert!(ok);

        let log_text = fs::read_to_string(&log_file).expect("read combine-calls.log");
        let lines: Vec<&str> = log_text.lines().filter(|l| !l.trim().is_empty()).collect();
        assert!(
            lines.len() >= 2,
            "expected multiple chunked combine calls, got:\n{log_text}"
        );
        assert!(
            !lines[0].contains("--append"),
            "first chunk should not pass --append when cov_cfg.append is false: {}",
            lines[0]
        );
        for line in &lines[1..] {
            assert!(
                line.contains("--append"),
                "subsequent chunks must pass --append: {line}"
            );
        }
        for i in 0..8 {
            let marker = format!("coverage-shard-{i:02}");
            assert!(
                log_text.contains(&marker),
                "missing {marker} in combine calls:\n{log_text}"
            );
        }
    }

    #[test]
    fn build_coverage_cmd_should_reuse_python_resolver_and_fallback_to_coverage() {
        let py_cmd = PytestCmd::new(
            "/venv/bin/python",
            vec!["-m".to_string(), "pytest".to_string(), "-q".to_string()],
        );
        assert_eq!(
            build_coverage_cmd(&py_cmd),
            (
                PathBuf::from("/venv/bin/python"),
                vec!["-m".to_string(), "coverage".to_string()],
            )
        );

        let uv_cmd = PytestCmd::new(
            "uv",
            vec![
                "run".to_string(),
                "--no-sync".to_string(),
                "pytest".to_string(),
            ],
        );
        assert_eq!(
            build_coverage_cmd(&uv_cmd),
            (
                PathBuf::from("uv"),
                vec![
                    "run".to_string(),
                    "--no-sync".to_string(),
                    "python".to_string(),
                    "-m".to_string(),
                    "coverage".to_string(),
                ],
            )
        );

        let wrapper_cmd = PytestCmd::new("/custom/my-pytest-wrapper", vec![]);
        assert_eq!(
            build_coverage_cmd(&wrapper_cmd),
            (PathBuf::from("coverage"), Vec::new())
        );
    }

    #[test]
    fn build_coverage_cmd_should_not_duplicate_python_for_uv_run_python_module_pytest() {
        let uv_no_sync = PytestCmd::new(
            "uv",
            vec![
                "run".to_string(),
                "--no-sync".to_string(),
                "python".to_string(),
                "-m".to_string(),
                "pytest".to_string(),
            ],
        );
        assert_eq!(
            build_coverage_cmd(&uv_no_sync),
            (
                PathBuf::from("uv"),
                vec![
                    "run".to_string(),
                    "--no-sync".to_string(),
                    "python".to_string(),
                    "-m".to_string(),
                    "coverage".to_string(),
                ],
            )
        );

        let uv_with_extra = PytestCmd::new(
            "uv",
            vec![
                "run".to_string(),
                "python".to_string(),
                "-m".to_string(),
                "pytest".to_string(),
                "-q".to_string(),
            ],
        );
        assert_eq!(
            build_coverage_cmd(&uv_with_extra),
            (
                PathBuf::from("uv"),
                vec![
                    "run".to_string(),
                    "python".to_string(),
                    "-m".to_string(),
                    "coverage".to_string(),
                ],
            )
        );
    }
}
