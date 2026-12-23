//! Git change inspection, `--base` revision validation, and NUL-delimited diff parsing.

use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;

/// Validates a user-supplied `--base` Git revision before passing it to `git diff`.
pub(crate) fn validate_base_ref(base: &str) -> Result<(), String> {
    if base.trim().is_empty() {
        return Err("invalid --base ref: value cannot be empty".to_string());
    }
    if base.starts_with('-') {
        return Err(format!(
            "invalid --base ref '{base}': must not start with '-'"
        ));
    }
    if base.chars().any(char::is_control) {
        return Err("invalid --base ref: must not contain control characters".to_string());
    }
    Ok(())
}

pub(super) fn collect_git_changed_files(
    root: &Path,
    base_ref: Option<&str>,
    ignored_cache_keys: &[String],
) -> Result<BTreeSet<String>, String> {
    if let Some(base) = base_ref {
        validate_base_ref(base)?;
    }

    // Run independent git subprocesses concurrently; git spawn overhead dominates on Windows.
    let (prefix_res, status_res, diff_res) = std::thread::scope(|s| {
        let prefix_handle = s.spawn(|| git_repo_prefix(root));
        let diff_handle = base_ref.map(|base| s.spawn(move || git_diff_output(root, base)));
        let status_res = git_status_output(root);

        let prefix_res = prefix_handle
            .join()
            .unwrap_or_else(|_| Err("git rev-parse thread panicked".to_string()));
        let diff_res = diff_handle.map(|h| {
            h.join()
                .unwrap_or_else(|_| Err("git diff thread panicked".to_string()))
        });
        (prefix_res, status_res, diff_res)
    });

    let repo_prefix = prefix_res?;
    let status_stdout = status_res?;
    let diff_stdout = diff_res.transpose()?;

    let mut changed = BTreeSet::new();
    // Unstaged + staged + untracked files (NUL-delimited, expanding untracked directories).
    parse_porcelain_z(
        &status_stdout,
        &repo_prefix,
        ignored_cache_keys,
        &mut changed,
    );

    // Committed changes since base_ref, if provided (--no-renames reports both old & new paths).
    if let Some(stdout) = diff_stdout {
        parse_nul_paths(&stdout, &repo_prefix, ignored_cache_keys, &mut changed);
    }

    Ok(changed)
}

fn run_git(root: &Path, args: &[&str], spawn_err: &str, exit_err: &str) -> Result<Vec<u8>, String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .map_err(|e| format!("{spawn_err}: {e}"))?;

    if !out.status.success() {
        return Err(format!(
            "{exit_err}: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }

    Ok(out.stdout)
}

/// Returns `root`'s path relative to the Git repository root with a trailing `/` (or `""` at root).
fn git_repo_prefix(root: &Path) -> Result<String, String> {
    let stdout = run_git(
        root,
        &["rev-parse", "--show-prefix"],
        "failed to run git rev-parse",
        "git rev-parse --show-prefix failed",
    )?;
    Ok(String::from_utf8_lossy(&stdout)
        .trim_end_matches(['\r', '\n'])
        .replace('\\', "/"))
}

fn git_status_output(root: &Path) -> Result<Vec<u8>, String> {
    run_git(
        root,
        &["status", "--porcelain", "-z", "-uall"],
        "failed to run git status",
        "git status failed",
    )
}

fn git_diff_output(root: &Path, base: &str) -> Result<Vec<u8>, String> {
    let range = format!("{base}...HEAD");
    run_git(
        root,
        &["diff", "--name-only", "--no-renames", "-z", &range, "--"],
        "failed to run git diff",
        &format!("git diff against {base} failed"),
    )
}

fn parse_porcelain_z(
    stdout: &[u8],
    repo_prefix: &str,
    ignored_cache_keys: &[String],
    out: &mut BTreeSet<String>,
) {
    let mut entries = stdout.split(|&b| b == 0);
    while let Some(entry) = entries.next() {
        if entry.len() <= 3 {
            continue;
        }
        let x = entry[0];
        let y = entry[1];
        let path = String::from_utf8_lossy(&entry[3..]).replace('\\', "/");
        insert_if_relevant(&path, repo_prefix, ignored_cache_keys, out);

        // In `git status --porcelain -z`, rename ('R') and copy ('C') records are followed
        // by a second NUL-terminated path containing the original path.
        if matches!(x, b'R' | b'C') || matches!(y, b'R' | b'C') {
            if let Some(orig) = entries.next() {
                if !orig.is_empty() {
                    let orig_path = String::from_utf8_lossy(orig).replace('\\', "/");
                    insert_if_relevant(&orig_path, repo_prefix, ignored_cache_keys, out);
                }
            }
        }
    }
}

fn parse_nul_paths(
    stdout: &[u8],
    repo_prefix: &str,
    ignored_cache_keys: &[String],
    out: &mut BTreeSet<String>,
) {
    for entry in stdout.split(|&b| b == 0) {
        if entry.is_empty() {
            continue;
        }
        let path = String::from_utf8_lossy(entry).replace('\\', "/");
        insert_if_relevant(&path, repo_prefix, ignored_cache_keys, out);
    }
}

fn insert_if_relevant(
    git_path: &str,
    repo_prefix: &str,
    ignored_cache_keys: &[String],
    out: &mut BTreeSet<String>,
) {
    let Some(rel) = strip_repo_prefix(git_path, repo_prefix) else {
        return;
    };
    if !rel.is_empty() && !is_ignored_changed_file(rel, ignored_cache_keys) {
        out.insert(rel.to_string());
    }
}

fn strip_repo_prefix<'a>(git_path: &'a str, repo_prefix: &str) -> Option<&'a str> {
    if repo_prefix.is_empty() {
        Some(git_path)
    } else {
        git_path.strip_prefix(repo_prefix)
    }
}

fn is_ignored_changed_file(path: &str, ignored_cache_keys: &[String]) -> bool {
    path == ".fast-pytest-cache.json"
        || path.ends_with("/.fast-pytest-cache.json")
        || ignored_cache_keys.iter().any(|key| path == key)
}

#[cfg(test)]
pub(super) fn run_test_git(cwd: &Path, args: &[&str]) {
    let out = Command::new("git")
        .args(args)
        .env(
            "GIT_CONFIG_GLOBAL",
            if cfg!(windows) { "NUL" } else { "/dev/null" },
        )
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .current_dir(cwd)
        .output()
        .expect("run git");
    assert!(
        out.status.success(),
        "git {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn parse_porcelain_z_should_handle_renames_spaces_unicode_and_monorepo_prefix() {
        let raw = concat!(
            "R  backend/src/new_mod.py\0backend/src/old_mod.py\0",
            "?? backend/tests/my test.py\0",
            " M backend/src/caf\u{00e9}.py\0",
            " M frontend/app.ts\0",
            "?? backend/.fast-pytest-cache.json\0",
        );
        let mut out = BTreeSet::new();
        parse_porcelain_z(raw.as_bytes(), "backend/", &[], &mut out);

        assert_eq!(
            out,
            BTreeSet::from([
                "src/caf\u{00e9}.py".to_string(),
                "src/new_mod.py".to_string(),
                "src/old_mod.py".to_string(),
                "tests/my test.py".to_string(),
            ])
        );
    }

    #[test]
    fn collect_git_changed_files_should_work_in_monorepo_subdir_with_untracked_dirs_and_renames() {
        let _guard = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = _guard.path().to_path_buf();
        let backend = repo_root.join("backend");
        fs::create_dir_all(backend.join("src")).unwrap();
        fs::create_dir_all(repo_root.join("frontend")).unwrap();

        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);
        run_test_git(&repo_root, &["config", "user.name", "Test"]);

        fs::write(backend.join("src/old_mod.py"), "x = 1\n").unwrap();
        fs::write(repo_root.join("frontend/index.ts"), "export {};\n").unwrap();
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "initial"]);

        // 1. Staged rename inside backend/
        run_test_git(
            &repo_root,
            &["mv", "backend/src/old_mod.py", "backend/src/new_mod.py"],
        );
        // 2. Untracked nested directory with spaces inside backend/
        fs::create_dir_all(backend.join("tests/new feature")).unwrap();
        fs::write(
            backend.join("tests/new feature/test_added.py"),
            "def test_ok(): pass\n",
        )
        .unwrap();
        // 3. Unrelated change outside backend/
        fs::write(repo_root.join("frontend/index.ts"), "export const v = 2;\n").unwrap();

        let changed = collect_git_changed_files(&backend, None, &[]).unwrap();
        assert_eq!(
            changed,
            BTreeSet::from([
                "src/new_mod.py".to_string(),
                "src/old_mod.py".to_string(),
                "tests/new feature/test_added.py".to_string(),
            ])
        );
    }

    #[test]
    fn validate_base_ref_should_accept_valid_revisions() {
        for rev in [
            "main",
            "origin/main",
            "HEAD~3",
            "abc1234",
            "v1.0.0",
            "main^1",
        ] {
            assert!(
                validate_base_ref(rev).is_ok(),
                "expected valid base ref '{rev}', got {:?}",
                validate_base_ref(rev)
            );
        }
    }

    #[test]
    fn validate_base_ref_should_reject_empty_value() {
        let err = validate_base_ref("   ").unwrap_err();
        assert!(err.contains("cannot be empty"), "unexpected error: {err}");
    }

    #[test]
    fn validate_base_ref_should_reject_leading_dash_values() {
        for bad in ["-p", "--output=/tmp/pwn", "--exec=id"] {
            let err = validate_base_ref(bad).unwrap_err();
            assert!(
                err.contains("must not start with '-'"),
                "unexpected error for '{bad}': {err}"
            );
        }
    }

    #[test]
    fn validate_base_ref_should_reject_control_characters() {
        for bad in ["main\0extra", "main\nHEAD", "main\r", "main\x1b[31m"] {
            let err = validate_base_ref(bad).unwrap_err();
            assert!(
                err.contains("control characters"),
                "unexpected error for '{bad:?}': {err}"
            );
        }
    }

    #[test]
    fn collect_git_changed_files_should_reject_leading_dash_base_ref_before_git() {
        let err = collect_git_changed_files(
            &std::env::temp_dir(),
            Some("--output=/tmp/should-not-run"),
            &[],
        )
        .unwrap_err();
        assert!(
            err.contains("must not start with '-'"),
            "expected validation error before git invocation, got: {err}"
        );
    }

    #[test]
    fn collect_git_changed_files_should_diff_against_valid_base_ref() {
        let _guard = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = _guard.path().to_path_buf();
        fs::create_dir_all(repo_root.join("src")).unwrap();

        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);
        run_test_git(&repo_root, &["config", "user.name", "Test"]);

        fs::write(repo_root.join("src/a.py"), "x = 1\n").unwrap();
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "base"]);
        run_test_git(&repo_root, &["tag", "base-tag"]);

        fs::write(repo_root.join("src/a.py"), "x = 2\n").unwrap();
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "head change"]);

        let changed = collect_git_changed_files(&repo_root, Some("base-tag"), &[]).unwrap();
        assert_eq!(changed, BTreeSet::from(["src/a.py".to_string()]));
    }

    #[test]
    fn changed_file_ignoring_should_skip_cache_and_graph_sidecar_paths() {
        let keys = vec![
            ".fast-pytest-cache.json".to_string(),
            ".fast-pytest-cache.json.changed-graph".to_string(),
        ];
        assert!(is_ignored_changed_file(".fast-pytest-cache.json", &keys));
        assert!(is_ignored_changed_file(
            ".fast-pytest-cache.json.changed-graph",
            &keys
        ));
        assert!(is_ignored_changed_file(
            "backend/.fast-pytest-cache.json",
            &keys
        ));
        assert!(!is_ignored_changed_file("src/module.py", &keys));
    }

    #[test]
    fn collect_git_changed_files_should_ignore_changed_graph_sidecar() {
        let repo = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = repo.path().to_path_buf();
        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.name", "Test User"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);
        fs::write(repo_root.join("a.py"), "x = 1\n").unwrap();
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "init"]);
        let ignored = vec![
            ".fast-pytest-cache.json".to_string(),
            ".fast-pytest-cache.json.changed-graph".to_string(),
        ];
        fs::write(
            repo_root.join(".fast-pytest-cache.json.changed-graph"),
            "{}",
        )
        .unwrap();
        fs::write(repo_root.join(".fast-pytest-cache.json"), "{}").unwrap();
        let changed = collect_git_changed_files(&repo_root, None, &ignored).unwrap();
        assert!(changed.is_empty(), "sidecar must be ignored: {changed:?}");
    }
}
