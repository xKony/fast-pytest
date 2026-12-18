//! OS process execution, signal cancellation, and RAII temporary directory helpers.

use std::fs;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static CANCELLED: AtomicBool = AtomicBool::new(false);

/// Returns true if an interrupt/termination signal (`SIGINT`/`SIGTERM`/`Ctrl+C`) has been received.
pub fn is_cancelled() -> bool {
    CANCELLED.load(Ordering::SeqCst)
}

/// Returns the process-global cancellation flag set by the installed signal handler.
pub fn cancel_flag() -> &'static AtomicBool {
    &CANCELLED
}

/// Install the process-wide interrupt/termination signal handler once.
pub fn install_signal_handler() {
    signal_handler::install();
}

#[cfg(windows)]
mod signal_handler {
    use std::sync::atomic::Ordering;
    use std::sync::Once;

    use super::CANCELLED;

    extern "system" {
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }

    unsafe extern "system" fn handler(_ctrl_type: u32) -> i32 {
        if CANCELLED.swap(true, Ordering::SeqCst) {
            // Second interrupt: fall through to the OS default handler for immediate exit.
            0
        } else {
            1
        }
    }

    pub fn install() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| unsafe {
            SetConsoleCtrlHandler(Some(handler), 1);
        });
    }
}

#[cfg(unix)]
mod signal_handler {
    use std::sync::atomic::Ordering;
    use std::sync::Once;

    use super::CANCELLED;

    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    const SIG_DFL: usize = 0;

    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn raise(sig: i32) -> i32;
    }

    extern "C" fn handler(sig: i32) {
        if CANCELLED.swap(true, Ordering::SeqCst) {
            // Second interrupt: restore default disposition and re-raise for immediate exit.
            unsafe {
                signal(sig, SIG_DFL);
                raise(sig);
            }
        }
    }

    pub fn install() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| unsafe {
            signal(SIGINT, handler as *const () as usize);
            signal(SIGTERM, handler as *const () as usize);
        });
    }
}

#[cfg(not(any(windows, unix)))]
mod signal_handler {
    pub fn install() {}
}

/// RAII temporary directory that cleans itself up on drop (including early error returns).
pub struct TempDir(PathBuf);

impl TempDir {
    /// Allocate a unique directory under `std::env::temp_dir()`.
    pub fn create() -> Result<Self, String> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir();
        let pid = std::process::id();

        for _ in 0..100 {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = base.join(format!("fast-pytest-{pid}-{nanos}-{seq}"));
            match create_private_dir(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(format!("failed to create temp dir {}: {e}", dir.display()));
                }
            }
        }

        Err("failed to allocate unique temp dir after 100 attempts".to_string())
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(unix)]
fn create_private_dir(dir: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::DirBuilderExt;

    // Restrict run artifacts (worker script, captured output, reports) to the owner on Unix.
    fs::DirBuilder::new().mode(0o700).create(dir)
}

#[cfg(not(unix))]
fn create_private_dir(dir: &Path) -> std::io::Result<()> {
    fs::create_dir(dir)
}

/// Captured exit status, stdout bytes, and stderr bytes from a child process.
pub type ChildOutput = (ExitStatus, Vec<u8>, Vec<u8>);

/// Terminate and reap a child process, ignoring errors if it has already exited.
pub fn kill_and_wait(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

/// Append a captured output chunk to `dest`, inserting a newline separator when needed.
pub fn append_output(dest: &mut String, chunk: &str) {
    if chunk.is_empty() {
        return;
    }
    if !dest.is_empty() && !dest.ends_with('\n') {
        dest.push('\n');
    }
    dest.push_str(chunk);
}

const INITIAL_WAIT_POLL: Duration = Duration::from_millis(1);
const MAX_WAIT_POLL: Duration = Duration::from_millis(25);

/// Double the child poll interval up to [`MAX_WAIT_POLL`] to keep completion jitter low
/// for short processes while keeping idle CPU usage negligible for long shards.
const fn next_wait_poll(current: Duration) -> Duration {
    let doubled = current.saturating_mul(2);
    if doubled.as_nanos() < MAX_WAIT_POLL.as_nanos() {
        doubled
    } else {
        MAX_WAIT_POLL
    }
}

/// Spawn `cmd` with piped stdout/stderr and poll until completion, cancellation, or abort.
///
/// Returns `Ok(None)` when `abort` is set (e.g. fail-fast), or `Err(...)` when `cancel` is set
/// or spawning/waiting fails.
pub fn run_child_cancellable(
    cmd: &mut Command,
    label: &str,
    program: &Path,
    cancel: &AtomicBool,
    abort: &AtomicBool,
) -> Result<Option<ChildOutput>, String> {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn `{}` for {label}: {e}", program.display()))?;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    // Use detached reader threads rather than `thread::scope` so cancellation returns
    // immediately even if a grandchild process inherited stdout/stderr pipe handles.
    let out_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut pipe) = stdout_pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });
    let err_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut pipe) = stderr_pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });

    let mut poll_interval = INITIAL_WAIT_POLL;
    let status = loop {
        if cancel.load(Ordering::SeqCst) {
            kill_and_wait(&mut child);
            return Err("interrupted by signal".to_string());
        }
        if abort.load(Ordering::SeqCst) {
            kill_and_wait(&mut child);
            return Ok(None);
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                thread::sleep(poll_interval);
                poll_interval = next_wait_poll(poll_interval);
            }
            Err(e) => {
                kill_and_wait(&mut child);
                return Err(format!("failed waiting on {label}: {e}"));
            }
        }
    };

    let stdout_bytes = out_handle.join().unwrap_or_default();
    let stderr_bytes = err_handle.join().unwrap_or_default();
    Ok(Some((status, stdout_bytes, stderr_bytes)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temp_dir_create_should_produce_unique_directories_and_clean_up() {
        let d1 = TempDir::create().expect("create temp dir 1");
        let d2 = TempDir::create().expect("create temp dir 2");
        assert_ne!(d1.path(), d2.path());
        assert!(d1.path().is_dir());
        assert!(d2.path().is_dir());
        let p1 = d1.path().to_path_buf();
        let p2 = d2.path().to_path_buf();
        drop(d1);
        drop(d2);
        assert!(!p1.exists());
        assert!(!p2.exists());
    }

    #[cfg(unix)]
    #[test]
    fn temp_dir_create_should_restrict_permissions_to_owner_only() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TempDir::create().expect("create temp dir");
        let mode = fs::metadata(dir.path())
            .expect("read temp dir metadata")
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o700);
    }

    #[test]
    fn append_output_should_insert_newline_between_non_terminated_chunks() {
        let mut buf = String::new();
        append_output(&mut buf, "first");
        append_output(&mut buf, "");
        append_output(&mut buf, "second\n");
        append_output(&mut buf, "third");
        assert_eq!(buf, "first\nsecond\nthird");
    }

    #[test]
    fn next_wait_poll_should_double_from_initial_and_cap_at_max() {
        let mut intervals = Vec::new();
        let mut current = INITIAL_WAIT_POLL;
        for _ in 0..7 {
            intervals.push(current);
            current = next_wait_poll(current);
        }
        assert_eq!(
            intervals,
            vec![
                Duration::from_millis(1),
                Duration::from_millis(2),
                Duration::from_millis(4),
                Duration::from_millis(8),
                Duration::from_millis(16),
                Duration::from_millis(25),
                Duration::from_millis(25),
            ]
        );
    }

    #[test]
    fn run_child_cancellable_should_capture_output_from_fast_child() {
        #[cfg(windows)]
        let (program, args) = ("cmd", ["/C", "echo ok"].as_slice());
        #[cfg(not(windows))]
        let (program, args) = ("sh", ["-c", "echo ok"].as_slice());

        let mut cmd = Command::new(program);
        cmd.args(args);
        let cancel = AtomicBool::new(false);
        let abort = AtomicBool::new(false);

        let result = run_child_cancellable(&mut cmd, "test", Path::new(program), &cancel, &abort)
            .expect("child should succeed")
            .expect("child should not abort");
        assert!(result.0.success());
        assert_eq!(String::from_utf8_lossy(&result.1).trim(), "ok");
    }
}
