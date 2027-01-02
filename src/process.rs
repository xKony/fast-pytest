//! OS process execution, signal cancellation, and RAII temporary directory helpers.

use std::fs;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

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

/// Child process wrapped with an OS process-tree guard so cancelling or aborting
/// terminates spawned grandchildren (e.g. HTTP servers, browsers, worker pools).
pub struct ManagedChild {
    child: Child,
    tree: process_tree::Guard,
    reaped: bool,
}

impl ManagedChild {
    /// Spawn `cmd` inside its own process group (Unix) or Job Object (Windows).
    ///
    /// On Windows the child starts suspended so it can be assigned to the job object before
    /// any code (and thus any descendant) can run; a failed job setup is reported as an error
    /// instead of silently degrading to direct-child-only termination.
    pub fn spawn(cmd: &mut Command, label: &str, program: &Path) -> Result<Self, String> {
        Self::spawn_inner(cmd, label, program, false)
    }

    /// Like [`Self::spawn`], but also hides any console window for background children on Windows.
    pub fn spawn_hidden(cmd: &mut Command, label: &str, program: &Path) -> Result<Self, String> {
        Self::spawn_inner(cmd, label, program, true)
    }

    fn spawn_inner(
        cmd: &mut Command,
        label: &str,
        program: &Path,
        hidden: bool,
    ) -> Result<Self, String> {
        process_tree::prepare_command(cmd, hidden);
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn `{}` for {label}: {e}", program.display()))?;
        let tree = match process_tree::Guard::attach(&child) {
            Ok(tree) => tree,
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "failed to attach process tree guard for `{}` ({label}): {err}",
                    program.display()
                ));
            }
        };
        Ok(Self {
            child,
            tree,
            reaped: false,
        })
    }

    pub fn take_stdin(&mut self) -> Option<ChildStdin> {
        self.child.stdin.take()
    }

    pub fn take_stdout(&mut self) -> Option<ChildStdout> {
        self.child.stdout.take()
    }

    pub fn take_stderr(&mut self) -> Option<ChildStderr> {
        self.child.stderr.take()
    }

    pub fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
        let res = self.child.try_wait();
        if matches!(res, Ok(Some(_))) {
            self.reaped = true;
        }
        res
    }

    pub fn wait(&mut self) -> std::io::Result<ExitStatus> {
        let res = self.child.wait();
        if res.is_ok() {
            self.reaped = true;
        }
        res
    }

    /// Terminate the child and any surviving descendants, then reap the direct child.
    pub fn kill_and_wait(&mut self) {
        if self.reaped {
            return;
        }
        if !self.tree.terminate(&self.child) {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
        self.reaped = true;
    }
}

#[cfg(windows)]
mod process_tree {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::os::windows::io::AsRawHandle;
    use std::os::windows::process::CommandExt;
    use std::process::{Child, Command};
    use std::ptr;

    type Handle = *mut c_void;

    const CREATE_SUSPENDED: u32 = 0x0000_0004;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: i32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "ntdll")]
    extern "system" {
        fn NtResumeProcess(process_handle: Handle) -> i32;
    }

    extern "system" {
        fn CreateJobObjectW(security_attributes: *mut c_void, name: *const u16) -> Handle;
        fn SetInformationJobObject(
            job: Handle,
            info_class: i32,
            info: *const c_void,
            info_len: u32,
        ) -> i32;
        fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
        fn TerminateJobObject(job: Handle, exit_code: u32) -> i32;
        fn CloseHandle(handle: Handle) -> i32;
    }

    pub fn prepare_command(cmd: &mut Command, hidden: bool) {
        // Keep the process suspended until `Guard::attach` has assigned it to the job
        // object, eliminating the window where a child could spawn descendants outside
        // the job or exit before being assigned. OR in CREATE_NO_WINDOW here because
        // `Command::creation_flags` replaces any previously set flags.
        let mut flags = CREATE_SUSPENDED;
        if hidden {
            flags |= CREATE_NO_WINDOW;
        }
        cmd.creation_flags(flags);
    }

    pub struct Guard {
        job: Option<Handle>,
    }

    // SAFETY: A Windows Job Object HANDLE is an opaque kernel handle valid across threads
    // in the owning process and is exclusively owned by `Guard` (consumed on terminate/drop).
    unsafe impl Send for Guard {}

    impl Guard {
        /// Assign the suspended child process to a new kill-on-close job object and resume it.
        pub fn attach(child: &Child) -> Result<Self, String> {
            let process = child.as_raw_handle().cast::<c_void>();
            unsafe {
                let job = CreateJobObjectW(ptr::null_mut(), ptr::null());
                if job.is_null() {
                    return Err(format!(
                        "CreateJobObjectW failed: {}",
                        std::io::Error::last_os_error()
                    ));
                }

                let mut info = JobObjectExtendedLimitInformation::default();
                info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let configured = SetInformationJobObject(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    ptr::from_ref(&info).cast::<c_void>(),
                    size_of::<JobObjectExtendedLimitInformation>() as u32,
                );
                if configured == 0 {
                    let err = std::io::Error::last_os_error();
                    CloseHandle(job);
                    return Err(format!("SetInformationJobObject failed: {err}"));
                }

                if AssignProcessToJobObject(job, process) == 0 {
                    let err = std::io::Error::last_os_error();
                    CloseHandle(job);
                    return Err(format!("AssignProcessToJobObject failed: {err}"));
                }

                let status = NtResumeProcess(process);
                if status < 0 {
                    TerminateJobObject(job, 1);
                    CloseHandle(job);
                    return Err(format!("NtResumeProcess failed: 0x{:08X}", status as u32));
                }

                Ok(Self { job: Some(job) })
            }
        }

        pub fn terminate(&mut self, _child: &Child) -> bool {
            let Some(job) = self.job.take() else {
                return false;
            };
            unsafe {
                let ok = TerminateJobObject(job, 1) != 0;
                CloseHandle(job);
                ok
            }
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            if let Some(job) = self.job.take() {
                unsafe {
                    CloseHandle(job);
                }
            }
        }
    }
}

#[cfg(unix)]
mod process_tree {
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command};

    const SIGKILL: i32 = 9;

    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }

    pub fn prepare_command(cmd: &mut Command, _hidden: bool) {
        // Put the child in its own process group (pgid == child pid) so kill(-pgid)
        // terminates spawned descendants without affecting fast-pytest itself.
        cmd.process_group(0);
    }

    pub struct Guard;

    impl Guard {
        pub fn attach(_child: &Child) -> Result<Self, String> {
            Ok(Self)
        }

        pub fn terminate(&mut self, child: &Child) -> bool {
            let Ok(pid) = i32::try_from(child.id()) else {
                return false;
            };
            if pid <= 0 {
                return false;
            }
            unsafe { kill(-pid, SIGKILL) == 0 }
        }
    }
}

#[cfg(not(any(windows, unix)))]
mod process_tree {
    use std::process::{Child, Command};

    pub fn prepare_command(_cmd: &mut Command, _hidden: bool) {}

    pub struct Guard;

    impl Guard {
        pub fn attach(_child: &Child) -> Result<Self, String> {
            Ok(Self)
        }

        pub fn terminate(&mut self, _child: &Child) -> bool {
            false
        }
    }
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
    run_child_cancellable_with_stdin(cmd, label, program, None, cancel, abort)
}

/// Spawn `cmd` with piped stdout/stderr (and optional stdin payload) and poll until completion,
/// cancellation, or abort, terminating the full process tree if cancelled or aborted.
///
/// Returns `Ok(None)` when `abort` is set, or `Err(...)` when `cancel` is set or spawning/waiting
/// fails.
pub fn run_child_cancellable_with_stdin(
    cmd: &mut Command,
    label: &str,
    program: &Path,
    stdin_payload: Option<&[u8]>,
    cancel: &AtomicBool,
    abort: &AtomicBool,
) -> Result<Option<ChildOutput>, String> {
    if stdin_payload.is_some() {
        cmd.stdin(Stdio::piped());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = ManagedChild::spawn(cmd, label, program)?;

    let writer_handle = stdin_payload.map(|payload| {
        let mut stdin_pipe = child.take_stdin();
        let data = payload.to_vec();
        thread::spawn(move || {
            use std::io::Write as _;
            if let Some(ref mut pipe) = stdin_pipe {
                let _ = pipe.write_all(&data);
            }
        })
    });

    let stdout_pipe = child.take_stdout();
    let stderr_pipe = child.take_stderr();

    // Reader threads append into shared buffers and signal EOF. After the direct child
    // exits we wait only a bounded grace period for pipe EOF: a leaked descendant that
    // inherited stdout/stderr can keep the write end open indefinitely, in which case we
    // return the bytes read so far and detach the reader instead of hanging forever.
    let out_reader = OutputReader::spawn(stdout_pipe);
    let err_reader = OutputReader::spawn(stderr_pipe);

    let mut poll_interval = INITIAL_WAIT_POLL;
    let status = loop {
        if cancel.load(Ordering::SeqCst) {
            child.kill_and_wait();
            return Err("interrupted by signal".to_string());
        }
        if abort.load(Ordering::SeqCst) {
            child.kill_and_wait();
            return Ok(None);
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                thread::sleep(poll_interval);
                poll_interval = next_wait_poll(poll_interval);
            }
            Err(e) => {
                child.kill_and_wait();
                return Err(format!("failed waiting on {label}: {e}"));
            }
        }
    };

    if let Some(handle) = writer_handle {
        let _ = handle.join();
    }
    let drain_deadline = Instant::now() + OUTPUT_DRAIN_TIMEOUT;
    let stdout_bytes = out_reader.finish(drain_deadline);
    let stderr_bytes = err_reader.finish(drain_deadline);
    Ok(Some((status, stdout_bytes, stderr_bytes)))
}

/// How long to wait for stdout/stderr pipes to reach EOF after the direct child exits.
/// Normal pipes close immediately; the bound prevents a leaked descendant holding an
/// inherited pipe handle from hanging completion indefinitely.
const OUTPUT_DRAIN_TIMEOUT: Duration = Duration::from_millis(500);

/// Shared buffer + EOF signal for a child stdout/stderr reader thread.
struct OutputReader {
    buf: Arc<Mutex<Vec<u8>>>,
    done: mpsc::Receiver<()>,
    handle: Option<thread::JoinHandle<()>>,
}

impl OutputReader {
    fn spawn<R: Read + Send + 'static>(pipe: Option<R>) -> Self {
        let buf = Arc::new(Mutex::new(Vec::new()));
        let buf_writer = Arc::clone(&buf);
        let (tx, done) = mpsc::channel();
        let handle = thread::spawn(move || {
            let mut chunk = [0u8; 8192];
            if let Some(mut pipe) = pipe {
                loop {
                    match pipe.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            if let Ok(mut out) = buf_writer.lock() {
                                out.extend_from_slice(&chunk[..n]);
                            }
                        }
                    }
                }
            }
            let _ = tx.send(());
        });
        Self {
            buf,
            done,
            handle: Some(handle),
        }
    }

    /// Wait until `deadline` for EOF, then return captured bytes. If EOF does not arrive
    /// before the deadline, the reader thread is detached and the bytes read so far are
    /// returned so the direct child's output is preserved.
    fn finish(mut self, deadline: Instant) -> Vec<u8> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if self.done.recv_timeout(remaining).is_ok() {
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
        self.buf
            .lock()
            .map(|mut buf| std::mem::take(&mut *buf))
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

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

    #[test]
    fn run_child_cancellable_should_not_wait_for_leaked_grandchild_pipe_holder() {
        let dir = TempDir::create().expect("create temp dir");
        let marker = dir.path().join("grandchild-ready.txt");
        let script = if cfg!(windows) {
            // Windows terminates the grandchild on job close when ManagedChild drops, so a
            // longer sleep keeps the pipe-wait regression clearly separated from CI jitter
            // without extending test runtime.
            format!(
                "$p = Start-Process -FilePath powershell.exe -ArgumentList '-NoProfile','-Command','Start-Sleep -Seconds 20' -NoNewWindow -PassThru; Set-Content -Path '{}' -Value 'ready'; Write-Output 'direct-done'",
                marker.display().to_string().replace('\'', "''")
            )
        } else {
            format!(
                "sleep 10 & echo ready > '{}'; echo direct-done",
                marker.display().to_string().replace('\'', "'\\''")
            )
        };
        let (program, args): (&str, Vec<&str>) = if cfg!(windows) {
            ("powershell.exe", vec!["-NoProfile", "-Command", &script])
        } else {
            ("sh", vec!["-c", &script])
        };

        let mut cmd = Command::new(program);
        cmd.args(args);
        let cancel = AtomicBool::new(false);
        let abort = AtomicBool::new(false);
        let started = Instant::now();
        let result =
            run_child_cancellable(&mut cmd, "bg-test", Path::new(program), &cancel, &abort)
                .expect("child should succeed")
                .expect("child should not abort");
        let finished = SystemTime::now();
        let total_elapsed = started.elapsed();

        // Measure time from when the child finished spawning the grandchild and wrote the
        // marker so PowerShell cold-start overhead on loaded Windows CI runners cannot cause
        // false failures.
        let marker_mtime = fs::metadata(&marker)
            .expect("grandchild ready marker should exist")
            .modified()
            .expect("grandchild ready marker mtime");
        let post_ready_elapsed = finished
            .duration_since(marker_mtime)
            .unwrap_or(Duration::ZERO);

        assert!(
            post_ready_elapsed < Duration::from_secs(6),
            "completion waited for leaked grandchild ({post_ready_elapsed:?} after ready marker; total {total_elapsed:?})"
        );
        let stdout = String::from_utf8_lossy(&result.1);
        assert!(
            stdout.contains("direct-done"),
            "lost direct child output: {stdout:?}"
        );
    }

    #[cfg(windows)]
    #[test]
    fn run_child_cancellable_should_terminate_grandchild_in_job_object_on_abort() {
        use std::time::Instant;

        const PID_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

        let dir = TempDir::create().expect("create temp dir");
        let pid_file = dir.path().join("grandchild.pid");
        let script = format!(
            "$p = Start-Process -FilePath powershell.exe -ArgumentList '-NoProfile','-Command','Start-Sleep -Seconds 60' -NoNewWindow -PassThru; Set-Content -Path '{}' -Value $p.Id; Start-Sleep -Seconds 60",
            pid_file.display().to_string().replace('\'', "''")
        );

        let mut cmd = Command::new("powershell.exe");
        cmd.args(["-NoProfile", "-Command", &script]);
        let cancel = AtomicBool::new(false);
        let abort = Arc::new(AtomicBool::new(false));
        let abort_trigger = Arc::clone(&abort);
        let stop_watch = Arc::new(AtomicBool::new(false));
        let stop_watch_flag = Arc::clone(&stop_watch);

        let pid_wait = pid_file.clone();
        let watcher = thread::spawn(move || -> Option<u32> {
            let deadline = Instant::now() + PID_WAIT_TIMEOUT;
            while Instant::now() < deadline && !stop_watch_flag.load(Ordering::SeqCst) {
                if let Ok(content) = fs::read_to_string(&pid_wait) {
                    if let Ok(pid) = content.trim().parse::<u32>() {
                        abort_trigger.store(true, Ordering::SeqCst);
                        return Some(pid);
                    }
                }
                thread::sleep(Duration::from_millis(25));
            }
            abort_trigger.store(true, Ordering::SeqCst);
            None
        });

        let result = run_child_cancellable(
            &mut cmd,
            "tree-test",
            Path::new("powershell.exe"),
            &cancel,
            &abort,
        )
        .expect("spawn should succeed");
        stop_watch.store(true, Ordering::SeqCst);
        let observed_pid = watcher.join().expect("watcher join");
        let grandchild_pid = observed_pid.unwrap_or_else(|| {
            panic!(
                "timed out after {PID_WAIT_TIMEOUT:?} waiting for grandchild pid file at {}",
                pid_file.display()
            )
        });
        assert!(result.is_none(), "expected abort to stop child");

        assert!(
            !windows_process_is_alive(grandchild_pid),
            "grandchild process {grandchild_pid} should be terminated with its parent"
        );
    }

    #[cfg(windows)]
    fn windows_process_is_alive(pid: u32) -> bool {
        use std::ffi::c_void;

        const SYNCHRONIZE: u32 = 0x0010_0000;
        const WAIT_TIMEOUT: u32 = 0x0000_0102;

        extern "system" {
            fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
            fn WaitForSingleObject(handle: *mut c_void, millis: u32) -> u32;
            fn CloseHandle(handle: *mut c_void) -> i32;
        }

        // Give the kernel a brief moment to finish tearing down the job object processes.
        unsafe {
            let handle = OpenProcess(SYNCHRONIZE, 0, pid);
            if handle.is_null() {
                return false;
            }
            let wait_res = WaitForSingleObject(handle, 2_000);
            CloseHandle(handle);
            wait_res == WAIT_TIMEOUT
        }
    }

    #[cfg(unix)]
    #[test]
    fn run_child_cancellable_should_terminate_grandchild_process_group_on_abort() {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }

        let dir = TempDir::create().expect("create temp dir");
        let pid_file = dir.path().join("grandchild.pid");
        let mut cmd = Command::new("sh");
        cmd.args([
            "-c",
            "sleep 30 & echo $! > \"$1\"; wait",
            "sh",
            &pid_file.to_string_lossy(),
        ]);
        let cancel = AtomicBool::new(false);
        let abort = Arc::new(AtomicBool::new(false));
        let abort_trigger = Arc::clone(&abort);

        let pid_wait = pid_file.clone();
        let watcher = thread::spawn(move || {
            for _ in 0..200 {
                if let Ok(content) = fs::read_to_string(&pid_wait) {
                    if content.trim().parse::<i32>().is_ok() {
                        abort_trigger.store(true, Ordering::SeqCst);
                        return;
                    }
                }
                thread::sleep(Duration::from_millis(25));
            }
            abort_trigger.store(true, Ordering::SeqCst);
        });

        let result = run_child_cancellable(&mut cmd, "tree-test", Path::new("sh"), &cancel, &abort)
            .expect("spawn should succeed");
        watcher.join().expect("watcher join");
        assert!(result.is_none(), "expected abort to stop child");

        let grandchild_pid: i32 = fs::read_to_string(&pid_file)
            .expect("grandchild pid file should exist")
            .trim()
            .parse()
            .expect("valid grandchild pid");
        let mut alive = true;
        for _ in 0..80 {
            if unsafe { kill(grandchild_pid, 0) } != 0 {
                alive = false;
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        assert!(
            !alive,
            "grandchild process {grandchild_pid} should be terminated with its parent"
        );
    }
}
