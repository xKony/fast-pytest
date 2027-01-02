//! Opt-in clean pre-warmed Python standby pool (`--pool` / `--pool-stop`).
//!
//! Keeps `N` pristine Python worker processes parked right after `import pytest`
//! (before importing any user code or entering `pytest.main()`). Each CLI invocation
//! borrows fresh standby workers over authenticated loopback TCP, executes tests once,
//! and lets those workers exit so zero stale state can ever leak across runs while
//! the daemon quietly replenishes fresh replacements in the background.

use std::collections::VecDeque;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::process::{ManagedChild, TempDir};
use crate::worker::{write_worker_script, PythonWorkerCmd, WorkerScript};

/// Idle duration after which the standby pool shuts itself down automatically.
const IDLE_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum time to wait for active borrowed workers to finish after `STOP`.
const STOP_DRAIN_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum time to wait for a newly spawned standby worker to emit `READY`.
const STANDBY_READY_TIMEOUT: Duration = Duration::from_secs(15);

/// Maximum bytes accepted for a single protocol handshake line (`AUTH`, `ACQUIRE`, `STOP`, `HIT`).
const MAX_HANDSHAKE_LINE_BYTES: usize = 512;

/// Maximum bytes accepted for a single proxied JSON command line sent to a worker.
const MAX_PROXY_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum time allowed for a client to complete the entire `AUTH` + command handshake.
const HANDSHAKE_DEADLINE: Duration = Duration::from_secs(2);

/// Maximum concurrent unauthenticated/pending handshake connections allowed at once.
const MAX_PENDING_HANDSHAKES: usize = 16;

/// Internal CLI flag used when re-executing `fast-pytest` as a background pool daemon.
pub const INTERNAL_POOL_FLAG: &str = "--internal-pool-serve";

#[cfg(unix)]
fn current_uid() -> u32 {
    extern "C" {
        fn geteuid() -> u32;
    }
    unsafe { geteuid() }
}

#[cfg(unix)]
fn ensure_private_pool_dir(dir: &Path, uid: u32) -> Result<(), String> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt};

    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if !meta.file_type().is_dir() {
                return Err(format!(
                    "pool state dir {} is not a directory",
                    dir.display()
                ));
            }
            if meta.uid() != uid {
                return Err(format!(
                    "pool state dir {} is not owned by current user",
                    dir.display()
                ));
            }
            if (meta.mode() & 0o077) != 0 {
                return Err(format!(
                    "pool state dir {} has overly permissive mode {:o}",
                    dir.display(),
                    meta.mode() & 0o777
                ));
            }
            Ok(())
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {
            match fs::DirBuilder::new().mode(0o700).create(dir) {
                Ok(()) => {}
                Err(ce) if ce.kind() == ErrorKind::AlreadyExists => {}
                Err(ce) => {
                    return Err(format!(
                        "failed to create pool state dir {}: {ce}",
                        dir.display()
                    ));
                }
            }
            let meta = fs::symlink_metadata(dir)
                .map_err(|me| format!("failed to stat pool state dir {}: {me}", dir.display()))?;
            if !meta.file_type().is_dir() || meta.uid() != uid || (meta.mode() & 0o077) != 0 {
                return Err(format!(
                    "pool state dir {} failed ownership/permission verification",
                    dir.display()
                ));
            }
            Ok(())
        }
        Err(e) => Err(format!(
            "failed to inspect pool state dir {}: {e}",
            dir.display()
        )),
    }
}

#[cfg(unix)]
fn resolve_pool_state_dir(ensure_exists: bool) -> Result<PathBuf, String> {
    use std::os::unix::fs::MetadataExt;

    let uid = current_uid();
    if let Some(xdg) = env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        let xdg_path = PathBuf::from(xdg);
        if let Ok(meta) = fs::symlink_metadata(&xdg_path) {
            if meta.file_type().is_dir() && meta.uid() == uid && (meta.mode() & 0o077) == 0 {
                let dir = xdg_path.join("fast-pytest-pool");
                if !ensure_exists || ensure_private_pool_dir(&dir, uid).is_ok() {
                    return Ok(dir);
                }
            }
        }
    }
    let dir = env::temp_dir().join(format!("fast-pytest-pool-{uid}"));
    if ensure_exists {
        ensure_private_pool_dir(&dir, uid)?;
    }
    Ok(dir)
}

#[cfg(not(unix))]
fn resolve_pool_state_dir(_ensure_exists: bool) -> Result<PathBuf, String> {
    Ok(env::temp_dir())
}

/// Compute a stable deterministic key for a repo's clean Python interpreter environment.
pub fn pool_state_path(root: &Path, python_cmd: &PythonWorkerCmd) -> PathBuf {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |s: &str| {
        for &b in s.as_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    };
    #[cfg(unix)]
    {
        feed("uid");
        feed(&current_uid().to_string());
    }
    #[cfg(windows)]
    {
        feed("user");
        if let Ok(domain) = env::var("USERDOMAIN") {
            feed(&domain);
        }
        if let Ok(user) = env::var("USERNAME") {
            feed(&user);
        }
    }
    feed(&root.to_string_lossy());
    feed(&python_cmd.program.to_string_lossy());
    for arg in &python_cmd.prefix_args {
        feed(arg);
    }
    for var in [
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "PYTHONHASHSEED",
        "PYTHONOPTIMIZE",
        "PYTHONNOUSERSITE",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
    ] {
        feed(var);
        if let Ok(val) = env::var(var) {
            feed("1");
            feed(&val);
        } else {
            feed("0");
        }
    }
    let dir = resolve_pool_state_dir(false).unwrap_or_else(|_| env::temp_dir());
    dir.join(format!("fast-pytest-pool-{hash:016x}.state"))
}

struct PoolEndpoint {
    port: u16,
    token: String,
    pid: Option<u32>,
}

fn read_endpoint(state_path: &Path) -> Option<PoolEndpoint> {
    let raw = fs::read_to_string(state_path).ok()?;
    let mut parts = raw.split_whitespace();
    let port = parts.next()?.parse::<u16>().ok()?;
    let token = parts.next()?.to_string();
    let pid = parts.next().and_then(|s| s.parse::<u32>().ok());
    (!token.is_empty()).then_some(PoolEndpoint { port, token, pid })
}

#[cfg(windows)]
fn fill_os_random(buf: &mut [u8]) -> Result<(), String> {
    use std::ffi::c_void;
    use std::ptr;

    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;

    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }

    let len = u32::try_from(buf.len()).map_err(|_| "random buffer too large".to_string())?;
    let status = unsafe {
        BCryptGenRandom(
            ptr::null_mut(),
            buf.as_mut_ptr(),
            len,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    if status < 0 {
        return Err(format!("BCryptGenRandom failed: 0x{:08x}", status as u32));
    }
    Ok(())
}

#[cfg(unix)]
fn fill_os_random(buf: &mut [u8]) -> Result<(), String> {
    let mut fh =
        fs::File::open("/dev/urandom").map_err(|e| format!("failed to open /dev/urandom: {e}"))?;
    fh.read_exact(buf)
        .map_err(|e| format!("failed to read from /dev/urandom: {e}"))
}

#[cfg(not(any(windows, unix)))]
fn fill_os_random(_buf: &mut [u8]) -> Result<(), String> {
    Err("OS CSPRNG unavailable on this platform".to_string())
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn generate_auth_token() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    fill_os_random(&mut bytes)?;
    Ok(encode_hex(&bytes))
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let ab = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(ab ^ bb);
    }
    diff == 0
}

fn write_state_file(path: &Path, port: u16, token: &str) -> Result<(), String> {
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        ensure_private_pool_dir(parent, current_uid())?;
    }

    let content = format!("{port} {token} {}\n", std::process::id());
    let pid = std::process::id();
    let mut last_err = None;
    for _ in 0..16 {
        let mut suffix_bytes = [0u8; 8];
        fill_os_random(&mut suffix_bytes)?;
        let suffix = encode_hex(&suffix_bytes);
        let tmp = path.with_extension(format!("tmp-{pid}-{suffix}"));
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&tmp) {
            Ok(mut fh) => {
                if let Err(e) = fh.write_all(content.as_bytes()).and_then(|()| fh.flush()) {
                    drop(fh);
                    let _ = fs::remove_file(&tmp);
                    return Err(format!("failed to write pool state: {e}"));
                }
                drop(fh);
                return fs::rename(&tmp, path).map_err(|e| {
                    let _ = fs::remove_file(&tmp);
                    format!("failed to publish pool state {}: {e}", path.display())
                });
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                last_err = Some(e);
                continue;
            }
            Err(e) => {
                return Err(format!(
                    "failed to write pool state file {}: {e}",
                    tmp.display()
                ));
            }
        }
    }
    Err(format!(
        "failed to create unique temp pool state file for {}: {}",
        path.display(),
        last_err
            .map(|e| e.to_string())
            .unwrap_or_else(|| "exhausted attempts".to_string())
    ))
}

fn remove_state_file_if_matches(path: &Path, expected_pid: Option<u32>, expected_token: &str) {
    let Some(current) = read_endpoint(path) else {
        return;
    };
    if !constant_time_eq(current.token.as_bytes(), expected_token.as_bytes()) {
        return;
    }
    if let Some(pid) = expected_pid {
        if current.pid != Some(pid) {
            return;
        }
    }
    let _ = fs::remove_file(path);
}

/// Read a single `\n`-terminated UTF-8 line from a TCP `BufReader` with a strict byte cap
/// and optional overall deadline (preventing slowloris and unbounded memory growth).
fn read_bounded_tcp_line(
    reader: &mut BufReader<TcpStream>,
    max_bytes: usize,
    deadline: Option<Instant>,
) -> std::io::Result<Option<String>> {
    let mut buf = Vec::new();
    loop {
        if let Some(dl) = deadline {
            let remaining = dl.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(std::io::Error::new(
                    ErrorKind::TimedOut,
                    "pool handshake deadline exceeded",
                ));
            }
            let _ = reader.get_ref().set_read_timeout(Some(remaining));
        }

        let avail = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if avail.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(nl_pos) = avail.iter().position(|&b| b == b'\n') {
            let take = nl_pos + 1;
            if buf.len().saturating_add(take) > max_bytes {
                return Err(std::io::Error::new(
                    ErrorKind::InvalidData,
                    "pool protocol line exceeded size limit",
                ));
            }
            buf.extend_from_slice(&avail[..take]);
            reader.consume(take);
            break;
        }
        let avail_len = avail.len();
        if buf.len().saturating_add(avail_len) > max_bytes {
            return Err(std::io::Error::new(
                ErrorKind::InvalidData,
                "pool protocol line exceeded size limit",
            ));
        }
        buf.extend_from_slice(avail);
        reader.consume(avail_len);
    }

    String::from_utf8(buf)
        .map(Some)
        .map_err(|_| std::io::Error::new(ErrorKind::InvalidData, "invalid UTF-8 in pool line"))
}

fn read_bounded_pipe_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> std::io::Result<Option<String>> {
    let mut buf = Vec::new();
    loop {
        let avail = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if avail.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(nl_pos) = avail.iter().position(|&b| b == b'\n') {
            let take = nl_pos + 1;
            if buf.len().saturating_add(take) > max_bytes {
                return Err(std::io::Error::new(
                    ErrorKind::InvalidData,
                    "standby worker line exceeded size limit",
                ));
            }
            buf.extend_from_slice(&avail[..take]);
            reader.consume(take);
            break;
        }
        let avail_len = avail.len();
        if buf.len().saturating_add(avail_len) > max_bytes {
            return Err(std::io::Error::new(
                ErrorKind::InvalidData,
                "standby worker line exceeded size limit",
            ));
        }
        buf.extend_from_slice(avail);
        reader.consume(avail_len);
    }

    String::from_utf8(buf)
        .map(Some)
        .map_err(|_| std::io::Error::new(ErrorKind::InvalidData, "invalid UTF-8 from standby"))
}

/// Try acquiring a pristine standby worker from the running pool for `(root, python_cmd)`.
///
/// If no pool is running yet, spawns one detached in the background (so subsequent runs
/// hit warm workers) and returns `None` so the caller falls back to direct spawning.
pub fn acquire_standby_worker(
    root: &Path,
    python_cmd: &PythonWorkerCmd,
    target_workers: usize,
) -> Option<TcpStream> {
    let state_path = pool_state_path(root, python_cmd);
    let Some(endpoint) = read_endpoint(&state_path) else {
        spawn_daemon_background(&state_path, target_workers, root, python_cmd);
        return None;
    };

    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], endpoint.port));
    let mut stream = match TcpStream::connect_timeout(&addr, Duration::from_millis(50)) {
        Ok(s) => s,
        Err(err) => {
            // Only replace the daemon when the endpoint is definitively dead
            // (`ConnectionRefused`); a transient 50ms timeout on a busy daemon must not
            // delete its state file or spawn a duplicate orphan daemon (#204).
            if err.kind() == ErrorKind::ConnectionRefused {
                remove_state_file_if_matches(&state_path, endpoint.pid, &endpoint.token);
                spawn_daemon_background(&state_path, target_workers, root, python_cmd);
            }
            return None;
        }
    };
    let _ = stream.set_nodelay(true);

    if writeln!(stream, "AUTH {}\nACQUIRE", endpoint.token)
        .and_then(|()| stream.flush())
        .is_err()
    {
        return None;
    }

    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let reply = read_bounded_tcp_line(
        &mut reader,
        MAX_HANDSHAKE_LINE_BYTES,
        Some(Instant::now() + Duration::from_millis(250)),
    )
    .ok()??;
    if reply.trim() != "HIT" {
        return None;
    }
    let _ = stream.set_read_timeout(None);
    Some(stream)
}

/// Stop the running standby pool for `(root, python_cmd)`, if any.
pub fn stop_pool(root: &Path, python_cmd: &PythonWorkerCmd) -> bool {
    let state_path = pool_state_path(root, python_cmd);
    let Some(endpoint) = read_endpoint(&state_path) else {
        return false;
    };
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], endpoint.port));
    match TcpStream::connect_timeout(&addr, Duration::from_millis(200)) {
        Ok(mut stream) => {
            let _ = writeln!(stream, "AUTH {}\nSTOP", endpoint.token);
            let _ = stream.flush();
            let mut reader = BufReader::new(stream);
            let _ = read_bounded_tcp_line(
                &mut reader,
                MAX_HANDSHAKE_LINE_BYTES,
                Some(Instant::now() + Duration::from_millis(500)),
            );
            remove_state_file_if_matches(&state_path, endpoint.pid, &endpoint.token);
            true
        }
        Err(err) => {
            if err.kind() == ErrorKind::ConnectionRefused {
                remove_state_file_if_matches(&state_path, endpoint.pid, &endpoint.token);
            }
            false
        }
    }
}

fn spawn_daemon_background(
    state_path: &Path,
    workers: usize,
    root: &Path,
    python_cmd: &PythonWorkerCmd,
) {
    #[cfg(unix)]
    if let Some(parent) = state_path.parent() {
        if ensure_private_pool_dir(parent, current_uid()).is_err() {
            return;
        }
    }

    // Guard against parallel worker threads spawning duplicate daemons simultaneously.
    let lock_path = state_path.with_extension("starting");
    if let Ok(meta) = fs::metadata(&lock_path) {
        if meta
            .modified()
            .ok()
            .and_then(|m| m.elapsed().ok())
            .is_some_and(|age| age < Duration::from_secs(10))
        {
            return;
        }
        let _ = fs::remove_file(&lock_path);
    }
    let mut lock_opts = fs::OpenOptions::new();
    lock_opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        lock_opts.mode(0o600);
    }
    if lock_opts.open(&lock_path).is_err() {
        return;
    }

    let Ok(exe) = env::current_exe() else {
        let _ = fs::remove_file(&lock_path);
        return;
    };
    let workers_str = workers.clamp(1, 16).to_string();
    #[cfg(windows)]
    let spawned_ok =
        windows_spawn_detached_no_inherit(&exe, state_path, &workers_str, root, python_cmd);
    #[cfg(not(windows))]
    let spawned_ok = Command::new(exe)
        .arg(INTERNAL_POOL_FLAG)
        .arg(state_path)
        .arg(&workers_str)
        .arg(root)
        .arg(&python_cmd.program)
        .args(&python_cmd.prefix_args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .is_ok();
    if !spawned_ok {
        let _ = fs::remove_file(&lock_path);
    }
}

#[cfg(windows)]
fn quote_windows_arg(arg: &str) -> String {
    if !arg.is_empty() && !arg.chars().any(|c| matches!(c, ' ' | '\t' | '"')) {
        return arg.to_string();
    }
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    let mut backslashes = 0usize;
    for ch in arg.chars() {
        match ch {
            '\\' => {
                backslashes += 1;
                out.push('\\');
            }
            '"' => {
                for _ in 0..backslashes {
                    out.push('\\');
                }
                backslashes = 0;
                out.push('\\');
                out.push('"');
            }
            _ => {
                backslashes = 0;
                out.push(ch);
            }
        }
    }
    for _ in 0..backslashes {
        out.push('\\');
    }
    out.push('"');
    out
}

#[cfg(windows)]
fn windows_spawn_detached_no_inherit(
    exe: &Path,
    state_path: &Path,
    workers_str: &str,
    root: &Path,
    python_cmd: &PythonWorkerCmd,
) -> bool {
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;

    type Handle = *mut c_void;

    #[repr(C)]
    struct StartupInfoW {
        cb: u32,
        lp_reserved: *mut u16,
        lp_desktop: *mut u16,
        lp_title: *mut u16,
        dw_x: u32,
        dw_y: u32,
        dw_x_size: u32,
        dw_y_size: u32,
        dw_x_count_chars: u32,
        dw_y_count_chars: u32,
        dw_fill_attribute: u32,
        dw_flags: u32,
        w_show_window: u16,
        cb_reserved2: u16,
        lp_reserved2: *mut u8,
        h_std_input: Handle,
        h_std_output: Handle,
        h_std_error: Handle,
    }

    #[repr(C)]
    struct ProcessInformation {
        h_process: Handle,
        h_thread: Handle,
        dw_process_id: u32,
        dw_thread_id: u32,
    }

    extern "system" {
        fn CreateProcessW(
            lp_application_name: *const u16,
            lp_command_line: *mut u16,
            lp_process_attributes: *mut c_void,
            lp_thread_attributes: *mut c_void,
            b_inherit_handles: i32,
            dw_creation_flags: u32,
            lp_environment: *mut c_void,
            lp_current_directory: *const u16,
            lp_startup_info: *const StartupInfoW,
            lp_process_information: *mut ProcessInformation,
        ) -> i32;
        fn CloseHandle(h_object: Handle) -> i32;
    }

    // Never combine CREATE_NO_WINDOW with DETACHED_PROCESS: Win32 ignores
    // CREATE_NO_WINDOW when both are set, causing child console processes to
    // allocate visible cmd windows. Passing bInheritHandles = 0 also prevents
    // leaking parent stdout/stderr pipes into the daemon (which would hang
    // `subprocess.run(..., capture_output=True)` callers).
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;

    let mut args = vec![
        exe.to_string_lossy().into_owned(),
        INTERNAL_POOL_FLAG.to_string(),
        state_path.to_string_lossy().into_owned(),
        workers_str.to_string(),
        root.to_string_lossy().into_owned(),
        python_cmd.program.to_string_lossy().into_owned(),
    ];
    args.extend(python_cmd.prefix_args.iter().cloned());
    let cmdline = args
        .iter()
        .map(|a| quote_windows_arg(a))
        .collect::<Vec<_>>()
        .join(" ");

    let mut cmdline_w: Vec<u16> = cmdline.encode_utf16().chain(Some(0)).collect();
    let exe_w: Vec<u16> = exe.as_os_str().encode_wide().chain(Some(0)).collect();

    unsafe {
        let mut si: StartupInfoW = zeroed();
        si.cb = size_of::<StartupInfoW>() as u32;
        let mut pi: ProcessInformation = zeroed();
        let ok = CreateProcessW(
            exe_w.as_ptr(),
            cmdline_w.as_mut_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            0, // bInheritHandles = FALSE
            CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP,
            ptr::null_mut(),
            ptr::null(),
            &si,
            &mut pi,
        );
        if ok != 0 {
            if !pi.h_thread.is_null() {
                CloseHandle(pi.h_thread);
            }
            if !pi.h_process.is_null() {
                CloseHandle(pi.h_process);
            }
            true
        } else {
            false
        }
    }
}

struct StartingLockGuard {
    path: Option<PathBuf>,
}

impl StartingLockGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn release(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

impl Drop for StartingLockGuard {
    fn drop(&mut self) {
        self.release();
    }
}

struct PendingHandshakeGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for PendingHandshakeGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

struct ActiveProxyGuard {
    shared: Arc<PoolShared>,
}

impl Drop for ActiveProxyGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.shared.state.lock() {
            guard.active_proxies = guard.active_proxies.saturating_sub(1);
            guard.last_activity = Instant::now();
            self.shared.state_cv.notify_all();
        }
    }
}

struct StandbyWorker {
    child: ManagedChild,
    stdin: ChildStdin,
    stdout: std::process::ChildStdout,
}

struct PoolState {
    ready: VecDeque<StandbyWorker>,
    in_flight: usize,
    active_proxies: usize,
    last_activity: Instant,
    stop_requested: bool,
    shutdown: bool,
}

struct PoolShared {
    target_workers: usize,
    root: PathBuf,
    program: PathBuf,
    prefix_args: Vec<String>,
    worker_script: WorkerScript,
    state: Mutex<PoolState>,
    state_cv: Condvar,
}

impl PoolShared {
    fn is_shutdown(&self) -> bool {
        self.state.lock().map(|g| g.shutdown).unwrap_or(true)
    }

    fn touch_activity(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.last_activity = Instant::now();
        }
    }

    fn request_stop(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.stop_requested = true;
            self.state_cv.notify_all();
        }
    }

    fn should_exit_accept_loop(&self, idle_timeout: Duration) -> bool {
        match self.state.lock() {
            Ok(guard) => {
                if guard.stop_requested {
                    return true;
                }
                guard.active_proxies == 0 && guard.last_activity.elapsed() >= idle_timeout
            }
            Err(_) => true,
        }
    }

    fn request_replenish(self: &Arc<Self>) {
        if self.target_workers == 0 {
            return;
        }
        let mut to_spawn = 0usize;
        if let Ok(mut guard) = self.state.lock() {
            if !guard.shutdown && !guard.stop_requested {
                let current = guard.ready.len() + guard.in_flight;
                if current < self.target_workers {
                    to_spawn = self.target_workers - current;
                    guard.in_flight += to_spawn;
                }
            }
        }
        for _ in 0..to_spawn {
            let shared = Arc::clone(self);
            thread::spawn(move || shared.spawn_one_standby());
        }
    }

    fn spawn_one_standby(&self) {
        let mut cmd = Command::new(&self.program);
        cmd.args(&self.prefix_args);
        self.worker_script.apply_to_command(&mut cmd);
        cmd.current_dir(&self.root)
            .env("PYTHONUTF8", "1")
            .env("FAST_PYTEST_POOL_STANDBY", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        let spawned = (|| -> Option<StandbyWorker> {
            let mut child =
                ManagedChild::spawn_hidden(&mut cmd, "pool-standby", &self.program).ok()?;
            let stdin = child.take_stdin()?;
            let stdout = child.take_stdout()?;

            let (tx, rx) = mpsc::channel::<Option<std::process::ChildStdout>>();
            let reader_handle = thread::spawn(move || {
                let mut buf_reader = BufReader::new(stdout);
                let ok = matches!(
                    read_bounded_pipe_line(&mut buf_reader, MAX_HANDSHAKE_LINE_BYTES),
                    Ok(Some(line)) if line.trim() == "READY"
                );
                let _ = tx.send(ok.then(|| buf_reader.into_inner()));
            });

            let deadline = Instant::now() + STANDBY_READY_TIMEOUT;
            let ready_stdout = loop {
                if self.is_shutdown() || Instant::now() >= deadline {
                    child.kill_and_wait();
                    let _ = reader_handle.join();
                    return None;
                }
                let slice = deadline
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(50));
                match rx.recv_timeout(slice) {
                    Ok(Some(stdout)) => {
                        let _ = reader_handle.join();
                        break stdout;
                    }
                    Ok(None) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                        child.kill_and_wait();
                        let _ = reader_handle.join();
                        return None;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                }
            };

            Some(StandbyWorker {
                child,
                stdin,
                stdout: ready_stdout,
            })
        })();

        if let Ok(mut guard) = self.state.lock() {
            guard.in_flight = guard.in_flight.saturating_sub(1);
            if let Some(worker) = spawned {
                if guard.shutdown {
                    drop(guard);
                    let mut w = worker;
                    let _ = writeln!(w.stdin, r#"{{"cmd":"shutdown"}}"#);
                    let _ = w.stdin.flush();
                    drop(w.stdin);
                    w.child.kill_and_wait();
                    return;
                }
                guard.ready.push_back(worker);
            }
        }
    }

    fn take_ready_for_proxy(self: &Arc<Self>) -> Option<(StandbyWorker, ActiveProxyGuard)> {
        let mut guard = self.state.lock().ok()?;
        let worker = guard.ready.pop_front()?;
        guard.active_proxies += 1;
        guard.last_activity = Instant::now();
        drop(guard);
        Some((
            worker,
            ActiveProxyGuard {
                shared: Arc::clone(self),
            },
        ))
    }

    fn shutdown_idle_workers(&self) {
        let workers: Vec<StandbyWorker> = match self.state.lock() {
            Ok(mut guard) => {
                guard.shutdown = true;
                guard.ready.drain(..).collect()
            }
            Err(_) => return,
        };
        for mut w in workers {
            let _ = writeln!(w.stdin, r#"{{"cmd":"shutdown"}}"#);
            let _ = w.stdin.flush();
            drop(w.stdin);
            w.child.kill_and_wait();
        }
    }

    fn wait_for_active_proxies(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let Ok(mut guard) = self.state.lock() else {
            return;
        };
        while guard.active_proxies > 0 {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let Ok((g, wait_res)) = self.state_cv.wait_timeout(guard, remaining) else {
                break;
            };
            guard = g;
            if wait_res.timed_out() && guard.active_proxies > 0 {
                break;
            }
        }
    }
}

fn run_pool_accept_loop(
    listener: TcpListener,
    token: Arc<String>,
    shared: Arc<PoolShared>,
    state_path: &Path,
    idle_timeout: Duration,
    stop_drain_timeout: Duration,
) {
    let pending_handshakes = Arc::new(AtomicUsize::new(0));
    while !shared.should_exit_accept_loop(idle_timeout) {
        match listener.accept() {
            Ok((stream, _)) => {
                shared.touch_activity();
                let prev = pending_handshakes.fetch_add(1, Ordering::AcqRel);
                if prev >= MAX_PENDING_HANDSHAKES {
                    pending_handshakes.fetch_sub(1, Ordering::AcqRel);
                    drop(stream);
                    continue;
                }
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_nodelay(true);
                let token_clone = Arc::clone(&token);
                let shared_conn = Arc::clone(&shared);
                let counter_clone = Arc::clone(&pending_handshakes);
                thread::spawn(move || {
                    let _guard = PendingHandshakeGuard {
                        counter: counter_clone,
                    };
                    handle_pool_connection(stream, &token_clone, &shared_conn);
                });
            }
            Err(ref e) if e.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(25));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(25));
            }
        }
    }

    drop(listener);
    remove_state_file_if_matches(state_path, Some(std::process::id()), &token);
    shared.shutdown_idle_workers();
    shared.wait_for_active_proxies(stop_drain_timeout);
}

/// Run the background standby pool daemon until stopped or idle for [`IDLE_TIMEOUT`].
pub fn run_pool_daemon(raw_args: &[String]) -> Result<(), String> {
    if raw_args.len() < 4 {
        return Err("invalid internal pool arguments".to_string());
    }
    let state_path = PathBuf::from(&raw_args[0]);
    let mut starting_lock = StartingLockGuard::new(state_path.with_extension("starting"));
    let target_workers = raw_args[1].parse::<usize>().unwrap_or(4).clamp(1, 16);
    let root = PathBuf::from(&raw_args[2]);
    let program = PathBuf::from(&raw_args[3]);
    let prefix_args = raw_args[4..].to_vec();

    let temp_dir = TempDir::create()?;
    let worker_script = write_worker_script(temp_dir.path())?;
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("failed to bind standby pool listener: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed to configure pool listener: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("failed to read pool local_addr: {e}"))?
        .port();
    let token = Arc::new(generate_auth_token()?);
    write_state_file(&state_path, port, &token)?;
    starting_lock.release();

    let shared = Arc::new(PoolShared {
        target_workers,
        root,
        program,
        prefix_args,
        worker_script,
        state: Mutex::new(PoolState {
            ready: VecDeque::new(),
            in_flight: 0,
            active_proxies: 0,
            last_activity: Instant::now(),
            stop_requested: false,
            shutdown: false,
        }),
        state_cv: Condvar::new(),
    });
    shared.request_replenish();

    run_pool_accept_loop(
        listener,
        token,
        shared,
        &state_path,
        IDLE_TIMEOUT,
        STOP_DRAIN_TIMEOUT,
    );
    Ok(())
}

fn handle_pool_connection(mut stream: TcpStream, expected_token: &str, shared: &Arc<PoolShared>) {
    let Ok(clone_for_read) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(clone_for_read);
    let deadline = Instant::now() + HANDSHAKE_DEADLINE;

    let Ok(Some(auth_line)) =
        read_bounded_tcp_line(&mut reader, MAX_HANDSHAKE_LINE_BYTES, Some(deadline))
    else {
        return;
    };
    let Some(provided) = auth_line.trim().strip_prefix("AUTH ") else {
        return;
    };
    if !constant_time_eq(provided.as_bytes(), expected_token.as_bytes()) {
        return;
    }
    let Ok(Some(cmd_line)) =
        read_bounded_tcp_line(&mut reader, MAX_HANDSHAKE_LINE_BYTES, Some(deadline))
    else {
        return;
    };
    match cmd_line.trim() {
        "STOP" => {
            shared.request_stop();
            let _ = stream.write_all(b"OK\n");
            let _ = stream.flush();
        }
        "ACQUIRE" => {
            let Some((mut worker, active_guard)) = shared.take_ready_for_proxy() else {
                shared.request_replenish();
                let _ = stream.write_all(b"MISS\n");
                let _ = stream.flush();
                return;
            };
            shared.request_replenish();
            let _ = stream.set_read_timeout(None);
            // On Windows, `try_clone()` duplicates the socket with its own SO_RCVTIMEO,
            // so clear the handshake timeout on the reader handle as well.
            let _ = reader.get_ref().set_read_timeout(None);
            if stream
                .write_all(b"HIT\n")
                .and_then(|()| stream.flush())
                .is_err()
            {
                worker.child.kill_and_wait();
                drop(active_guard);
                return;
            }
            thread::spawn(move || proxy_worker(reader, stream, worker, active_guard));
        }
        _ => {}
    }
}

fn proxy_worker(
    mut client_in: BufReader<TcpStream>,
    mut client_out: TcpStream,
    mut worker: StandbyWorker,
    _active_guard: ActiveProxyGuard,
) {
    let mut worker_out = worker.stdout;
    let out_thread = thread::spawn(move || {
        let mut buf = [0u8; 8192];
        loop {
            match worker_out.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if client_out.write_all(&buf[..n]).is_err() || client_out.flush().is_err() {
                        break;
                    }
                }
            }
        }
        let _ = client_out.shutdown(Shutdown::Both);
    });

    while let Ok(Some(line)) = read_bounded_tcp_line(&mut client_in, MAX_PROXY_LINE_BYTES, None) {
        if worker.stdin.write_all(line.as_bytes()).is_err() || worker.stdin.flush().is_err() {
            break;
        }
    }
    drop(worker.stdin);
    worker.child.kill_and_wait();
    let _ = out_thread.join();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spawn_test_echo_standby() -> StandbyWorker {
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("python");
            c.args([
                "-u",
                "-c",
                "import sys\nfor line in sys.stdin:\n    sys.stdout.write(line)\n    sys.stdout.flush()\n",
            ]);
            c
        };
        #[cfg(not(windows))]
        let mut cmd = Command::new("cat");

        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child =
            ManagedChild::spawn_hidden(&mut cmd, "test-standby", Path::new("echo-worker"))
                .expect("spawn test standby");
        let stdin = child.take_stdin().expect("stdin");
        let stdout = child.take_stdout().expect("stdout");
        StandbyWorker {
            child,
            stdin,
            stdout,
        }
    }

    #[test]
    fn pool_state_path_should_be_deterministic_and_vary_with_root_and_python() {
        let py_a = PythonWorkerCmd {
            program: PathBuf::from("python"),
            prefix_args: Vec::new(),
            extra_pytest_args: Vec::new(),
        };
        let py_b = PythonWorkerCmd {
            program: PathBuf::from("python3"),
            prefix_args: Vec::new(),
            extra_pytest_args: Vec::new(),
        };
        let p1 = pool_state_path(Path::new("/repo/a"), &py_a);
        let p2 = pool_state_path(Path::new("/repo/a"), &py_a);
        let p3 = pool_state_path(Path::new("/repo/b"), &py_a);
        let p4 = pool_state_path(Path::new("/repo/a"), &py_b);
        assert_eq!(p1, p2);
        assert_ne!(p1, p3);
        assert_ne!(p1, p4);

        let orig = env::var_os("PYTHONPATH");
        env::set_var("PYTHONPATH", "/tmp/pool_a");
        let p_env_a = pool_state_path(Path::new("/repo/a"), &py_a);
        env::set_var("PYTHONPATH", "/tmp/pool_b");
        let p_env_b = pool_state_path(Path::new("/repo/a"), &py_a);
        match orig {
            Some(v) => env::set_var("PYTHONPATH", v),
            None => env::remove_var("PYTHONPATH"),
        }
        assert_ne!(p_env_a, p_env_b);
    }

    #[test]
    fn generate_auth_token_should_produce_distinct_64_hex_chars() {
        let t1 = generate_auth_token().expect("generate token 1");
        let t2 = generate_auth_token().expect("generate token 2");
        assert_eq!(t1.len(), 64);
        assert_eq!(t2.len(), 64);
        assert!(t1.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(t2.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(t1, t2);
    }

    #[test]
    fn constant_time_eq_should_handle_equal_same_len_and_different_len() {
        assert!(constant_time_eq(b"abcdef0123", b"abcdef0123"));
        assert!(!constant_time_eq(b"abcdef0123", b"abcdef0124"));
        assert!(!constant_time_eq(b"abcdef0123", b"abcdef012"));
        assert!(!constant_time_eq(b"", b"a"));
        assert!(constant_time_eq(b"", b""));
    }

    #[test]
    fn remove_state_file_if_matches_should_preserve_newer_daemon_state() {
        let td = TempDir::create().expect("temp dir");
        let state_path = td.path().join("pool.state");
        write_state_file(&state_path, 45678, "new-token").expect("write state");
        remove_state_file_if_matches(&state_path, Some(std::process::id()), "old-token");
        assert!(state_path.exists(), "must not delete mismatched token");
        remove_state_file_if_matches(&state_path, Some(std::process::id() + 9999), "new-token");
        assert!(state_path.exists(), "must not delete mismatched pid");
        remove_state_file_if_matches(&state_path, Some(std::process::id()), "new-token");
        assert!(!state_path.exists(), "must delete owned state file");
    }

    #[test]
    fn daemon_should_stay_alive_across_idle_timeout_while_proxy_is_active() {
        let td = TempDir::create().expect("temp dir");
        let state_path = td.path().join("idle.state");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        listener.set_nonblocking(true).expect("nonblocking");
        let port = listener.local_addr().expect("addr").port();
        let token = Arc::new(generate_auth_token().expect("token"));
        write_state_file(&state_path, port, &token).expect("write state");

        let shared = Arc::new(PoolShared {
            target_workers: 0,
            root: td.path().to_path_buf(),
            program: PathBuf::new(),
            prefix_args: Vec::new(),
            worker_script: WorkerScript::default(),
            state: Mutex::new(PoolState {
                ready: VecDeque::from([spawn_test_echo_standby()]),
                in_flight: 0,
                active_proxies: 0,
                last_activity: Instant::now(),
                stop_requested: false,
                shutdown: false,
            }),
            state_cv: Condvar::new(),
        });

        let token_srv = Arc::clone(&token);
        let shared_srv = Arc::clone(&shared);
        let state_srv = state_path.clone();
        let daemon = thread::spawn(move || {
            run_pool_accept_loop(
                listener,
                token_srv,
                shared_srv,
                &state_srv,
                Duration::from_millis(150),
                Duration::from_secs(2),
            );
        });

        let mut client = TcpStream::connect(("127.0.0.1", port)).expect("connect");
        writeln!(client, "AUTH {token}\nACQUIRE").expect("send acquire");
        client.flush().expect("flush");
        let mut reader = BufReader::new(client.try_clone().expect("clone"));
        let hit = read_bounded_tcp_line(
            &mut reader,
            256,
            Some(Instant::now() + Duration::from_secs(2)),
        )
        .expect("read hit")
        .expect("eof");
        assert_eq!(hit.trim(), "HIT");

        // Sleep longer than the 150ms idle timeout while the borrowed worker is active.
        thread::sleep(Duration::from_millis(320));
        writeln!(client, "ping-after-idle").expect("write ping");
        client.flush().expect("flush ping");
        let echoed = read_bounded_tcp_line(
            &mut reader,
            256,
            Some(Instant::now() + Duration::from_secs(2)),
        )
        .expect("read echo")
        .expect("proxy severed while active");
        assert_eq!(echoed.trim(), "ping-after-idle");

        // Closing the client ends the proxy, allowing the daemon to exit after idle timeout.
        drop(reader);
        drop(client);
        daemon
            .join()
            .expect("daemon should exit cleanly after idle");
        assert!(!state_path.exists());
    }

    #[test]
    fn slowloris_and_oversized_clients_must_not_stall_valid_acquire() {
        let td = TempDir::create().expect("temp dir");
        let state_path = td.path().join("dos.state");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        listener.set_nonblocking(true).expect("nonblocking");
        let port = listener.local_addr().expect("addr").port();
        let token = Arc::new(generate_auth_token().expect("token"));
        write_state_file(&state_path, port, &token).expect("write state");

        let shared = Arc::new(PoolShared {
            target_workers: 0,
            root: td.path().to_path_buf(),
            program: PathBuf::new(),
            prefix_args: Vec::new(),
            worker_script: WorkerScript::default(),
            state: Mutex::new(PoolState {
                ready: VecDeque::from([spawn_test_echo_standby()]),
                in_flight: 0,
                active_proxies: 0,
                last_activity: Instant::now(),
                stop_requested: false,
                shutdown: false,
            }),
            state_cv: Condvar::new(),
        });

        let token_srv = Arc::clone(&token);
        let shared_srv = Arc::clone(&shared);
        let state_srv = state_path;
        let daemon = thread::spawn(move || {
            run_pool_accept_loop(
                listener,
                token_srv,
                shared_srv,
                &state_srv,
                Duration::from_secs(10),
                Duration::from_secs(2),
            );
        });

        // 1. Slowloris client opens connection and sends partial bytes without newline.
        let mut slow = TcpStream::connect(("127.0.0.1", port)).expect("connect slow");
        slow.write_all(b"AUTH ").expect("write partial");
        slow.flush().expect("flush partial");

        // 2. Oversized line without newline should be rejected promptly.
        let mut huge = TcpStream::connect(("127.0.0.1", port)).expect("connect huge");
        let _ = huge.write_all(&vec![b'A'; MAX_HANDSHAKE_LINE_BYTES + 128]);
        let _ = huge.flush();

        // 3. Concurrent valid ACQUIRE must succeed immediately despite slow/huge peers.
        let t0 = Instant::now();
        let mut valid = TcpStream::connect(("127.0.0.1", port)).expect("connect valid");
        writeln!(valid, "AUTH {token}\nACQUIRE").expect("send valid");
        valid.flush().expect("flush valid");
        let mut reader = BufReader::new(valid.try_clone().expect("clone valid"));
        let hit = read_bounded_tcp_line(
            &mut reader,
            256,
            Some(Instant::now() + Duration::from_secs(1)),
        )
        .expect("read hit")
        .expect("eof");
        assert_eq!(hit.trim(), "HIT");
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "valid ACQUIRE was stalled by slowloris peer: {:?}",
            t0.elapsed()
        );
        drop(reader);
        drop(valid);

        // Stop daemon cleanly.
        let mut stop = TcpStream::connect(("127.0.0.1", port)).expect("connect stop");
        writeln!(stop, "AUTH {token}\nSTOP").expect("send stop");
        stop.flush().expect("flush stop");
        let mut stop_reader = BufReader::new(stop);
        let ok = read_bounded_tcp_line(
            &mut stop_reader,
            256,
            Some(Instant::now() + Duration::from_secs(2)),
        )
        .expect("read ok")
        .expect("eof");
        assert_eq!(ok.trim(), "OK");
        drop(slow);
        drop(huge);
        daemon.join().expect("daemon join");
    }

    #[cfg(windows)]
    #[test]
    fn quote_windows_arg_should_handle_spaces_quotes_and_trailing_backslashes() {
        assert_eq!(quote_windows_arg("plain"), "plain");
        assert_eq!(quote_windows_arg(""), r#""""#);
        assert_eq!(
            quote_windows_arg(r#"C:\my dir\file name\"#),
            r#""C:\my dir\file name\\""#
        );
        assert_eq!(quote_windows_arg(r#"a"b"#), r#""a\"b""#);
    }
}
