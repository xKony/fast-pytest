//! Opt-in clean pre-warmed Python standby pool (`--pool` / `--pool-stop`).
//!
//! Keeps `N` pristine Python worker processes parked right after `import pytest`
//! (before importing any user code or entering `pytest.main()`). Each CLI invocation
//! borrows fresh standby workers over authenticated loopback TCP, executes tests once,
//! and lets those workers exit so zero stale state can ever leak across runs while
//! the daemon quietly replenishes fresh replacements in the background.

use std::collections::hash_map::RandomState;
use std::collections::VecDeque;
use std::env;
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::process::{ManagedChild, TempDir};
use crate::worker::{write_worker_script, PythonWorkerCmd};

/// Idle duration after which the standby pool shuts itself down automatically.
const IDLE_TIMEOUT: Duration = Duration::from_secs(300);

/// Internal CLI flag used when re-executing `fast-pytest` as a background pool daemon.
pub const INTERNAL_POOL_FLAG: &str = "--internal-pool-serve";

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
    env::temp_dir().join(format!("fast-pytest-pool-{hash:016x}.state"))
}

struct PoolEndpoint {
    port: u16,
    token: String,
}

fn read_endpoint(state_path: &Path) -> Option<PoolEndpoint> {
    let raw = fs::read_to_string(state_path).ok()?;
    let mut parts = raw.split_whitespace();
    let port = parts.next()?.parse::<u16>().ok()?;
    let token = parts.next()?.to_string();
    (!token.is_empty()).then_some(PoolEndpoint { port, token })
}

fn generate_auth_token() -> String {
    let mut out = String::with_capacity(32);
    for _ in 0..2 {
        let val = RandomState::new().build_hasher().finish();
        out.push_str(&format!("{val:016x}"));
    }
    out
}

fn write_state_file(path: &Path, port: u16, token: &str) -> Result<(), String> {
    let content = format!("{port} {token} {}\n", std::process::id());
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut fh = opts
        .open(&tmp)
        .map_err(|e| format!("failed to write pool state file {}: {e}", tmp.display()))?;
    fh.write_all(content.as_bytes())
        .map_err(|e| format!("failed to write pool state: {e}"))?;
    drop(fh);
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("failed to publish pool state {}: {e}", path.display())
    })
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

    let Ok(mut stream) = TcpStream::connect_timeout(
        &std::net::SocketAddr::from(([127, 0, 0, 1], endpoint.port)),
        Duration::from_millis(50),
    ) else {
        let _ = fs::remove_file(&state_path);
        spawn_daemon_background(&state_path, target_workers, root, python_cmd);
        return None;
    };
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));

    if writeln!(stream, "AUTH {}\nACQUIRE", endpoint.token)
        .and_then(|()| stream.flush())
        .is_err()
    {
        return None;
    }

    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut reply = String::new();
    if reader.read_line(&mut reply).ok()? == 0 || reply.trim() != "HIT" {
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
    if let Ok(mut stream) = TcpStream::connect_timeout(
        &std::net::SocketAddr::from(([127, 0, 0, 1], endpoint.port)),
        Duration::from_millis(200),
    ) {
        let _ = writeln!(stream, "AUTH {}\nSTOP", endpoint.token);
        let _ = stream.flush();
        let _ = fs::remove_file(&state_path);
        return true;
    }
    let _ = fs::remove_file(&state_path);
    false
}

fn spawn_daemon_background(
    state_path: &Path,
    workers: usize,
    root: &Path,
    python_cmd: &PythonWorkerCmd,
) {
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
    if fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&lock_path)
        .is_err()
    {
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

struct StandbyWorker {
    child: ManagedChild,
    stdin: ChildStdin,
    stdout: std::process::ChildStdout,
}

struct PoolState {
    ready: VecDeque<StandbyWorker>,
    in_flight: usize,
    shutdown: bool,
}

struct PoolShared {
    target_workers: usize,
    root: PathBuf,
    program: PathBuf,
    prefix_args: Vec<String>,
    script_path: PathBuf,
    state: Mutex<PoolState>,
}

impl PoolShared {
    fn request_replenish(self: &Arc<Self>) {
        let mut to_spawn = 0usize;
        if let Ok(mut guard) = self.state.lock() {
            if !guard.shutdown {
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
        cmd.args(&self.prefix_args)
            .arg(&self.script_path)
            .current_dir(&self.root)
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
            let mut buf_reader = BufReader::new(stdout);
            let mut ready_line = String::new();
            if buf_reader.read_line(&mut ready_line).ok()? == 0 || ready_line.trim() != "READY" {
                child.kill_and_wait();
                return None;
            }
            Some(StandbyWorker {
                child,
                stdin,
                stdout: buf_reader.into_inner(),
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

    fn take_ready(&self) -> Option<StandbyWorker> {
        let mut guard = self.state.lock().ok()?;
        guard.ready.pop_front()
    }

    fn shutdown_all(&self) {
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
}

/// Run the background standby pool daemon until stopped or idle for [`IDLE_TIMEOUT`].
pub fn run_pool_daemon(raw_args: &[String]) -> Result<(), String> {
    if raw_args.len() < 4 {
        return Err("invalid internal pool arguments".to_string());
    }
    let state_path = PathBuf::from(&raw_args[0]);
    let target_workers = raw_args[1].parse::<usize>().unwrap_or(4).clamp(1, 16);
    let root = PathBuf::from(&raw_args[2]);
    let program = PathBuf::from(&raw_args[3]);
    let prefix_args = raw_args[4..].to_vec();

    let temp_dir = TempDir::create()?;
    let script_path = write_worker_script(temp_dir.path())?;
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("failed to bind standby pool listener: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed to configure pool listener: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("failed to read pool local_addr: {e}"))?
        .port();
    let token = generate_auth_token();
    write_state_file(&state_path, port, &token)?;
    let _ = fs::remove_file(state_path.with_extension("starting"));

    let shared = Arc::new(PoolShared {
        target_workers,
        root,
        program,
        prefix_args,
        script_path,
        state: Mutex::new(PoolState {
            ready: VecDeque::new(),
            in_flight: 0,
            shutdown: false,
        }),
    });
    shared.request_replenish();

    let mut last_activity = Instant::now();
    let mut stop_requested = false;
    while !stop_requested {
        match listener.accept() {
            Ok((stream, _)) => {
                last_activity = Instant::now();
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let shared_conn = Arc::clone(&shared);
                let stop_flag = handle_pool_connection(stream, &token, &shared_conn);
                if stop_flag {
                    stop_requested = true;
                }
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if last_activity.elapsed() >= IDLE_TIMEOUT {
                    break;
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(25));
            }
        }
    }

    shared.shutdown_all();
    let _ = fs::remove_file(&state_path);
    Ok(())
}

fn handle_pool_connection(
    mut stream: TcpStream,
    expected_token: &str,
    shared: &Arc<PoolShared>,
) -> bool {
    let Ok(clone_for_read) = stream.try_clone() else {
        return false;
    };
    let mut reader = BufReader::new(clone_for_read);
    let mut auth_line = String::new();
    let mut cmd_line = String::new();
    if reader.read_line(&mut auth_line).unwrap_or(0) == 0 {
        return false;
    }
    let Some(provided) = auth_line.trim().strip_prefix("AUTH ") else {
        return false;
    };
    if provided != expected_token {
        return false;
    }
    if reader.read_line(&mut cmd_line).unwrap_or(0) == 0 {
        return false;
    }
    match cmd_line.trim() {
        "STOP" => {
            let _ = stream.write_all(b"OK\n");
            let _ = stream.flush();
            true
        }
        "ACQUIRE" => {
            let Some(mut worker) = shared.take_ready() else {
                shared.request_replenish();
                let _ = stream.write_all(b"MISS\n");
                let _ = stream.flush();
                return false;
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
                return false;
            }
            thread::spawn(move || proxy_worker(reader, stream, worker));
            false
        }
        _ => false,
    }
}

fn proxy_worker(
    mut client_in: BufReader<TcpStream>,
    mut client_out: TcpStream,
    mut worker: StandbyWorker,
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

    let mut line = String::new();
    loop {
        line.clear();
        match client_in.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                if worker.stdin.write_all(line.as_bytes()).is_err() || worker.stdin.flush().is_err()
                {
                    break;
                }
            }
        }
    }
    drop(worker.stdin);
    worker.child.kill_and_wait();
    let _ = out_thread.join();
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn generate_auth_token_should_produce_32_hex_chars() {
        let token = generate_auth_token();
        assert_eq!(token.len(), 32);
        assert!(token.bytes().all(|b| b.is_ascii_hexdigit()));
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
