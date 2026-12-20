//! Live single-line terminal progress reporter (`uv`-style) on `stderr`.
//!
//! Automatically activates only when `stderr` is an interactive terminal and `TERM != "dumb"`.
//! On non-TTY outputs (CI logs, pipes, test harnesses), all operations are fast no-ops so
//! `stdout` and `stderr` remain completely clean and machine-parseable.

use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::io::{self, IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::reports::TestCounts;

const UNICODE_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const ASCII_FRAMES: &[&str] = &["-", "\\", "|", "/"];
const TICK_INTERVAL: Duration = Duration::from_millis(80);
const DEFAULT_TERM_WIDTH: usize = 100;
const SYNC_BEGIN: &str = "\x1b[?2026h";
const SYNC_END: &str = "\x1b[?2026l";
const HIDE_CURSOR: &str = "\x1b[?25l";
const SHOW_CURSOR: &str = "\x1b[?25h";
const CLEAR_TO_EOL: &str = "\x1b[K";
const CLEAR_LINE: &str = "\x1b[2K";

/// Compact subset of test counts displayed live in the status line.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LiveCounts {
    pub passed: usize,
    pub failed: usize,
    pub errors: usize,
    pub skipped: usize,
}

impl LiveCounts {
    pub fn from_test_counts(counts: &TestCounts) -> Self {
        Self {
            passed: counts.passed,
            failed: counts.failed,
            errors: counts.errors,
            skipped: counts.skipped,
        }
    }

    fn add_assign(&mut self, other: Self) {
        self.passed += other.passed;
        self.failed += other.failed;
        self.errors += other.errors;
        self.skipped += other.skipped;
    }

    fn total(self) -> usize {
        self.passed + self.failed + self.errors + self.skipped
    }
}

/// Whether parallel progress tracks dynamic work units or static shards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitKind {
    Units,
    Shards,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Starting {
        ready_workers: usize,
        total_workers: usize,
    },
    Running,
    Serial {
        total_files: usize,
    },
    Finalizing(&'static str),
}

#[derive(Debug, Clone)]
struct ActiveWorker {
    target: String,
    live_counts: LiveCounts,
}

/// Pure, testable state backing the live progress status line.
#[derive(Debug)]
struct ProgressState {
    phase: Phase,
    unit_kind: UnitKind,
    total_units: usize,
    completed_units: usize,
    completed_counts: LiveCounts,
    active_workers: BTreeMap<String, ActiveWorker>,
}

impl ProgressState {
    fn new(total_workers: usize, total_units: usize, unit_kind: UnitKind) -> Self {
        let phase = if total_workers > 0 {
            Phase::Starting {
                ready_workers: 0,
                total_workers,
            }
        } else {
            Phase::Running
        };
        Self {
            phase,
            unit_kind,
            total_units,
            completed_units: 0,
            completed_counts: LiveCounts::default(),
            active_workers: BTreeMap::new(),
        }
    }

    fn worker_ready(&mut self) {
        if let Phase::Starting {
            ready_workers,
            total_workers,
        } = &mut self.phase
        {
            *ready_workers = (*ready_workers + 1).min(*total_workers);
        }
    }

    fn worker_start_task(&mut self, worker_id: &str, target: &str) {
        if matches!(self.phase, Phase::Starting { .. }) {
            self.phase = Phase::Running;
        }
        self.active_workers.insert(
            worker_id.to_string(),
            ActiveWorker {
                target: shorten_target(target),
                live_counts: LiveCounts::default(),
            },
        );
    }

    fn worker_update_live(&mut self, worker_id: &str, counts: LiveCounts, nodeid: &str) {
        if matches!(self.phase, Phase::Starting { .. }) {
            self.phase = Phase::Running;
        }
        let entry = self
            .active_workers
            .entry(worker_id.to_string())
            .or_insert_with(|| ActiveWorker {
                target: String::new(),
                live_counts: LiveCounts::default(),
            });
        entry.live_counts = counts;
        if !nodeid.is_empty() {
            entry.target = shorten_target(nodeid);
        }
    }

    fn worker_finish_task(&mut self, worker_id: &str, units_done: usize, final_counts: LiveCounts) {
        self.active_workers.remove(worker_id);
        self.completed_units = (self.completed_units + units_done)
            .min(self.total_units.max(self.completed_units + units_done));
        self.completed_counts.add_assign(final_counts);
    }

    fn enter_serial(&mut self, total_files: usize) {
        self.active_workers.clear();
        self.phase = Phase::Serial { total_files };
    }

    fn enter_finalizing(&mut self, stage: &'static str) {
        self.active_workers.clear();
        self.phase = Phase::Finalizing(stage);
    }

    fn total_live_counts(&self) -> LiveCounts {
        let mut totals = self.completed_counts;
        for w in self.active_workers.values() {
            totals.add_assign(w.live_counts);
        }
        totals
    }

    fn render_line(
        &self,
        frame_idx: usize,
        elapsed: Duration,
        max_width: usize,
        unicode: bool,
    ) -> String {
        let frames = if unicode {
            UNICODE_FRAMES
        } else {
            ASCII_FRAMES
        };
        let spinner = frames[frame_idx % frames.len()];
        let sep = if unicode { " · " } else { " | " };
        let ellipsis = if unicode { "…" } else { "..." };
        let suffix = format!(" [{:.1}s]", elapsed.as_secs_f64());
        let width_budget = max_width.max(1);

        let prefix = match self.phase {
            Phase::Starting {
                ready_workers,
                total_workers,
            } => {
                format!("{spinner} Starting workers ({ready_workers}/{total_workers} ready)")
            }
            Phase::Running => {
                let mut s = String::new();
                let unit_suffix = match self.unit_kind {
                    UnitKind::Units => "",
                    UnitKind::Shards => " shards",
                };
                let _ = write!(
                    s,
                    "{spinner} [{}/{}{unit_suffix}]",
                    self.completed_units, self.total_units
                );
                let active = self.active_workers.len();
                if active > 0 {
                    let _ = write!(s, " {active} active");
                }
                if let Some(counts_str) = format_live_counts(self.total_live_counts()) {
                    s.push_str(sep);
                    s.push_str(&counts_str);
                }
                s
            }
            Phase::Serial { total_files } => {
                let mut s = format!("{spinner} [serial] {total_files} file(s)");
                if let Some(counts_str) = format_live_counts(self.total_live_counts()) {
                    s.push_str(sep);
                    s.push_str(&counts_str);
                }
                s
            }
            Phase::Finalizing(stage) => format!("{spinner} Finalizing {stage}..."),
        };

        let active_summary = format_active_targets(&self.active_workers);
        let mut line = prefix;
        let suffix_len = suffix.chars().count();
        let prefix_len = line.chars().count();

        if let Some(targets) = active_summary {
            let sep_len = sep.chars().count();
            let remaining = width_budget.saturating_sub(prefix_len + sep_len + suffix_len);
            if remaining >= 8 {
                line.push_str(sep);
                line.push_str(&truncate_chars(&targets, remaining, ellipsis));
            }
        }

        let max_before_suffix = width_budget.saturating_sub(suffix_len);
        if line.chars().count() > max_before_suffix {
            line = truncate_chars(&line, max_before_suffix, ellipsis);
        }
        line.push_str(&suffix);
        if line.chars().count() > width_budget {
            line = truncate_chars(&line, width_budget, ellipsis);
        }
        line
    }
}

fn format_live_counts(counts: LiveCounts) -> Option<String> {
    if counts.total() == 0 {
        return None;
    }
    let mut parts = Vec::with_capacity(4);
    if counts.passed > 0 {
        parts.push(format!("{} passed", counts.passed));
    }
    if counts.failed > 0 {
        parts.push(format!("{} failed", counts.failed));
    }
    if counts.errors > 0 {
        parts.push(format!("{} errors", counts.errors));
    }
    if counts.skipped > 0 {
        parts.push(format!("{} skipped", counts.skipped));
    }
    Some(parts.join(", "))
}

fn format_active_targets(active: &BTreeMap<String, ActiveWorker>) -> Option<String> {
    let mut iter = active.values().filter(|w| !w.target.is_empty());
    let first = iter.next()?;
    let others = iter.count();
    if others > 0 {
        Some(format!("{} (+{others})", first.target))
    } else {
        Some(first.target.clone())
    }
}

/// Strip leading directory components from a pytest target/nodeid so the filename and
/// test function name stay visible in compact single-line status output.
fn shorten_target(raw: &str) -> String {
    let trimmed = raw.trim();
    let (file_part, rest) = match trimmed.split_once("::") {
        Some((f, r)) => (f, Some(r)),
        None => (trimmed, None),
    };
    let short_file = file_part
        .rsplit(['/', '\\'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(file_part);
    match rest {
        Some(r) if !r.is_empty() => format!("{short_file}::{r}"),
        _ => short_file.to_string(),
    }
}

fn truncate_chars(s: &str, max_chars: usize, ellipsis: &str) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    let ell_len = ellipsis.chars().count();
    if max_chars <= ell_len {
        return ellipsis.chars().take(max_chars).collect();
    }
    let keep = max_chars - ell_len;
    let mut out: String = s.chars().take(keep).collect();
    out.push_str(ellipsis);
    out
}

fn build_draw_frame(
    out: &mut String,
    line: &str,
    last_rendered_len: usize,
    ansi: bool,
    hide_cursor: bool,
) {
    out.clear();
    if ansi {
        // Synchronized update + single write prevents mid-frame tearing and cursor strobe.
        out.push_str(SYNC_BEGIN);
        if hide_cursor {
            out.push_str(HIDE_CURSOR);
        }
        out.push('\r');
        out.push_str(line);
        out.push_str(CLEAR_TO_EOL);
        out.push_str(SYNC_END);
    } else {
        let new_len = line.chars().count();
        let pad = last_rendered_len.saturating_sub(new_len);
        out.push('\r');
        out.push_str(line);
        for _ in 0..pad {
            out.push(' ');
        }
    }
}

fn build_clear_frame(out: &mut String, last_rendered_len: usize, ansi: bool, show_cursor: bool) {
    out.clear();
    if ansi {
        out.push_str(SYNC_BEGIN);
        if last_rendered_len > 0 {
            out.push('\r');
            out.push_str(CLEAR_LINE);
        }
        if show_cursor {
            out.push_str(SHOW_CURSOR);
        }
        out.push_str(SYNC_END);
    } else if last_rendered_len > 0 {
        out.push('\r');
        for _ in 0..last_rendered_len {
            out.push(' ');
        }
        out.push('\r');
    }
}

struct SharedInner {
    state: ProgressState,
    last_rendered: String,
    last_rendered_len: usize,
    frame_buf: String,
    paused: bool,
    stopped: bool,
    unicode: bool,
    ansi: bool,
    cursor_hidden: bool,
    prev_console_mode: Option<u32>,
    start: Instant,
}

impl SharedInner {
    fn clear_line(&mut self, err: &mut io::StderrLock<'_>, restore_cursor: bool) {
        let show_cursor = restore_cursor && self.ansi && self.cursor_hidden;
        if self.last_rendered_len == 0 && !show_cursor {
            return;
        }
        build_clear_frame(
            &mut self.frame_buf,
            self.last_rendered_len,
            self.ansi,
            show_cursor,
        );
        let _ = err.write_all(self.frame_buf.as_bytes());
        let _ = err.flush();
        self.last_rendered.clear();
        self.last_rendered_len = 0;
        if show_cursor {
            self.cursor_hidden = false;
        }
    }

    fn draw_line(&mut self, frame_idx: usize, err: &mut io::StderrLock<'_>) {
        if self.paused || self.stopped {
            return;
        }
        let width = terminal_width().saturating_sub(1).max(1);
        let line = self
            .state
            .render_line(frame_idx, self.start.elapsed(), width, self.unicode);
        let hide_cursor = self.ansi && !self.cursor_hidden;
        if !hide_cursor && line == self.last_rendered {
            return;
        }
        build_draw_frame(
            &mut self.frame_buf,
            &line,
            self.last_rendered_len,
            self.ansi,
            hide_cursor,
        );
        let _ = err.write_all(self.frame_buf.as_bytes());
        let _ = err.flush();
        self.last_rendered_len = line.chars().count();
        self.last_rendered = line;
        if hide_cursor {
            self.cursor_hidden = true;
        }
    }
}

struct ActiveReporter {
    shared: Arc<(Mutex<SharedInner>, Condvar)>,
    stopped: Arc<AtomicBool>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

/// Live terminal progress reporter.
///
/// When `stderr` is not an interactive terminal, holds `None` internally so all updates
/// are cheap no-ops.
pub struct ProgressReporter {
    inner: Option<ActiveReporter>,
}

impl ProgressReporter {
    /// Start a live progress spinner if `stderr` is an interactive terminal and `TERM != "dumb"`.
    pub fn start_if_tty(total_workers: usize, total_units: usize, unit_kind: UnitKind) -> Self {
        if !should_enable_progress() {
            return Self { inner: None };
        }

        let unicode = supports_unicode();
        let (ansi, prev_console_mode) = enable_ansi_mode();
        let shared = Arc::new((
            Mutex::new(SharedInner {
                state: ProgressState::new(total_workers, total_units, unit_kind),
                last_rendered: String::new(),
                last_rendered_len: 0,
                frame_buf: String::with_capacity(256),
                paused: false,
                stopped: false,
                unicode,
                ansi,
                cursor_hidden: false,
                prev_console_mode,
                start: Instant::now(),
            }),
            Condvar::new(),
        ));
        let stopped = Arc::new(AtomicBool::new(false));

        let thread_shared = Arc::clone(&shared);
        let thread_stopped = Arc::clone(&stopped);
        let handle = thread::Builder::new()
            .name("fast-pytest-progress".to_string())
            .spawn(move || {
                let mut frame_idx = 0usize;
                let (lock, cvar) = &*thread_shared;
                let mut guard = match lock.lock() {
                    Ok(g) => g,
                    Err(_) => return,
                };
                loop {
                    if guard.stopped || thread_stopped.load(Ordering::Acquire) {
                        let mut err = io::stderr().lock();
                        guard.clear_line(&mut err, true);
                        break;
                    }
                    if !guard.paused {
                        let mut err = io::stderr().lock();
                        guard.draw_line(frame_idx, &mut err);
                        frame_idx = frame_idx.wrapping_add(1);
                    }
                    let wait_res = cvar.wait_timeout(guard, TICK_INTERVAL);
                    guard = match wait_res {
                        Ok((g, _)) => g,
                        Err(_) => break,
                    };
                }
            })
            .ok();

        match handle {
            Some(h) => Self {
                inner: Some(ActiveReporter {
                    shared,
                    stopped,
                    handle: Mutex::new(Some(h)),
                }),
            },
            None => Self { inner: None },
        }
    }

    /// Record that a worker process finished startup and is ready to accept work.
    pub fn worker_ready(&self) {
        self.with_state(|s| s.worker_ready());
    }

    /// Record that a worker/shard/lane started running `target`.
    pub fn worker_start_task(&self, worker_id: &str, target: &str) {
        self.with_state(|s| s.worker_start_task(worker_id, target));
    }

    /// Update live in-flight test counts and current nodeid for an active worker.
    pub fn worker_update_live(&self, worker_id: &str, counts: LiveCounts, nodeid: &str) {
        self.with_state(|s| s.worker_update_live(worker_id, counts, nodeid));
    }

    /// Record completion of a batch/shard on `worker_id`.
    pub fn worker_finish_task(&self, worker_id: &str, units_done: usize, final_counts: LiveCounts) {
        self.with_state(|s| s.worker_finish_task(worker_id, units_done, final_counts));
    }

    /// Transition the status line into the serial lane phase.
    pub fn enter_serial(&self, total_files: usize) {
        self.with_state(|s| s.enter_serial(total_files));
    }

    /// Transition the status line into a post-run finalization step (e.g. coverage/JUnit).
    pub fn enter_finalizing(&self, stage: &'static str) {
        self.with_state(|s| s.enter_finalizing(stage));
    }

    /// Temporarily clear the status line while `f` writes to `stdout`/`stderr`, then resume.
    pub fn suspend<R>(&self, f: impl FnOnce() -> R) -> R {
        let Some(ref active) = self.inner else {
            return f();
        };
        let (lock, cvar) = &*active.shared;
        if let Ok(mut guard) = lock.lock() {
            guard.paused = true;
            let mut err = io::stderr().lock();
            guard.clear_line(&mut err, false);
        }
        let result = f();
        if let Ok(mut guard) = lock.lock() {
            guard.paused = false;
            cvar.notify_one();
        }
        result
    }

    /// Stop the background spinner thread and erase the status line cleanly.
    pub fn finish(&self) {
        let Some(ref active) = self.inner else {
            return;
        };
        active.stopped.store(true, Ordering::Release);
        let (lock, cvar) = &*active.shared;
        let prev_mode = if let Ok(mut guard) = lock.lock() {
            guard.stopped = true;
            let mut err = io::stderr().lock();
            guard.clear_line(&mut err, true);
            cvar.notify_one();
            guard.prev_console_mode.take()
        } else {
            None
        };
        if let Some(mode) = prev_mode {
            restore_console_mode(mode);
        }
        if let Ok(mut handle_guard) = active.handle.lock() {
            if let Some(handle) = handle_guard.take() {
                let _ = handle.join();
            }
        }
    }

    fn with_state(&self, f: impl FnOnce(&mut ProgressState)) {
        let Some(ref active) = self.inner else {
            return;
        };
        if active.stopped.load(Ordering::Acquire) {
            return;
        }
        let (lock, _) = &*active.shared;
        if let Ok(mut guard) = lock.lock() {
            f(&mut guard.state);
        }
    }
}

impl Drop for ProgressReporter {
    fn drop(&mut self) {
        self.finish();
    }
}

fn should_enable_progress() -> bool {
    if !io::stderr().is_terminal() {
        return false;
    }
    if env::var("TERM")
        .map(|t| t.eq_ignore_ascii_case("dumb"))
        .unwrap_or(false)
    {
        return false;
    }
    true
}

#[cfg(windows)]
fn supports_unicode() -> bool {
    if env::var_os("WT_SESSION").is_some() {
        return true;
    }
    extern "system" {
        fn GetConsoleOutputCP() -> u32;
    }
    // 65001 is CP_UTF8.
    unsafe { GetConsoleOutputCP() == 65001 }
}

#[cfg(not(windows))]
fn supports_unicode() -> bool {
    for var in ["LC_ALL", "LC_CTYPE", "LANG"] {
        if let Ok(val) = env::var(var) {
            if !val.is_empty() {
                let lower = val.to_ascii_lowercase();
                return lower.contains("utf-8") || lower.contains("utf8");
            }
        }
    }
    true
}

#[cfg(windows)]
fn enable_ansi_mode() -> (bool, Option<u32>) {
    const STD_ERROR_HANDLE: u32 = (-12i32) as u32;
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;

    extern "system" {
        fn GetStdHandle(n_std_handle: u32) -> isize;
        fn GetConsoleMode(h_console_handle: isize, lp_mode: *mut u32) -> i32;
        fn SetConsoleMode(h_console_handle: isize, dw_mode: u32) -> i32;
    }

    unsafe {
        let handle = GetStdHandle(STD_ERROR_HANDLE);
        if handle == 0 || handle == -1 {
            return (false, None);
        }
        let mut mode: u32 = 0;
        if GetConsoleMode(handle, &mut mode) == 0 {
            let ansi = env::var_os("WT_SESSION").is_some()
                || env::var("TERM")
                    .map(|t| !t.eq_ignore_ascii_case("dumb"))
                    .unwrap_or(false);
            return (ansi, None);
        }
        if (mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0 {
            return (true, None);
        }
        if SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0 {
            (true, Some(mode))
        } else {
            (false, None)
        }
    }
}

#[cfg(windows)]
fn restore_console_mode(mode: u32) {
    const STD_ERROR_HANDLE: u32 = (-12i32) as u32;

    extern "system" {
        fn GetStdHandle(n_std_handle: u32) -> isize;
        fn SetConsoleMode(h_console_handle: isize, dw_mode: u32) -> i32;
    }

    unsafe {
        let handle = GetStdHandle(STD_ERROR_HANDLE);
        if handle != 0 && handle != -1 {
            SetConsoleMode(handle, mode);
        }
    }
}

#[cfg(not(windows))]
fn enable_ansi_mode() -> (bool, Option<u32>) {
    (true, None)
}

#[cfg(not(windows))]
fn restore_console_mode(_mode: u32) {}

#[cfg(windows)]
fn terminal_width() -> usize {
    const STD_ERROR_HANDLE: u32 = (-12i32) as u32;

    #[repr(C)]
    struct Coord {
        x: i16,
        y: i16,
    }

    #[repr(C)]
    struct SmallRect {
        left: i16,
        top: i16,
        right: i16,
        bottom: i16,
    }

    #[repr(C)]
    struct ConsoleScreenBufferInfo {
        size: Coord,
        cursor_position: Coord,
        attributes: u16,
        window: SmallRect,
        maximum_window_size: Coord,
    }

    extern "system" {
        fn GetStdHandle(n_std_handle: u32) -> isize;
        fn GetConsoleScreenBufferInfo(
            h_console_output: isize,
            lp_console_screen_buffer_info: *mut ConsoleScreenBufferInfo,
        ) -> i32;
    }

    unsafe {
        let handle = GetStdHandle(STD_ERROR_HANDLE);
        if handle == 0 || handle == -1 {
            return DEFAULT_TERM_WIDTH;
        }
        let mut info = std::mem::zeroed::<ConsoleScreenBufferInfo>();
        if GetConsoleScreenBufferInfo(handle, &mut info) != 0 {
            let cols = (info.window.right - info.window.left + 1).max(0) as usize;
            if cols > 0 {
                return cols;
            }
        }
    }
    DEFAULT_TERM_WIDTH
}

#[cfg(unix)]
fn terminal_width() -> usize {
    #[repr(C)]
    struct WinSize {
        ws_row: u16,
        ws_col: u16,
        ws_xpixel: u16,
        ws_ypixel: u16,
    }

    #[cfg(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    ))]
    const TIOCGWINSZ: u64 = 0x4008_7468;

    #[cfg(not(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    )))]
    const TIOCGWINSZ: u64 = 0x5413;

    extern "C" {
        fn ioctl(fd: i32, request: u64, ...) -> i32;
    }

    unsafe {
        let mut ws = std::mem::zeroed::<WinSize>();
        if ioctl(2, TIOCGWINSZ, &mut ws) == 0 && ws.ws_col > 0 {
            return usize::from(ws.ws_col);
        }
    }
    DEFAULT_TERM_WIDTH
}

#[cfg(not(any(windows, unix)))]
fn terminal_width() -> usize {
    DEFAULT_TERM_WIDTH
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_line_should_show_starting_phase_progress() {
        let mut state = ProgressState::new(4, 11, UnitKind::Units);
        state.worker_ready();
        state.worker_ready();

        let line = state.render_line(0, Duration::from_millis(450), 100, true);
        assert_eq!(line, "⠋ Starting workers (2/4 ready) [0.5s]");

        let ascii = state.render_line(1, Duration::from_millis(450), 100, false);
        assert_eq!(ascii, "\\ Starting workers (2/4 ready) [0.5s]");
    }

    #[test]
    fn render_line_should_aggregate_completed_and_live_worker_counts() {
        let mut state = ProgressState::new(4, 11, UnitKind::Units);
        state.worker_start_task("worker-0", "tests/test_meta_labeling.py");
        state.worker_start_task("worker-1", "tests/test_pipeline.py");
        state.worker_update_live(
            "worker-0",
            LiveCounts {
                passed: 5,
                failed: 1,
                errors: 0,
                skipped: 0,
            },
            "tests/test_meta_labeling.py::TestMeta::test_fit",
        );
        state.worker_finish_task(
            "worker-1",
            1,
            LiveCounts {
                passed: 8,
                failed: 0,
                errors: 0,
                skipped: 1,
            },
        );

        let line = state.render_line(2, Duration::from_secs(12), 120, true);
        assert_eq!(
            line,
            "⠹ [1/11] 1 active · 13 passed, 1 failed, 1 skipped · test_meta_labeling.py::TestMeta::test_fit [12.0s]"
        );
    }

    #[test]
    fn render_line_should_truncate_active_target_to_fit_terminal_width() {
        let mut state = ProgressState::new(2, 5, UnitKind::Units);
        state.worker_start_task(
            "worker-0",
            "tests/deep/nested/test_very_long_module_name.py::TestVeryLongClassName::test_extremely_long_function_name",
        );
        state.worker_start_task("worker-1", "tests/test_other.py");

        let line = state.render_line(0, Duration::from_secs(5), 60, true);
        assert!(
            line.chars().count() <= 60,
            "line exceeded budget ({} > 60): {line}",
            line.chars().count()
        );
        assert!(line.ends_with(" [5.0s]"));
        assert!(line.contains('…'));
    }

    #[test]
    fn render_line_should_render_serial_and_finalizing_phases() {
        let mut state = ProgressState::new(2, 4, UnitKind::Shards);
        state.completed_counts = LiveCounts {
            passed: 20,
            failed: 0,
            errors: 0,
            skipped: 0,
        };
        state.enter_serial(2);
        state.worker_start_task("serial", "tests/test_serial.py");
        let serial_line = state.render_line(0, Duration::from_secs(3), 100, false);
        assert_eq!(
            serial_line,
            "- [serial] 2 file(s) | 20 passed | test_serial.py [3.0s]"
        );

        state.enter_finalizing("coverage");
        let fin_line = state.render_line(1, Duration::from_secs(4), 100, false);
        assert_eq!(fin_line, "\\ Finalizing coverage... [4.0s]");
    }

    #[test]
    fn shorten_target_should_strip_directory_prefix_and_keep_nodeid() {
        assert_eq!(
            shorten_target("tests/unit/test_alpha.py::TestA::test_one"),
            "test_alpha.py::TestA::test_one"
        );
        assert_eq!(shorten_target(r"tests\test_beta.py"), "test_beta.py");
        assert_eq!(shorten_target("test_gamma.py"), "test_gamma.py");
    }

    #[test]
    fn render_line_should_respect_narrow_terminal_widths() {
        let mut state = ProgressState::new(2, 5, UnitKind::Units);
        state.worker_start_task("worker-0", "tests/test_very_long_name.py::test_fn");

        let line = state.render_line(0, Duration::from_secs(5), 25, true);
        assert!(
            line.chars().count() <= 25,
            "line exceeded narrow budget ({} > 25): {line}",
            line.chars().count()
        );
    }

    #[test]
    fn build_draw_frame_should_wrap_ansi_updates_and_hide_cursor_once() {
        let mut buf = String::new();
        build_draw_frame(&mut buf, "⠋ [1/2]", 12, true, true);
        assert_eq!(buf, "\x1b[?2026h\x1b[?25l\r⠋ [1/2]\x1b[K\x1b[?2026l");

        build_draw_frame(&mut buf, "⠙ [1/2]", 7, true, false);
        assert_eq!(buf, "\x1b[?2026h\r⠙ [1/2]\x1b[K\x1b[?2026l");
    }

    #[test]
    fn build_clear_frame_should_preserve_or_restore_cursor_appropriately() {
        let mut buf = String::new();
        build_clear_frame(&mut buf, 10, true, false);
        assert_eq!(buf, "\x1b[?2026h\r\x1b[2K\x1b[?2026l");

        build_clear_frame(&mut buf, 10, true, true);
        assert_eq!(buf, "\x1b[?2026h\r\x1b[2K\x1b[?25h\x1b[?2026l");

        build_clear_frame(&mut buf, 0, true, true);
        assert_eq!(buf, "\x1b[?2026h\x1b[?25h\x1b[?2026l");
    }

    #[test]
    fn build_frames_should_omit_ansi_escapes_when_disabled() {
        let mut buf = String::new();
        build_draw_frame(&mut buf, "- [1/2]", 10, false, true);
        assert_eq!(buf, "\r- [1/2]   ");

        build_clear_frame(&mut buf, 5, false, true);
        assert_eq!(buf, "\r     \r");
    }
}
