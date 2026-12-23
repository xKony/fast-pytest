//! Platform-specific terminal capability detection, ANSI console mode setup, and width queries.

use std::env;
use std::io::{self, IsTerminal};

const DEFAULT_TERM_WIDTH: usize = 100;

pub(super) fn should_enable_progress() -> bool {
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
pub(super) fn supports_unicode() -> bool {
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
pub(super) fn supports_unicode() -> bool {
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
pub(super) fn enable_ansi_mode() -> (bool, Option<u32>) {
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
pub(super) fn restore_console_mode(mode: u32) {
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
pub(super) fn enable_ansi_mode() -> (bool, Option<u32>) {
    (true, None)
}

#[cfg(not(windows))]
pub(super) fn restore_console_mode(_mode: u32) {}

#[cfg(windows)]
pub(super) fn terminal_width() -> usize {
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
pub(super) fn terminal_width() -> usize {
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
pub(super) fn terminal_width() -> usize {
    DEFAULT_TERM_WIDTH
}
