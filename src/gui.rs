use std::collections::BTreeSet;
use std::env;

use crate::discovery::TestFile;

/// Desktop GUI / input-focus toolkit categories that can conflict when multiple
/// test processes share a live OS display session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GuiToolkit {
    /// Qt bindings and pytest-qt (respects `QT_QPA_PLATFORM=offscreen`).
    Qt,
    /// SDL-based toolkits such as `pygame` (respects `SDL_VIDEODRIVER=dummy`).
    Sdl,
    /// Other desktop GUI or OS-focus automation toolkits (`tkinter`, `wx`, etc.).
    Other,
}

/// Top-level Python modules that create native GUI windows or manipulate OS window focus.
/// Kept strictly sorted in ASCII order for binary search.
const GUI_MODULES: &[(&str, GuiToolkit)] = &[
    ("FreeSimpleGUI", GuiToolkit::Other),
    ("PyQt5", GuiToolkit::Qt),
    ("PyQt6", GuiToolkit::Qt),
    ("PySide2", GuiToolkit::Qt),
    ("PySide6", GuiToolkit::Qt),
    ("PySimpleGUI", GuiToolkit::Other),
    ("_tkinter", GuiToolkit::Other),
    ("customtkinter", GuiToolkit::Other),
    ("dearpygui", GuiToolkit::Other),
    ("easygui", GuiToolkit::Other),
    ("flet", GuiToolkit::Other),
    ("gi", GuiToolkit::Other),
    ("kivy", GuiToolkit::Other),
    ("pyautogui", GuiToolkit::Other),
    ("pygame", GuiToolkit::Sdl),
    ("pyglet", GuiToolkit::Other),
    ("pynput", GuiToolkit::Other),
    ("pytestqt", GuiToolkit::Qt),
    ("pywebview", GuiToolkit::Other),
    ("pywinauto", GuiToolkit::Other),
    ("qtpy", GuiToolkit::Qt),
    ("sv_ttk", GuiToolkit::Other),
    ("tkcalendar", GuiToolkit::Other),
    ("tkhtmlview", GuiToolkit::Other),
    ("tkinter", GuiToolkit::Other),
    ("tksheet", GuiToolkit::Other),
    ("tktooltip", GuiToolkit::Other),
    ("ttkbootstrap", GuiToolkit::Other),
    ("turtle", GuiToolkit::Other),
    ("wx", GuiToolkit::Other),
];

/// Classify a normalized GUI module name (top-level module or dotted GUI submodule such
/// as `PIL.ImageTk`) as a GUI / desktop-focus toolkit, if known.
pub fn classify_gui_module(module: &str) -> Option<GuiToolkit> {
    if module == "PIL.ImageTk" {
        return Some(GuiToolkit::Other);
    }
    GUI_MODULES
        .binary_search_by_key(&module, |&(name, _)| name)
        .ok()
        .map(|idx| GUI_MODULES[idx].1)
}

/// Classify a dotted Python import target (e.g. `tkinter.ttk`, `_tkinter`, `PIL.ImageTk`)
/// and return its canonical GUI label and toolkit category.
pub fn classify_gui_import_target(target: &str) -> Option<(&'static str, GuiToolkit)> {
    if target == "PIL.ImageTk" || target.starts_with("PIL.ImageTk.") {
        return Some(("PIL.ImageTk", GuiToolkit::Other));
    }
    let top = target.split('.').next()?;
    GUI_MODULES
        .binary_search_by_key(&top, |&(name, _)| name)
        .ok()
        .map(|idx| GUI_MODULES[idx])
}

/// Snapshot of display-related environment properties used to decide whether GUI tests
/// can safely run concurrently across separate processes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisplayEnv {
    pub qt_qpa_platform: Option<String>,
    pub sdl_videodriver: Option<String>,
    pub display: Option<String>,
    pub wayland_display: Option<String>,
    pub has_desktop_os: bool,
}

impl DisplayEnv {
    /// Capture display settings from the current process environment.
    pub fn from_process_env() -> Self {
        Self {
            qt_qpa_platform: env::var("QT_QPA_PLATFORM").ok(),
            sdl_videodriver: env::var("SDL_VIDEODRIVER").ok(),
            display: env::var("DISPLAY").ok(),
            wayland_display: env::var("WAYLAND_DISPLAY").ok(),
            has_desktop_os: cfg!(any(windows, target_os = "macos")),
        }
    }

    fn is_live_desktop(&self) -> bool {
        self.has_desktop_os
            || has_non_empty(self.display.as_deref())
            || has_non_empty(self.wayland_display.as_deref())
    }

    /// Returns true if tests using `toolkit` may contend for a live OS display/focus
    /// under this environment configuration.
    pub fn requires_serial(&self, toolkit: GuiToolkit) -> bool {
        match toolkit {
            GuiToolkit::Qt => match non_empty(self.qt_qpa_platform.as_deref()) {
                Some(platform) => !is_headless_qt_platform(platform),
                None => self.is_live_desktop(),
            },
            GuiToolkit::Sdl => match non_empty(self.sdl_videodriver.as_deref()) {
                Some(driver) => !is_headless_sdl_driver(driver),
                None => self.is_live_desktop(),
            },
            GuiToolkit::Other => self.is_live_desktop(),
        }
    }
}

fn non_empty(val: Option<&str>) -> Option<&str> {
    val.map(str::trim).filter(|s| !s.is_empty())
}

fn has_non_empty(val: Option<&str>) -> bool {
    non_empty(val).is_some()
}

fn is_headless_qt_platform(raw: &str) -> bool {
    let primary = raw
        .split([';', ':'])
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    matches!(
        primary.as_str(),
        "offscreen" | "minimal" | "minimalegl" | "eglfs" | "linuxfb" | "vnc"
    )
}

fn is_headless_sdl_driver(raw: &str) -> bool {
    let primary = raw.trim().to_ascii_lowercase();
    matches!(primary.as_str(), "dummy" | "offscreen")
}

/// Summary of test files automatically moved to the serial lane to avoid live-display
/// window-focus conflicts.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct GuiGuardSummary {
    pub serialized_files: usize,
    pub detected_modules: BTreeSet<String>,
    pub qt_detected: bool,
    pub sdl_detected: bool,
}

impl GuiGuardSummary {
    /// Format a concise, actionable notice for users when GUI tests were auto-serialized.
    pub fn format_notice(&self) -> Option<String> {
        if self.serialized_files == 0 {
            return None;
        }
        let modules: Vec<&str> = self.detected_modules.iter().map(String::as_str).collect();
        let mut hints = Vec::new();
        if self.qt_detected {
            hints.push("QT_QPA_PLATFORM=offscreen");
        }
        if self.sdl_detected {
            hints.push("SDL_VIDEODRIVER=dummy");
        }
        let hint_suffix = if hints.is_empty() {
            String::new()
        } else {
            format!("; set {} for parallel runs", hints.join(" and "))
        };
        Some(format!(
            "fast-pytest: grouped {} GUI test file(s) ({}) into a single lane on live display to avoid window-focus conflicts{hint_suffix}",
            self.serialized_files,
            modules.join(", ")
        ))
    }
}

/// Automatically mark GUI test files as serial (and non-splittable) when running against
/// a live display so parallel shards do not steal OS window focus from each other.
///
/// Files already marked serial via `@pytest.mark.serial` or `--serial-pattern` are left
/// untouched and excluded from the summary notice.
pub fn apply_live_display_gui_guard(tests: &mut [TestFile], env: &DisplayEnv) -> GuiGuardSummary {
    let mut summary = GuiGuardSummary::default();

    for test in tests {
        if test.is_serial || test.is_gui_serial || test.gui_imports.is_empty() {
            continue;
        }

        let mut matched_live = false;
        for module in &test.gui_imports {
            let Some(toolkit) = classify_gui_module(module) else {
                continue;
            };
            if env.requires_serial(toolkit) {
                matched_live = true;
                summary.detected_modules.insert(module.clone());
                match toolkit {
                    GuiToolkit::Qt => summary.qt_detected = true,
                    GuiToolkit::Sdl => summary.sdl_detected = true,
                    GuiToolkit::Other => {}
                }
            }
        }

        if matched_live {
            test.is_gui_serial = true;
            test.split_safe = false;
            summary.serialized_files += 1;
        }
    }

    summary
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_display_env(
        qt_qpa_platform: Option<&str>,
        sdl_videodriver: Option<&str>,
        display: Option<&str>,
        wayland_display: Option<&str>,
        has_desktop_os: bool,
    ) -> DisplayEnv {
        DisplayEnv {
            qt_qpa_platform: qt_qpa_platform.map(String::from),
            sdl_videodriver: sdl_videodriver.map(String::from),
            display: display.map(String::from),
            wayland_display: wayland_display.map(String::from),
            has_desktop_os,
        }
    }

    fn make_test_file(key: &str, gui_imports: &[&str], is_serial: bool) -> TestFile {
        TestFile {
            key: key.to_string(),
            affinity_imports: BTreeSet::new(),
            gui_imports: gui_imports.iter().map(|s| s.to_string()).collect(),
            is_gui_serial: false,
            conftest_dir: String::new(),
            is_serial,
            test_nodes: BTreeSet::new(),
            fixture_groups: Vec::new(),
            split_safe: !is_serial,
            parametrize_range_hint: 0,
            cold_cost_hint_ms: 0,
        }
    }

    #[test]
    fn gui_modules_table_should_be_strictly_sorted_in_ascii_order() {
        for pair in GUI_MODULES.windows(2) {
            assert!(
                pair[0].0 < pair[1].0,
                "GUI_MODULES out of ASCII order: {:?} >= {:?}",
                pair[0].0,
                pair[1].0
            );
        }
        assert_eq!(classify_gui_module("PySide6"), Some(GuiToolkit::Qt));
        assert_eq!(classify_gui_module("gi"), Some(GuiToolkit::Other));
        assert_eq!(classify_gui_module("pytestqt"), Some(GuiToolkit::Qt));
        assert_eq!(classify_gui_module("pygame"), Some(GuiToolkit::Sdl));
        assert_eq!(classify_gui_module("tkinter"), Some(GuiToolkit::Other));
        assert_eq!(classify_gui_module("_tkinter"), Some(GuiToolkit::Other));
        assert_eq!(classify_gui_module("PIL.ImageTk"), Some(GuiToolkit::Other));
        assert_eq!(classify_gui_module("tkcalendar"), Some(GuiToolkit::Other));
        assert_eq!(classify_gui_module("pywebview"), Some(GuiToolkit::Other));
        assert_eq!(classify_gui_module("PIL"), None);
        assert_eq!(classify_gui_module("pandas"), None);
        assert_eq!(
            classify_gui_import_target("PIL.ImageTk.PhotoImage"),
            Some(("PIL.ImageTk", GuiToolkit::Other))
        );
        assert_eq!(classify_gui_import_target("PIL.Image"), None);
        assert_eq!(
            classify_gui_import_target("_tkinter"),
            Some(("_tkinter", GuiToolkit::Other))
        );
    }

    #[test]
    fn display_env_should_allow_headless_qt_and_sdl_backends() {
        let offscreen_qt = make_display_env(Some("offscreen"), None, Some(":0"), None, true);
        assert!(!offscreen_qt.requires_serial(GuiToolkit::Qt));
        assert!(offscreen_qt.requires_serial(GuiToolkit::Sdl));
        assert!(offscreen_qt.requires_serial(GuiToolkit::Other));

        let minimal_qt = make_display_env(Some("minimal;xcb"), None, None, None, true);
        assert!(!minimal_qt.requires_serial(GuiToolkit::Qt));

        let dummy_sdl = make_display_env(None, Some("dummy"), Some(":0"), None, true);
        assert!(dummy_sdl.requires_serial(GuiToolkit::Qt));
        assert!(!dummy_sdl.requires_serial(GuiToolkit::Sdl));

        let explicit_live_qt = make_display_env(Some("xcb"), None, None, None, false);
        assert!(explicit_live_qt.requires_serial(GuiToolkit::Qt));
        assert!(!explicit_live_qt.requires_serial(GuiToolkit::Other));

        let headless_linux = make_display_env(None, None, None, None, false);
        assert!(!headless_linux.requires_serial(GuiToolkit::Qt));
        assert!(!headless_linux.requires_serial(GuiToolkit::Sdl));
        assert!(!headless_linux.requires_serial(GuiToolkit::Other));

        let desktop_os = make_display_env(None, None, None, None, true);
        assert!(desktop_os.requires_serial(GuiToolkit::Qt));
        assert!(desktop_os.requires_serial(GuiToolkit::Sdl));
        assert!(desktop_os.requires_serial(GuiToolkit::Other));
    }

    #[test]
    fn apply_live_display_gui_guard_should_serialize_gui_files_and_report_hints() {
        let env = make_display_env(None, None, None, None, true);
        let mut tests = vec![
            make_test_file("tests/test_unit.py", &[], false),
            make_test_file("tests/test_ui.py", &["PySide6", "pytestqt"], false),
            make_test_file("tests/test_already_serial.py", &["tkinter"], true),
        ];

        let summary = apply_live_display_gui_guard(&mut tests, &env);
        assert!(!tests[0].is_serial);
        assert!(!tests[0].is_gui_serial);
        assert!(tests[0].split_safe);
        assert!(!tests[1].is_serial);
        assert!(tests[1].is_gui_serial);
        assert!(!tests[1].split_safe);
        assert!(tests[2].is_serial);
        assert!(!tests[2].is_gui_serial);
        assert_eq!(summary.serialized_files, 1);
        assert_eq!(
            summary.format_notice().as_deref(),
            Some(
                "fast-pytest: grouped 1 GUI test file(s) (PySide6, pytestqt) into a single lane on live display to avoid window-focus conflicts; set QT_QPA_PLATFORM=offscreen for parallel runs"
            )
        );
    }

    #[test]
    fn apply_live_display_gui_guard_should_keep_qt_parallel_when_offscreen() {
        let env = make_display_env(Some("offscreen"), None, None, None, true);
        let mut tests = vec![make_test_file("tests/test_ui.py", &["PySide6"], false)];

        let summary = apply_live_display_gui_guard(&mut tests, &env);
        assert!(!tests[0].is_serial);
        assert!(!tests[0].is_gui_serial);
        assert!(tests[0].split_safe);
        assert_eq!(summary.serialized_files, 0);
        assert!(summary.format_notice().is_none());
    }

    #[test]
    fn format_notice_should_include_sdl_and_omit_hint_for_other_toolkits() {
        let env = make_display_env(None, None, None, None, true);
        let mut tests = vec![make_test_file("tests/test_game.py", &["pygame"], false)];
        let sdl_summary = apply_live_display_gui_guard(&mut tests, &env);
        assert_eq!(
            sdl_summary.format_notice().as_deref(),
            Some(
                "fast-pytest: grouped 1 GUI test file(s) (pygame) into a single lane on live display to avoid window-focus conflicts; set SDL_VIDEODRIVER=dummy for parallel runs"
            )
        );

        let mut tk_tests = vec![make_test_file("tests/test_tk.py", &["tkinter"], false)];
        let tk_summary = apply_live_display_gui_guard(&mut tk_tests, &env);
        assert_eq!(
            tk_summary.format_notice().as_deref(),
            Some(
                "fast-pytest: grouped 1 GUI test file(s) (tkinter) into a single lane on live display to avoid window-focus conflicts"
            )
        );
    }
}
