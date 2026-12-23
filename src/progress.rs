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
        if matches!(self.phase, Phase::Starting { .. }) {
            self.phase = Phase::Running;
        }
        self.active_workers.remove(worker_id);
        self.completed_units = (self.completed_units + units_done).min(self.total_units);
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
        let suffix_len = display_width(&suffix);
        let prefix_len = display_width(&line);

        if let Some(targets) = active_summary {
            let sep_len = display_width(sep);
            let remaining = width_budget.saturating_sub(prefix_len + sep_len + suffix_len);
            if remaining >= 8 {
                line.push_str(sep);
                line.push_str(&truncate_to_width(&targets, remaining, ellipsis));
            }
        }

        let max_before_suffix = width_budget.saturating_sub(suffix_len);
        if display_width(&line) > max_before_suffix {
            line = truncate_to_width(&line, max_before_suffix, ellipsis);
        }
        line.push_str(&suffix);
        if display_width(&line) > width_budget {
            line = truncate_to_width(&line, width_budget, ellipsis);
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

/// Strip ANSI escape sequences (CSI/OSC/DCS and simple ESC pairs) and control characters
/// from untrusted node IDs before rendering them into the terminal status line.
fn sanitize_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            match chars.next() {
                Some('[') => {
                    // CSI: parameter/intermediate bytes followed by a final byte 0x40..=0x7E.
                    for next in chars.by_ref() {
                        if ('\x40'..='\x7e').contains(&next) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    // OSC: terminated by BEL or ST (ESC \).
                    for next in chars.by_ref() {
                        if next == '\x07' {
                            break;
                        }
                        if next == '\x1b' {
                            if chars.peek() == Some(&'\\') {
                                chars.next();
                            }
                            break;
                        }
                    }
                }
                Some('P' | 'X' | '^' | '_') => {
                    // DCS/SOS/PM/APC string: terminated by ST (ESC \).
                    for next in chars.by_ref() {
                        if next == '\x1b' {
                            if chars.peek() == Some(&'\\') {
                                chars.next();
                            }
                            break;
                        }
                    }
                }
                Some(_) | None => {}
            }
            continue;
        }
        if matches!(c, '\t' | '\n' | '\r') {
            out.push(' ');
            continue;
        }
        if c.is_control() {
            continue;
        }
        out.push(c);
    }
    out
}

/// Approximate terminal column width of a single Unicode scalar value.
///
/// Zero-width for control/combining/format characters, double-width for East Asian
/// wide/fullwidth characters and emoji, and single-width otherwise.
fn char_width(c: char) -> usize {
    let cp = c as u32;
    if cp < 0x20 || (0x7f..0xa0).contains(&cp) {
        return 0;
    }
    if is_zero_width(cp) {
        return 0;
    }
    if is_wide(cp) {
        2
    } else {
        1
    }
}

fn is_zero_width(cp: u32) -> bool {
    matches!(
        cp,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0711
            | 0x0730..=0x074A
            | 0x07A6..=0x07B0
            | 0x07EB..=0x07F3
            | 0x0816..=0x082D
            | 0x0859..=0x085B
            | 0x08D3..=0x0902
            | 0x093A..=0x093C
            | 0x0941..=0x0948
            | 0x094D
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x0981..=0x0983
            | 0x09BC
            | 0x09BE..=0x09C4
            | 0x09C7..=0x09C8
            | 0x09CB..=0x09CD
            | 0x09D7
            | 0x09E2..=0x09E3
            | 0x0A01..=0x0A03
            | 0x0A3C
            | 0x0A3E..=0x0A42
            | 0x0A47..=0x0A48
            | 0x0A4B..=0x0A4D
            | 0x0A51
            | 0x0A70..=0x0A71
            | 0x0A75
            | 0x0A81..=0x0A83
            | 0x0ABC
            | 0x0ABE..=0x0AC5
            | 0x0AC7..=0x0AC9
            | 0x0ACB..=0x0ACD
            | 0x0AE2..=0x0AE3
            | 0x0B01..=0x0B03
            | 0x0B3C
            | 0x0B3E..=0x0B44
            | 0x0B47..=0x0B48
            | 0x0B4B..=0x0B4D
            | 0x0B56..=0x0B57
            | 0x0B62..=0x0B63
            | 0x0B82
            | 0x0BBE..=0x0BC2
            | 0x0BC6..=0x0BC8
            | 0x0BCA..=0x0BCD
            | 0x0BD7
            | 0x0C00..=0x0C04
            | 0x0C3E..=0x0C44
            | 0x0C46..=0x0C48
            | 0x0C4A..=0x0C4D
            | 0x0C55..=0x0C56
            | 0x0C62..=0x0C63
            | 0x0C81..=0x0C83
            | 0x0CBC
            | 0x0CBE..=0x0CC4
            | 0x0CC6..=0x0CC8
            | 0x0CCA..=0x0CCD
            | 0x0CD5..=0x0CD6
            | 0x0CE2..=0x0CE3
            | 0x0D00..=0x0D03
            | 0x0D3B..=0x0D3C
            | 0x0D3E..=0x0D44
            | 0x0D46..=0x0D48
            | 0x0D4A..=0x0D4D
            | 0x0D57
            | 0x0D62..=0x0D63
            | 0x0D81..=0x0D83
            | 0x0DCA
            | 0x0DCF..=0x0DD4
            | 0x0DD6
            | 0x0DD8..=0x0DDF
            | 0x0DF2..=0x0DF3
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x0EB1
            | 0x0EB4..=0x0EB9
            | 0x0EBB..=0x0EBC
            | 0x0EC8..=0x0ECD
            | 0x0F18..=0x0F19
            | 0x0F35
            | 0x0F37
            | 0x0F39
            | 0x0F71..=0x0F7E
            | 0x0F80..=0x0F84
            | 0x0F86..=0x0F87
            | 0x0F8D..=0x0F97
            | 0x0F99..=0x0FBC
            | 0x0FC6
            | 0x102D..=0x1030
            | 0x1032..=0x1037
            | 0x1039..=0x103A
            | 0x103D..=0x103E
            | 0x1058..=0x1059
            | 0x105E..=0x1060
            | 0x1071..=0x1074
            | 0x1082
            | 0x1085..=0x1086
            | 0x108D
            | 0x109D
            | 0x1160..=0x11FF
            | 0x135D..=0x135F
            | 0x1712..=0x1714
            | 0x1732..=0x1734
            | 0x1752..=0x1753
            | 0x1772..=0x1773
            | 0x17B4..=0x17B5
            | 0x17B7..=0x17BD
            | 0x17C6
            | 0x17C9..=0x17D3
            | 0x17DD
            | 0x180B..=0x180E
            | 0x1885..=0x1886
            | 0x18A9
            | 0x1920..=0x1922
            | 0x1927..=0x1928
            | 0x1932
            | 0x1939..=0x193B
            | 0x1A17..=0x1A18
            | 0x1A1B
            | 0x1A56
            | 0x1A58..=0x1A5E
            | 0x1A60
            | 0x1A62
            | 0x1A65..=0x1A6C
            | 0x1A73..=0x1A7C
            | 0x1A7F
            | 0x1AB0..=0x1AFF
            | 0x1B00..=0x1B03
            | 0x1B34
            | 0x1B36..=0x1B3A
            | 0x1B3C
            | 0x1B42
            | 0x1B6B..=0x1B73
            | 0x1B80..=0x1B81
            | 0x1BA2..=0x1BA5
            | 0x1BA8..=0x1BA9
            | 0x1BAB..=0x1BAD
            | 0x1BE6
            | 0x1BE8..=0x1BE9
            | 0x1BED
            | 0x1BEF..=0x1BF1
            | 0x1C2C..=0x1C33
            | 0x1C36..=0x1C37
            | 0x1CD0..=0x1CD2
            | 0x1CD4..=0x1CE0
            | 0x1CE2..=0x1CE8
            | 0x1CED
            | 0x1CF4
            | 0x1CF8..=0x1CF9
            | 0x1DC0..=0x1DFF
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x2064
            | 0x2066..=0x206F
            | 0x20D0..=0x20FF
            | 0x2CEF..=0x2CF1
            | 0x2D7F
            | 0x2DE0..=0x2DFF
            | 0x302A..=0x302D
            | 0x3099..=0x309A
            | 0xA66F..=0xA672
            | 0xA674..=0xA67D
            | 0xA69E..=0xA69F
            | 0xA6F0..=0xA6F1
            | 0xA802
            | 0xA806
            | 0xA80B
            | 0xA825..=0xA826
            | 0xA8C4..=0xA8C5
            | 0xA8E0..=0xA8F1
            | 0xA926..=0xA92D
            | 0xA947..=0xA951
            | 0xA980..=0xA982
            | 0xA9B3
            | 0xA9B6..=0xA9B9
            | 0xA9BC..=0xA9BD
            | 0xA9E5
            | 0xAA29..=0xAA2E
            | 0xAA31..=0xAA32
            | 0xAA35..=0xAA36
            | 0xAA43
            | 0xAA4C
            | 0xAA7C
            | 0xAAB0
            | 0xAAB2..=0xAAB4
            | 0xAAB7..=0xAAB8
            | 0xAABE..=0xAABF
            | 0xAAC1
            | 0xAAEC..=0xAAED
            | 0xAAF6
            | 0xABE5
            | 0xABE8
            | 0xABED
            | 0xFB1E
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
            | 0xFEFF
            | 0xFFF9..=0xFFFB
            | 0x1D167..=0x1D169
            | 0x1D17B..=0x1D182
            | 0x1D185..=0x1D18B
            | 0x1D1AA..=0x1D1AD
            | 0x1D242..=0x1D244
            | 0xE0100..=0xE01EF
    )
}

fn is_wide(cp: u32) -> bool {
    matches!(
        cp,
        0x1100..=0x115F
            | 0x2329..=0x232A
            | 0x2E80..=0x303E
            | 0x3041..=0x33FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xA000..=0xA4CF
            | 0xA960..=0xA97F
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE19
            | 0xFE30..=0xFE6F
            | 0xFF00..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x1B000..=0x1B2FF
            | 0x1F004
            | 0x1F0CF
            | 0x1F18E
            | 0x1F191..=0x1F19A
            | 0x1F200..=0x1F251
            | 0x1F300..=0x1F64F
            | 0x1F680..=0x1F6FF
            | 0x1F900..=0x1F9FF
            | 0x1FA70..=0x1FAFF
            | 0x20000..=0x3FFFD
    )
}

fn display_width(s: &str) -> usize {
    s.chars().map(char_width).sum()
}

/// Strip leading directory components from a pytest target/nodeid so the filename and
/// test function name stay visible in compact single-line status output.
fn shorten_target(raw: &str) -> String {
    let cleaned = sanitize_text(raw);
    let trimmed = cleaned.trim();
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

fn take_display_width(s: &str, max_width: usize) -> String {
    let mut out = String::new();
    let mut used = 0;
    for c in s.chars() {
        let w = char_width(c);
        if used + w > max_width {
            break;
        }
        out.push(c);
        used += w;
    }
    out
}

fn truncate_to_width(s: &str, max_width: usize, ellipsis: &str) -> String {
    if display_width(s) <= max_width {
        return s.to_string();
    }
    let ell_width = display_width(ellipsis);
    if max_width <= ell_width {
        return take_display_width(ellipsis, max_width);
    }
    let mut out = take_display_width(s, max_width - ell_width);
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
        let new_len = display_width(line);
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
        self.last_rendered_len = display_width(&line);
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

    #[test]
    fn worker_finish_task_should_clamp_completed_units_to_total() {
        let mut state = ProgressState::new(2, 5, UnitKind::Units);
        state.worker_finish_task("worker-0", 7, LiveCounts::default());
        assert_eq!(state.completed_units, 5);

        let line = state.render_line(0, Duration::from_secs(1), 100, false);
        assert!(line.contains("[5/5]"), "line should clamp to total: {line}");
        assert!(
            !line.contains("[7/5]"),
            "line must never exceed total: {line}"
        );
    }

    #[test]
    fn display_width_and_truncate_should_handle_wide_and_combining_chars() {
        assert_eq!(char_width('a'), 1);
        assert_eq!(char_width('中'), 2);
        assert_eq!(char_width('😀'), 2);
        assert_eq!(char_width('\u{0301}'), 0);
        assert_eq!(display_width("a中e\u{0301}"), 4);

        let truncated = truncate_to_width("中文测试中文", 7, "…");
        assert!(display_width(&truncated) <= 7, "too wide: {truncated:?}");
        assert!(truncated.ends_with('…'));
        assert_eq!(truncated, "中文测…");

        let narrow = truncate_to_width("中文", 3, "...");
        assert!(display_width(&narrow) <= 3, "too wide: {narrow:?}");
    }

    #[test]
    fn render_line_should_fit_display_width_with_wide_targets() {
        let mut state = ProgressState::new(2, 5, UnitKind::Units);
        state.worker_start_task(
            "worker-0",
            "tests/测试模块.py::测试类::test_很长的函数名称😀",
        );
        let line = state.render_line(0, Duration::from_secs(5), 40, true);
        assert!(
            display_width(&line) <= 40,
            "line exceeded display width ({} > 40): {line}",
            display_width(&line)
        );
    }

    #[test]
    fn shorten_target_should_strip_ansi_escapes_and_control_characters() {
        let raw = "\x1b[31mtests/test_a.py\x1b[0m::test_\x07one\r\n";
        let cleaned = shorten_target(raw);
        assert_eq!(cleaned, "test_a.py::test_one");
        assert!(!cleaned.chars().any(|c| c.is_control()), "{cleaned:?}");

        let osc = "\x1b]8;;https://example.test\x07tests/test_b.py\x1b]8;;\x07::test_b";
        assert_eq!(shorten_target(osc), "test_b.py::test_b");

        let mut state = ProgressState::new(2, 5, UnitKind::Units);
        state.worker_start_task("worker-0", raw);
        let line = state.render_line(0, Duration::from_secs(1), 100, false);
        assert!(!line.contains('\x1b'), "escape leaked into line: {line:?}");
        assert!(
            !line.chars().any(|c| c.is_control()),
            "control leaked: {line:?}"
        );
    }
}
