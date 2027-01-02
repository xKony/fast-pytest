use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use crate::json::{push_json_string, FlatJsonParser};
use crate::process::ManagedChild;
use crate::progress::{LiveCounts, ProgressReporter};
use crate::reports::TestCounts;

pub(super) enum ProtocolRead {
    Line(String),
    Aborted,
    Eof,
}

pub(super) enum WorkerChild {
    Direct(ManagedChild),
    Pooled(std::net::TcpStream),
}

impl WorkerChild {
    pub(super) fn kill_and_wait(&mut self) {
        match self {
            Self::Direct(child) => child.kill_and_wait(),
            Self::Pooled(stream) => {
                let _ = stream.shutdown(std::net::Shutdown::Both);
            }
        }
    }

    pub(super) fn wait(&mut self) {
        match self {
            Self::Direct(child) => {
                let _ = child.wait();
            }
            Self::Pooled(stream) => {
                let _ = stream.shutdown(std::net::Shutdown::Both);
            }
        }
    }
}

pub(super) fn recv_done_line(
    rx: &mpsc::Receiver<std::io::Result<String>>,
    child: &mut WorkerChild,
    label: &str,
    cancel: &AtomicBool,
    abort: &AtomicBool,
    progress: Option<&ProgressReporter>,
) -> Result<ProtocolRead, String> {
    loop {
        match recv_protocol_line(rx, child, label, cancel, abort)? {
            ProtocolRead::Line(line) => {
                if let Some((counts, nodeid)) = parse_prog_line(&line) {
                    if let Some(p) = progress {
                        p.worker_update_live(label, counts, nodeid);
                    }
                    continue;
                }
                return Ok(ProtocolRead::Line(line));
            }
            other => return Ok(other),
        }
    }
}

fn parse_prog_line(line: &str) -> Option<(LiveCounts, &str)> {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    let rest = trimmed.strip_prefix("PROG ")?;
    let (p_tok, rest) = split_next_token(rest);
    let (f_tok, rest) = split_next_token(rest);
    let (e_tok, rest) = split_next_token(rest);
    let (s_tok, nodeid) = split_next_token(rest);
    let counts = LiveCounts {
        passed: p_tok.parse().ok()?,
        failed: f_tok.parse().ok()?,
        errors: e_tok.parse().ok()?,
        skipped: s_tok.parse().ok()?,
    };
    Some((counts, nodeid.trim()))
}

pub(super) fn recv_protocol_line(
    rx: &mpsc::Receiver<std::io::Result<String>>,
    child: &mut WorkerChild,
    label: &str,
    cancel: &AtomicBool,
    abort: &AtomicBool,
) -> Result<ProtocolRead, String> {
    loop {
        if cancel.load(Ordering::SeqCst) {
            child.kill_and_wait();
            return Err("interrupted by signal".to_string());
        }
        if abort.load(Ordering::SeqCst) {
            child.kill_and_wait();
            return Ok(ProtocolRead::Aborted);
        }
        match rx.recv_timeout(Duration::from_millis(25)) {
            Ok(Ok(line)) => return Ok(ProtocolRead::Line(line)),
            Ok(Err(e)) => {
                child.kill_and_wait();
                return Err(format!("I/O error reading from {label}: {e}"));
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(ProtocolRead::Eof),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
}

pub(super) fn format_batch_label(targets: &[String]) -> String {
    match targets {
        [] => String::new(),
        [only] => only.clone(),
        [first, rest @ ..] => format!("{first} (+{} more)", rest.len()),
    }
}

pub(super) fn format_stderr_suffix(stderr: &str) -> String {
    let trimmed = stderr.trim();
    if trimmed.is_empty() {
        String::new()
    } else {
        format!("\n{trimmed}")
    }
}

/// Parsed JSON summary produced by `_TimingPlugin.to_payload()`.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct TimingPayload {
    pub collection_secs: f64,
    pub counts: Option<TestCounts>,
    pub file_durations: BTreeMap<String, f64>,
    pub mod_collect_durations: BTreeMap<String, f64>,
    pub test_durations: BTreeMap<String, f64>,
    pub param_durations: BTreeMap<String, f64>,
    pub invalidated_param_bases: BTreeSet<String>,
    pub stream_ended: bool,
    pub worker_error: bool,
}

fn normalize_worker_newlines(content: String) -> String {
    if !content.contains("\r\n") {
        return content;
    }
    content.replace("\r\r\n", "\n").replace("\r\n", "\n")
}

pub(super) fn read_worker_output(path: &Path, known_bytes: Option<u64>) -> Option<String> {
    if known_bytes == Some(0) {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    let decoded = match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
    };
    Some(normalize_worker_newlines(decoded))
}

/// Parsed response from a persistent worker's `DONE` protocol line.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct DonePayload {
    pub(super) exit_code: i32,
    pub(super) elapsed_secs: f64,
    pub(super) out_bytes: Option<u64>,
    pub(super) err_bytes: Option<u64>,
    pub(super) collection_secs: f64,
    pub(super) counts: Option<TestCounts>,
    pub(super) file_durations: BTreeMap<String, f64>,
    pub(super) mod_collect_durations: BTreeMap<String, f64>,
    pub(super) test_durations: BTreeMap<String, f64>,
    pub(super) param_durations: BTreeMap<String, f64>,
    pub(super) invalidated_param_bases: BTreeSet<String>,
    pub(super) stream_ended: bool,
    pub(super) worker_error: bool,
}

fn split_next_token(s: &str) -> (&str, &str) {
    match s.find(char::is_whitespace) {
        Some(idx) => (&s[..idx], s[idx..].trim_start()),
        None => (s, ""),
    }
}

pub(super) fn parse_done_line(line: &str) -> Option<DonePayload> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("DONE ")?.trim_start();
    let (code_str, after_code) = split_next_token(rest);
    let exit_code = code_str.parse::<i32>().ok()?;

    let (elapsed_str, after_elapsed) = split_next_token(after_code);
    let elapsed_secs = elapsed_str
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0);

    // Optional `<out_bytes> <err_bytes>` tokens precede the JSON timing payload.
    // Negative byte counts represent unknown size (fallback to reading the file).
    let (out_bytes, err_bytes, json_str) =
        if after_elapsed.is_empty() || after_elapsed.starts_with('{') {
            (None, None, after_elapsed)
        } else {
            let (out_tok, after_out) = split_next_token(after_elapsed);
            let (err_tok, after_err) = split_next_token(after_out);
            let parse_opt_size = |tok: &str| -> Option<Option<u64>> {
                let signed = tok.parse::<i64>().ok()?;
                Some((signed >= 0).then_some(signed as u64))
            };
            if let (Some(ob), Some(eb)) = (parse_opt_size(out_tok), parse_opt_size(err_tok)) {
                (ob, eb, after_err)
            } else {
                (None, None, after_elapsed)
            }
        };

    let timing = (!json_str.is_empty())
        .then(|| parse_timing_payload_json(json_str))
        .flatten()
        .unwrap_or_default();

    Some(DonePayload {
        exit_code,
        elapsed_secs,
        out_bytes,
        err_bytes,
        collection_secs: timing.collection_secs,
        counts: timing.counts,
        file_durations: timing.file_durations,
        mod_collect_durations: timing.mod_collect_durations,
        test_durations: timing.test_durations,
        param_durations: timing.param_durations,
        invalidated_param_bases: timing.invalidated_param_bases,
        stream_ended: timing.stream_ended,
        worker_error: timing.worker_error,
    })
}

pub(crate) fn parse_timing_payload_json(json: &str) -> Option<TimingPayload> {
    let mut parser = FlatJsonParser::new(json);
    parser.skip_ws();
    if parser.bump_byte()? != b'{' {
        return None;
    }

    let mut out = TimingPayload::default();
    loop {
        parser.skip_ws();
        match parser.peek() {
            Some(b'}') => {
                parser.bump_byte();
                return Some(out);
            }
            Some(b'"') => {}
            _ => return None,
        }
        let field = parser.parse_string()?;
        parser.skip_ws();
        if parser.bump_byte()? != b':' {
            return None;
        }
        parser.skip_ws();

        match field.as_str() {
            "c" => {
                out.counts = Some(parse_counts_object(&mut parser)?);
            }
            "f" => {
                out.file_durations = parser.parse_f64_map()?;
            }
            "mc" => {
                out.mod_collect_durations = parser.parse_f64_map()?;
            }
            "t" => {
                out.test_durations = parser.parse_f64_map()?;
            }
            "p" => {
                out.param_durations = parser.parse_f64_map()?;
            }
            "pi" => {
                out.invalidated_param_bases = parser.parse_string_array()?.into_iter().collect();
            }
            "collect" => {
                if let Ok(secs) = parser.parse_number_token().parse::<f64>() {
                    if secs.is_finite() && secs >= 0.0 {
                        out.collection_secs = secs;
                    }
                }
            }
            "se" => {
                out.stream_ended = parser.parse_number_token() == "1";
            }
            "werr" => {
                out.worker_error = parser.parse_number_token() == "1";
            }
            _ => return None,
        }

        parser.skip_ws();
        match parser.bump_byte() {
            Some(b',') => continue,
            Some(b'}') => return Some(out),
            _ => return None,
        }
    }
}

fn parse_counts_object(parser: &mut FlatJsonParser<'_>) -> Option<TestCounts> {
    parser.skip_ws();
    if parser.bump_byte()? != b'{' {
        return None;
    }
    let mut counts = TestCounts::default();
    loop {
        parser.skip_ws();
        match parser.peek() {
            Some(b'}') => {
                parser.bump_byte();
                return Some(counts);
            }
            Some(b'"') => {}
            _ => return None,
        }
        let key = parser.parse_string()?;
        parser.skip_ws();
        if parser.bump_byte()? != b':' {
            return None;
        }
        parser.skip_ws();
        let val = parser.parse_number_token().parse::<usize>().ok()?;
        match key.as_str() {
            "passed" => counts.passed = val,
            "failed" => counts.failed = val,
            "errors" => counts.errors = val,
            "skipped" => counts.skipped = val,
            "xfailed" => counts.xfailed = val,
            "xpassed" => counts.xpassed = val,
            "deselected" => counts.deselected = val,
            "rerun" => counts.rerun = val,
            "subtests_passed" => counts.subtests_passed = val,
            _ => {}
        }
        parser.skip_ws();
        match parser.bump_byte() {
            Some(b',') => continue,
            Some(b'}') => return Some(counts),
            _ => return None,
        }
    }
}

/// Parsed response from a persistent streaming worker's `SESSION_DONE` protocol line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SessionDonePayload {
    pub(super) exit_code: i32,
    pub(super) out_bytes: Option<u64>,
    pub(super) err_bytes: Option<u64>,
}

pub(super) fn parse_session_done_line(line: &str) -> Option<SessionDonePayload> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("SESSION_DONE ")?.trim_start();
    let (code_str, after_code) = split_next_token(rest);
    let exit_code = code_str.parse::<i32>().ok()?;
    let (out_bytes, err_bytes) = if after_code.is_empty() {
        (None, None)
    } else {
        let (out_tok, after_out) = split_next_token(after_code);
        let (err_tok, _) = split_next_token(after_out);
        let parse_opt_size = |tok: &str| -> Option<Option<u64>> {
            let signed = tok.parse::<i64>().ok()?;
            Some((signed >= 0).then_some(signed as u64))
        };
        match (parse_opt_size(out_tok), parse_opt_size(err_tok)) {
            (Some(ob), Some(eb)) => (ob, eb),
            _ => (None, None),
        }
    };
    Some(SessionDonePayload {
        exit_code,
        out_bytes,
        err_bytes,
    })
}

pub(super) fn encode_run_request(
    args: &[String],
    out_path: &Path,
    err_path: &Path,
    cov_file: Option<&Path>,
    record_timings: bool,
    env_overrides: &[(&str, &str)],
    sync_env: bool,
) -> String {
    encode_cmd_request(
        "run",
        args,
        out_path,
        err_path,
        cov_file,
        record_timings,
        env_overrides,
        sync_env,
    )
}

pub(super) fn encode_stream_start_request(
    args: &[String],
    out_path: &Path,
    err_path: &Path,
    cov_file: Option<&Path>,
    record_timings: bool,
    env_overrides: &[(&str, &str)],
    sync_env: bool,
) -> String {
    encode_cmd_request(
        "stream_start",
        args,
        out_path,
        err_path,
        cov_file,
        record_timings,
        env_overrides,
        sync_env,
    )
}

pub(super) fn encode_run_batch_request(
    args: &[String],
    out_path: &Path,
    err_path: &Path,
    record_timings: bool,
    env_overrides: &[(&str, &str)],
) -> String {
    encode_cmd_request(
        "run_batch",
        args,
        out_path,
        err_path,
        None,
        record_timings,
        env_overrides,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_cmd_request(
    cmd: &str,
    args: &[String],
    out_path: &Path,
    err_path: &Path,
    cov_file: Option<&Path>,
    record_timings: bool,
    env_overrides: &[(&str, &str)],
    sync_env: bool,
) -> String {
    let mut json = String::from(r#"{"cmd":"#);
    push_json_string(&mut json, cmd);
    json.push_str(r#","args":["#);
    for (i, arg) in args.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        push_json_string(&mut json, arg);
    }
    json.push_str(r#"],"out_path":"#);
    push_json_string(&mut json, &out_path.to_string_lossy());
    json.push_str(r#","err_path":"#);
    push_json_string(&mut json, &err_path.to_string_lossy());
    if let Some(cov) = cov_file {
        json.push_str(r#","cov_file":"#);
        push_json_string(&mut json, &cov.to_string_lossy());
    }
    if !record_timings {
        json.push_str(r#","record_timings":false"#);
    }
    if sync_env {
        json.push_str(r#","sync_env":true"#);
    }
    if !env_overrides.is_empty() {
        json.push_str(r#","env":{"#);
        for (i, (k, v)) in env_overrides.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            push_json_string(&mut json, k);
            json.push(':');
            push_json_string(&mut json, v);
        }
        json.push('}');
    }
    json.push('}');
    json
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_run_request_should_escape_windows_paths_and_quotes() {
        let req = encode_run_request(
            &["-k".into(), r#"foo"bar"#.into()],
            Path::new(r"C:\tmp\out.txt"),
            Path::new(r"C:\tmp\err.txt"),
            Some(Path::new(r"C:\tmp\.cov")),
            true,
            &[],
            false,
        );
        assert!(req.contains(r#""cmd":"run""#));
        assert!(req.contains(r#"foo\"bar"#));
        assert!(req.contains(r#"C:\\tmp\\out.txt"#));
        assert!(req.contains(r#""cov_file":"C:\\tmp\\.cov""#));
        assert!(!req.contains("record_timings"));
        assert!(!req.contains("sync_env"));
        assert!(!req.contains(r#""env":"#));

        let req_sync = encode_run_request(
            &[],
            Path::new("out.txt"),
            Path::new("err.txt"),
            None,
            true,
            &[("FOO", "bar")],
            true,
        );
        assert!(req_sync.contains(r#""sync_env":true"#));
        assert!(req_sync.contains(r#""env":{"FOO":"bar"}"#));

        let req_no_timings = encode_run_request(
            &[],
            Path::new("out.txt"),
            Path::new("err.txt"),
            None,
            false,
            &[("PYTEST_SHARD_ID", "serial"), ("PYTEST_SHARD_COUNT", "1")],
            false,
        );
        assert!(req_no_timings.contains(r#""record_timings":false"#));
        assert!(req_no_timings
            .contains(r#""env":{"PYTEST_SHARD_ID":"serial","PYTEST_SHARD_COUNT":"1"}"#));
    }

    #[test]
    fn parse_done_line_should_extract_exit_code_and_json_payload() {
        let plain = parse_done_line("DONE 0 0.123456\n").expect("plain DONE");
        assert_eq!(plain.exit_code, 0);
        assert!((plain.elapsed_secs - 0.123456).abs() < 1e-6);
        assert!(plain.counts.is_none());

        assert_eq!(
            parse_done_line("DONE 5 0.010000").map(|d| d.exit_code),
            Some(5)
        );
        assert_eq!(parse_done_line("DONE 1 1.5").map(|d| d.exit_code), Some(1));
        assert!(parse_done_line("READY\n").is_none());
        assert!(parse_done_line("DONE abc 0.1").is_none());

        let with_json = parse_done_line(
            r#"DONE 0 0.500000 {"c":{"passed":3,"failed":1,"errors":0,"skipped":2,"xfailed":1,"xpassed":0,"deselected":4,"rerun":1,"subtests_passed":12},"f":{"tests/a.py":0.25},"t":{"tests/a.py::test_one":0.15,"tests/a.py::test_two":0.10},"collect":0.08}"#,
        )
        .expect("DONE with json");
        assert_eq!(with_json.exit_code, 0);
        assert!((with_json.collection_secs - 0.08).abs() < 1e-6);
        assert_eq!(
            with_json.counts,
            Some(TestCounts {
                passed: 3,
                failed: 1,
                errors: 0,
                skipped: 2,
                xfailed: 1,
                xpassed: 0,
                deselected: 4,
                rerun: 1,
                subtests_passed: 12,
            })
        );
        assert_eq!(with_json.file_durations.get("tests/a.py"), Some(&0.25));
        assert_eq!(
            with_json.test_durations.get("tests/a.py::test_one"),
            Some(&0.15)
        );
    }

    #[test]
    fn parse_done_line_should_parse_optional_byte_counts_and_skip_zero_byte_reads() {
        let with_sizes = parse_done_line(r#"DONE 0 0.250000 0 128 {"collect":0.05}"#)
            .expect("DONE with byte counts and json");
        assert_eq!(with_sizes.out_bytes, Some(0));
        assert_eq!(with_sizes.err_bytes, Some(128));
        assert!((with_sizes.collection_secs - 0.05).abs() < 1e-6);

        let unknown_size = parse_done_line("DONE 0 0.100000 -1 0\n").expect("DONE with -1 size");
        assert_eq!(unknown_size.out_bytes, None);
        assert_eq!(unknown_size.err_bytes, Some(0));

        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let nonempty = tmp.path().join("out.txt");
        fs::write(&nonempty, "hello").expect("write out.txt");
        assert_eq!(read_worker_output(&nonempty, Some(0)), None);
        assert_eq!(
            read_worker_output(&nonempty, Some(5)).as_deref(),
            Some("hello")
        );
        assert_eq!(
            read_worker_output(&nonempty, None).as_deref(),
            Some("hello")
        );

        let crlf_file = tmp.path().join("crlf.txt");
        fs::write(&crlf_file, "line1\r\r\nline2\r\nline3\n").expect("write crlf.txt");
        assert_eq!(
            read_worker_output(&crlf_file, None).as_deref(),
            Some("line1\nline2\nline3\n")
        );

        let non_utf8_file = tmp.path().join("non_utf8.txt");
        fs::write(&non_utf8_file, b"BEFORE\xff\xfeAFTER\r\nLINE2\n").expect("write non_utf8.txt");
        assert_eq!(
            read_worker_output(&non_utf8_file, Some(22)).as_deref(),
            Some("BEFORE\u{FFFD}\u{FFFD}AFTER\nLINE2\n")
        );
    }

    #[test]
    fn parse_prog_line_should_extract_live_counts_and_nodeid() {
        let (counts, nodeid) =
            parse_prog_line("PROG 12 1 0 2 tests/test_meta.py::TestMeta::test_fit\n")
                .expect("valid PROG line");
        assert_eq!(
            counts,
            LiveCounts {
                passed: 12,
                failed: 1,
                errors: 0,
                skipped: 2,
            }
        );
        assert_eq!(nodeid, "tests/test_meta.py::TestMeta::test_fit");

        let (counts_no_node, empty_node) = parse_prog_line("PROG 3 0 0 0\r\n").expect("no nodeid");
        assert_eq!(counts_no_node.passed, 3);
        assert_eq!(empty_node, "");

        assert!(parse_prog_line("DONE 0 0.5\n").is_none());
        assert!(parse_prog_line("PROG bad 0 0 0 x\n").is_none());
    }

    #[test]
    fn parse_done_line_should_parse_stream_ended_and_worker_error_flags() {
        let fatal_no_counts = parse_done_line(r#"DONE 1 0.120000 0 64 {"se":1,"werr":1}"#)
            .expect("DONE with se and werr");
        assert_eq!(fatal_no_counts.exit_code, 1);
        assert!(fatal_no_counts.counts.is_none());
        assert!(fatal_no_counts.stream_ended);
        assert!(fatal_no_counts.worker_error);

        let mid_stream_err = parse_done_line(
            r#"DONE 1 0.250000 0 64 {"c":{"passed":1,"failed":0,"errors":0,"skipped":0,"xfailed":0,"xpassed":0,"deselected":0,"rerun":0,"subtests_passed":0},"f":{},"t":{},"collect":0.01,"werr":1}"#,
        )
        .expect("DONE with counts and werr");
        assert!(mid_stream_err.counts.is_some());
        assert!(!mid_stream_err.stream_ended);
        assert!(mid_stream_err.worker_error);
    }
}
