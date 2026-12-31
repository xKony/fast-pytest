use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::Ordering;
use std::time::Instant;

use crate::cache::{parse_junit_durations, target_file_key, CollectionSample};
use crate::discovery::available_cores;
use crate::json::push_json_string;
use crate::process::{append_output, run_child_cancellable};
use crate::progress::LiveCounts;
use crate::reports::{parse_pytest_summary_counts, TestCounts};
use crate::worker::{
    apply_explicit_files_env, apply_thread_pool_caps, parse_timing_payload_json,
    record_filtered_durations,
};

use super::{
    config_has_user_junitxml, config_has_user_junitxml_with_extra, exit_code_has_complete_timings,
    RunContext, RunOutcome, ShardResult,
};

/// Conservative command-line length budget so invocations stay safely below Windows'
/// 8,191-char `.bat`/`.cmd` wrapper limit and 32,767-char `CreateProcessW` limit.
#[cfg(windows)]
pub(crate) const MAX_CMDLINE_LEN: usize = 7_000;
#[cfg(not(windows))]
pub(crate) const MAX_CMDLINE_LEN: usize = 100_000;

/// Split `items` into contiguous chunks so each process invocation stays within `max_cmdline_len`.
pub(crate) fn chunk_for_cmdline<T>(
    items: &[T],
    base_len: usize,
    max_cmdline_len: usize,
    item_len: impl Fn(&T) -> usize,
) -> Vec<&[T]> {
    if items.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    let mut current_len = base_len;

    for (idx, item) in items.iter().enumerate() {
        // Account for space separator and potential quoting around the argument.
        let arg_cost = item_len(item) + 3;
        if idx > start && current_len + arg_cost > max_cmdline_len {
            chunks.push(&items[start..idx]);
            start = idx;
            current_len = base_len + arg_cost;
        } else {
            current_len += arg_cost;
        }
    }
    chunks.push(&items[start..]);
    chunks
}

pub(super) fn run_shard_process(
    label: String,
    shard_id: &str,
    shard_count: usize,
    files: &[String],
    junit_path: &Path,
    ctx: &RunContext<'_>,
) -> Result<ShardResult, String> {
    let config = ctx.config;
    let static_plugin = ctx.static_plugin.as_ref();
    let has_user_junit = match static_plugin {
        Some(plugin) => {
            config_has_user_junitxml_with_extra(config, &plugin.python_cmd.extra_pytest_args)
        }
        None => config_has_user_junitxml(config),
    };
    let inject_junit = if static_plugin.is_some() {
        config.junit_output.is_some() && !has_user_junit
    } else {
        (config.record_timings || config.junit_output.is_some()) && !has_user_junit
    };
    let summary_base_path = ctx.temp_dir.join(format!("summary-{shard_id}.json"));

    let base_len = if let Some(plugin) = static_plugin {
        plugin.python_cmd.program.as_os_str().len()
            + plugin
                .python_cmd
                .prefix_args
                .iter()
                .map(|a| a.len() + 3)
                .sum::<usize>()
            + plugin.script_path.as_os_str().len()
            + 3
            + 12 // "--oneshot"
            + summary_base_path.as_os_str().len()
            + 16 // room for "-chunk-N"
            + if config.record_timings { 0 } else { 15 } // "--no-timings"
            + 5 // "--"
            + plugin
                .python_cmd
                .extra_pytest_args
                .iter()
                .map(|a| a.len() + 3)
                .sum::<usize>()
    } else {
        config.pytest_cmd.program.as_os_str().len()
            + config
                .pytest_cmd
                .args
                .iter()
                .map(|a| a.len() + 3)
                .sum::<usize>()
    } + config.extra_args.iter().map(|a| a.len() + 3).sum::<usize>()
        + if inject_junit {
            junit_path.as_os_str().len() + 24
        } else {
            0
        };

    let chunks = if static_plugin.is_some() {
        // Static `--oneshot` workers read targets from a JSON `--args-file`, avoiding
        // MAX_CMDLINE_LEN chunking so every shard runs in a single Python/pytest process (#196).
        if files.is_empty() {
            Vec::new()
        } else {
            vec![files]
        }
    } else {
        chunk_for_cmdline(files, base_len, ctx.max_cmdline_len, String::len)
    };
    let multi_chunk = chunks.len() > 1;

    let start = Instant::now();
    let mut outcomes = Vec::with_capacity(chunks.len());
    let mut combined_stdout = String::new();
    let mut combined_stderr = String::new();
    let mut total_counts = TestCounts::default();
    let mut file_durations = BTreeMap::new();
    let mut test_durations = BTreeMap::new();
    let mut param_durations = BTreeMap::new();
    let mut invalidated_param_bases = BTreeSet::new();
    let mut startup_overheads = Vec::new();
    let mut collection_samples = Vec::new();
    let mut junit_xmls = Vec::new();
    let mut coverage_files = Vec::new();
    let mut aborted = false;
    let mut has_collection_error = false;
    let mut has_incomplete_chunk = false;

    for (chunk_idx, chunk_files) in chunks.into_iter().enumerate() {
        if ctx.cancel.load(Ordering::SeqCst) {
            return Err("interrupted by signal".to_string());
        }
        if ctx.abort.load(Ordering::SeqCst) {
            aborted = true;
            break;
        }

        let chunk_junit_path = if multi_chunk {
            let stem = junit_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("junit");
            junit_path.with_file_name(format!("{stem}-chunk-{chunk_idx}.xml"))
        } else {
            junit_path.to_path_buf()
        };
        let chunk_summary_path = static_plugin.map(|_| {
            if multi_chunk {
                ctx.temp_dir
                    .join(format!("summary-{shard_id}-chunk-{chunk_idx}.json"))
            } else {
                summary_base_path.clone()
            }
        });

        let mut args_file_path: Option<std::path::PathBuf> = None;
        let (mut cmd, spawn_program) =
            if let (Some(plugin), Some(ref summary_path)) = (static_plugin, &chunk_summary_path) {
                let mut pytest_args = Vec::with_capacity(
                    plugin.python_cmd.extra_pytest_args.len()
                        + config.extra_args.len()
                        + chunk_files.len()
                        + usize::from(inject_junit),
                );
                pytest_args.extend(plugin.python_cmd.extra_pytest_args.iter().cloned());
                if inject_junit {
                    pytest_args.push(format!("--junitxml={}", chunk_junit_path.display()));
                }
                pytest_args.extend(config.extra_args.iter().cloned());
                pytest_args.extend(chunk_files.iter().cloned());
                let args_path = ctx
                    .temp_dir
                    .join(format!("args-{shard_id}-{chunk_idx}.json"));
                write_args_file(&args_path, &pytest_args)?;
                let mut cmd = Command::new(&plugin.python_cmd.program);
                cmd.args(&plugin.python_cmd.prefix_args);
                cmd.arg(plugin.script_path);
                cmd.arg("--oneshot");
                cmd.arg(summary_path);
                if !config.record_timings {
                    cmd.arg("--no-timings");
                }
                cmd.arg("--args-file");
                cmd.arg(&args_path);
                args_file_path = Some(args_path);
                apply_explicit_files_env(&mut cmd, &config.explicit_files);
                if let Some(guards_path) = ctx.param_guards_path {
                    cmd.env("FAST_PYTEST_PARAM_GUARDS", guards_path);
                }
                (cmd, plugin.python_cmd.program.as_path())
            } else {
                let mut cmd = Command::new(&config.pytest_cmd.program);
                cmd.args(&config.pytest_cmd.args);
                if inject_junit {
                    cmd.arg(format!("--junitxml={}", chunk_junit_path.display()));
                }
                cmd.args(&config.extra_args);
                cmd.args(chunk_files);
                (cmd, config.pytest_cmd.program.as_path())
            };

        cmd.current_dir(&config.root);
        cmd.env("PYTEST_SHARD_ID", shard_id);
        cmd.env("PYTEST_SHARD_COUNT", shard_count.to_string());
        cmd.env("PYTHONUTF8", "1");
        apply_thread_pool_caps(
            &mut cmd,
            shard_count,
            available_cores(),
            config.threads_per_worker,
        );
        if let Some(addopts) = &config.pytest_addopts_env {
            cmd.env("PYTEST_ADDOPTS", addopts);
        }

        if config.coverage.is_some() {
            let cov_file = ctx
                .temp_dir
                .join(format!("coverage-{shard_id}-{chunk_idx}"));
            cmd.env("COVERAGE_FILE", &cov_file);
            coverage_files.push(cov_file);
        }

        if let Some(p) = ctx.progress {
            let task_label = match chunk_files {
                [] => label.clone(),
                [only] => only.clone(),
                [first, rest @ ..] => format!("{first} (+{} more)", rest.len()),
            };
            p.worker_start_task(&label, &task_label);
        }

        let chunk_start = Instant::now();
        let child_res =
            run_child_cancellable(&mut cmd, &label, spawn_program, ctx.cancel, ctx.abort);
        if let Some(ref args_path) = args_file_path {
            let _ = fs::remove_file(args_path);
        }
        let Some((status, stdout_bytes, stderr_bytes)) = child_res? else {
            aborted = true;
            break;
        };
        let chunk_elapsed = chunk_start.elapsed().as_secs_f64();

        let exit_code = status.code().unwrap_or(1);
        let chunk_outcome = RunOutcome::from_pytest_exit(exit_code);
        let chunk_collection_error = exit_code == 2;
        if chunk_collection_error {
            has_collection_error = true;
        }
        let chunk_complete = exit_code_has_complete_timings(exit_code, config.fail_fast);
        if !chunk_complete {
            has_incomplete_chunk = true;
        }
        outcomes.push(chunk_outcome);

        let chunk_stdout = String::from_utf8_lossy(&stdout_bytes);
        append_output(&mut combined_stdout, &chunk_stdout);
        append_output(
            &mut combined_stderr,
            &String::from_utf8_lossy(&stderr_bytes),
        );

        let timing_payload = chunk_summary_path.as_deref().and_then(|summary_path| {
            let text = fs::read_to_string(summary_path).ok()?;
            let _ = fs::remove_file(summary_path);
            parse_timing_payload_json(&text)
        });

        let mut used_plugin_timings = false;
        if let Some(payload) = timing_payload {
            let has_plugin_counts = payload.counts.is_some();
            if let Some(counts) = payload.counts {
                total_counts.merge(&counts);
            } else {
                total_counts.merge(&parse_pytest_summary_counts(&chunk_stdout));
            }
            used_plugin_timings = true;
            invalidated_param_bases.extend(payload.invalidated_param_bases);
            if config.record_timings && chunk_complete && chunk_outcome != RunOutcome::NoTests {
                let mut chunk_files_dur = BTreeMap::new();
                let mut chunk_tests_dur = BTreeMap::new();
                let mut chunk_params_dur = BTreeMap::new();
                record_filtered_durations(
                    chunk_files,
                    payload.file_durations,
                    payload.test_durations,
                    payload.param_durations,
                    &mut chunk_files_dur,
                    &mut chunk_tests_dur,
                    &mut chunk_params_dur,
                );
                if !chunk_files_dur.is_empty() {
                    let testcase_sum: f64 = chunk_files_dur.values().sum();
                    startup_overheads.push((chunk_elapsed - testcase_sum).max(0.0));
                    for (k, v) in chunk_files_dur {
                        *file_durations.entry(k).or_insert(0.0) += v;
                    }
                    for (k, v) in chunk_tests_dur {
                        *test_durations.entry(k).or_insert(0.0) += v;
                    }
                    for (k, v) in chunk_params_dur {
                        *param_durations.entry(k).or_insert(0.0) += v;
                    }
                }
                if has_plugin_counts {
                    let chunk_imports: Option<Vec<String>> = if shard_id == "serial" {
                        // Only emit when all serial files ran in one invocation so the
                        // aggregated union matches the measured collection step.
                        ctx.serial_affinity_imports
                            .filter(|_| !multi_chunk)
                            .map(<[String]>::to_vec)
                    } else {
                        ctx.affinity_by_file.and_then(|affinity_map| {
                            (!chunk_files.is_empty()
                                && chunk_files
                                    .iter()
                                    .all(|t| affinity_map.contains_key(target_file_key(t))))
                            .then(|| {
                                let mut imports: Vec<String> = Vec::new();
                                for t in chunk_files {
                                    if let Some(&imps) = affinity_map.get(target_file_key(t)) {
                                        imports.extend(imps.iter().cloned());
                                    }
                                }
                                imports.sort_unstable();
                                imports.dedup();
                                imports
                            })
                        })
                    };
                    if let Some(imports) = chunk_imports {
                        collection_samples.push(CollectionSample {
                            imports,
                            secs: payload.collection_secs,
                        });
                    }
                }
            }
        } else {
            total_counts.merge(&parse_pytest_summary_counts(&chunk_stdout));
        }

        if inject_junit {
            if let Ok(xml) = fs::read_to_string(&chunk_junit_path) {
                if !used_plugin_timings
                    && config.record_timings
                    && chunk_complete
                    && chunk_outcome != RunOutcome::NoTests
                {
                    let parsed = parse_junit_durations(&xml, chunk_files);
                    if !parsed.file_durations.is_empty() {
                        let testcase_sum: f64 = parsed.file_durations.values().sum();
                        startup_overheads.push((chunk_elapsed - testcase_sum).max(0.0));
                        for (k, v) in parsed.file_durations {
                            *file_durations.entry(k).or_insert(0.0) += v;
                        }
                        for (k, v) in parsed.test_durations {
                            *test_durations.entry(k).or_insert(0.0) += v;
                        }
                    }
                }
                if config.junit_output.is_some() {
                    junit_xmls.push(xml);
                }
            }
        }

        if super::should_abort_for_outcome(
            chunk_outcome,
            chunk_collection_error,
            config.fail_fast,
            config.continue_on_collection_errors,
        ) {
            ctx.abort.store(true, Ordering::SeqCst);
            break;
        }
    }

    let elapsed = start.elapsed();
    let outcome = RunOutcome::aggregate(&outcomes);
    if let Some(p) = ctx.progress {
        let units_done = usize::from(shard_id != "serial" && !aborted);
        p.worker_finish_task(
            &label,
            units_done,
            LiveCounts::from_test_counts(&total_counts),
        );
    }
    let incomplete_timings = aborted || has_incomplete_chunk;
    if incomplete_timings {
        file_durations.clear();
        test_durations.clear();
        param_durations.clear();
        startup_overheads.clear();
        collection_samples.clear();
    }

    Ok(ShardResult {
        label,
        outcome,
        elapsed,
        stdout: combined_stdout,
        stderr: combined_stderr,
        counts: total_counts,
        aborted,
        collection_error: has_collection_error,
        incomplete_timings,
        file_durations,
        test_durations,
        param_durations,
        invalidated_param_bases,
        worker_startups: Vec::new(),
        startup_overheads,
        collection_samples,
        junit_xmls,
        coverage_files,
    })
}

fn write_args_file(path: &Path, args: &[String]) -> Result<(), String> {
    let mut json = String::from("[");
    for (i, arg) in args.iter().enumerate() {
        if arg.contains('\0') {
            return Err("invalid pytest argument containing NUL byte".to_string());
        }
        if i > 0 {
            json.push(',');
        }
        push_json_string(&mut json, arg);
    }
    json.push(']');
    fs::write(path, json).map_err(|e| format!("failed to write shard args file: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Split `files` into contiguous chunks so each process invocation stays within `max_cmdline_len`.
    fn chunk_files_for_cmdline(
        files: &[String],
        base_len: usize,
        max_cmdline_len: usize,
    ) -> Vec<&[String]> {
        chunk_for_cmdline(files, base_len, max_cmdline_len, String::len)
    }

    #[test]
    fn chunk_files_for_cmdline_should_split_long_lists_within_budget() {
        let files: Vec<String> = (0..10)
            .map(|i| format!("tests/subdir/test_module_{i:02}.py"))
            .collect();
        // Each file is ~31 chars + 3 = 34 chars; base_len 20 + 2 files = 88 <= 100, 3 files = 122 > 100.
        let chunks = chunk_files_for_cmdline(&files, 20, 100);
        assert_eq!(chunks.len(), 5);
        assert!(chunks.iter().all(|c| c.len() == 2));
        assert_eq!(chunks.into_iter().flat_map(|c| c.iter()).count(), 10);
    }
}
