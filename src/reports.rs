mod counts;
mod coverage_cli;
mod coverage_config;
mod coverage_finalize;
mod junit;

pub use counts::{parse_pytest_summary_counts, TestCounts};
pub use coverage_config::{extract_coverage_config_sources, CoverageConfig};
pub use coverage_finalize::finalize_coverage;
pub use junit::{extract_junitxml_arg, extract_junitxml_sources, write_merged_junit_xml};
pub(crate) use junit::{find_tag_end, for_each_xml_attr};

/// Embedded Python runner that combines shard coverage files, renders all requested
/// `--cov-report` outputs, and enforces `--cov-fail-under` inside a single Python process.
const COVERAGE_FINALIZE_SCRIPT: &str = include_str!("coverage_finalize.py");
