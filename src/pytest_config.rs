mod cli;
mod fast_pytest;
mod parsers;

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

pub use cli::{extract_cli_ini_override, PytestOverrides};
pub(crate) use cli::{join_ini_args, scan_pytest_short_flags, split_ini_args};
pub use fast_pytest::load_fast_pytest_config_with_source;
use parsers::{
    ini_has_section, parse_ini_pytest_config, parse_pyproject_pytest_config_with_status,
    parse_pytest_toml_config,
};

/// Pytest's default `norecursedirs` patterns (from `_pytest.python`).
pub const DEFAULT_NORECURSEDIRS: &[&str] = &[
    "*.egg",
    ".*",
    "_darcs",
    "build",
    "CVS",
    "dist",
    "node_modules",
    "venv",
    "{arch}",
];

/// Pytest's default `python_files` patterns (from `_pytest.python`).
pub const DEFAULT_PYTHON_FILES: &[&str] = &["test_*.py", "*_test.py"];

/// Pytest configuration values read from pytest's standard config files.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PytestConfig {
    pub testpaths: Vec<String>,
    /// `None` when unset (so pytest defaults apply); `Some(list)` when explicitly configured.
    pub norecursedirs: Option<Vec<String>>,
    /// `None` when unset (so pytest defaults apply); `Some(list)` when explicitly configured.
    pub python_files: Option<Vec<String>>,
    pub cache_dir: Option<String>,
    /// Configured `addopts` from the selected pytest config file, in order.
    pub addopts: Vec<String>,
}

impl PytestConfig {
    pub fn is_empty(&self) -> bool {
        self.testpaths.is_empty()
            && self.norecursedirs.is_none()
            && self.python_files.is_none()
            && self.cache_dir.is_none()
            && self.addopts.is_empty()
    }

    /// Return the effective `norecursedirs` patterns, using pytest defaults when unset.
    pub fn effective_norecursedirs(&self) -> Vec<String> {
        match &self.norecursedirs {
            Some(configured) => configured.clone(),
            None => DEFAULT_NORECURSEDIRS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        }
    }

    /// Return the effective `python_files` patterns, using pytest defaults when unset.
    pub fn effective_python_files(&self) -> Vec<String> {
        match &self.python_files {
            Some(configured) => configured.clone(),
            None => DEFAULT_PYTHON_FILES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        }
    }

    fn set_list(&mut self, key: ConfigKey, values: Vec<String>) {
        match key {
            ConfigKey::Testpaths => self.testpaths = values,
            ConfigKey::Norecursedirs => self.norecursedirs = Some(values),
            ConfigKey::PythonFiles => self.python_files = Some(values),
            ConfigKey::Addopts => self.addopts = values,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfigKey {
    Testpaths,
    Norecursedirs,
    PythonFiles,
    Addopts,
}

impl ConfigKey {
    fn parse(raw: &str) -> Option<Self> {
        match raw {
            "testpaths" => Some(Self::Testpaths),
            "norecursedirs" => Some(Self::Norecursedirs),
            "python_files" => Some(Self::PythonFiles),
            "addopts" => Some(Self::Addopts),
            _ => None,
        }
    }
}

enum ConfigFormat {
    Pyproject,
    PytestToml,
    CustomToml,
    /// A dedicated pytest INI file (always selected when present).
    DedicatedIni(&'static str),
    /// A generic INI file selected only when the pytest section exists.
    Ini(&'static str),
}

const CONFIG_SOURCES: &[(&str, ConfigFormat)] = &[
    ("pytest.toml", ConfigFormat::PytestToml),
    (".pytest.toml", ConfigFormat::PytestToml),
    ("pytest.ini", ConfigFormat::DedicatedIni("pytest")),
    (".pytest.ini", ConfigFormat::DedicatedIni("pytest")),
    ("pyproject.toml", ConfigFormat::Pyproject),
    ("tox.ini", ConfigFormat::Ini("pytest")),
    ("setup.cfg", ConfigFormat::Ini("tool:pytest")),
];

fn parse_config_for_format(text: &str, format: &ConfigFormat) -> Option<PytestConfig> {
    match format {
        ConfigFormat::Pyproject => {
            let (cfg, loaded) = parse_pyproject_pytest_config_with_status(text);
            loaded.then_some(cfg)
        }
        ConfigFormat::PytestToml => Some(parse_pytest_toml_config(text)),
        ConfigFormat::CustomToml => {
            let (cfg, loaded) = parse_pyproject_pytest_config_with_status(text);
            if loaded {
                Some(cfg)
            } else {
                Some(parse_pytest_toml_config(text))
            }
        }
        ConfigFormat::DedicatedIni(section) => Some(parse_ini_pytest_config(text, section)),
        ConfigFormat::Ini(section) => {
            ini_has_section(text, section).then(|| parse_ini_pytest_config(text, section))
        }
    }
}

fn format_for_explicit_config(config_file: &str) -> Option<ConfigFormat> {
    let path = Path::new(config_file);
    let name = path.file_name()?.to_str()?;
    match name {
        "pytest.toml" | ".pytest.toml" => return Some(ConfigFormat::PytestToml),
        "pytest.ini" | ".pytest.ini" => return Some(ConfigFormat::DedicatedIni("pytest")),
        "pyproject.toml" => return Some(ConfigFormat::Pyproject),
        "tox.ini" => return Some(ConfigFormat::Ini("pytest")),
        "setup.cfg" => return Some(ConfigFormat::Ini("tool:pytest")),
        _ => {}
    }
    match path.extension().and_then(|ext| ext.to_str()) {
        Some("ini") => Some(ConfigFormat::Ini("pytest")),
        Some("cfg") => Some(ConfigFormat::Ini("tool:pytest")),
        Some("toml") => Some(ConfigFormat::CustomToml),
        _ => None,
    }
}

/// Read pytest config and apply forwarded CLI overrides (`-c`, `-o`/`--override-ini`).
pub fn load_pytest_config_with_overrides(
    root: &Path,
    cached_pyproject: Option<&str>,
    overrides: &PytestOverrides,
) -> PytestConfig {
    load_pytest_config_with_overrides_and_source(root, cached_pyproject, overrides).0
}

/// Like [`load_pytest_config_with_overrides`], also returning the selected config file.
///
/// The returned path is the explicit `-c`/`--config-file` value when given, otherwise the
/// root-level pytest config filename selected from [`CONFIG_SOURCES`], or `None` when no
/// root config file applies.
pub fn load_pytest_config_with_overrides_and_source(
    root: &Path,
    cached_pyproject: Option<&str>,
    overrides: &PytestOverrides,
) -> (PytestConfig, Option<String>) {
    let mut source = None;
    let mut cfg = if let Some(config_file) = &overrides.config_file {
        source = Some(config_file.clone());
        let path = Path::new(config_file);
        let full = if path.is_absolute() {
            path.to_path_buf()
        } else {
            root.join(path)
        };
        format_for_explicit_config(config_file)
            .and_then(|format| {
                fs::read_to_string(&full)
                    .ok()
                    .and_then(|text| parse_config_for_format(&text, &format))
            })
            .unwrap_or_default()
    } else {
        let mut selected = PytestConfig::default();
        for (filename, format) in CONFIG_SOURCES {
            let owned_text;
            let text = match format {
                ConfigFormat::Pyproject => match cached_pyproject {
                    Some(cached) => cached,
                    None => match fs::read_to_string(root.join(filename)) {
                        Ok(t) => {
                            owned_text = t;
                            &owned_text
                        }
                        Err(_) => continue,
                    },
                },
                _ => match fs::read_to_string(root.join(filename)) {
                    Ok(t) => {
                        owned_text = t;
                        &owned_text
                    }
                    Err(_) => continue,
                },
            };
            if let Some(cfg) = parse_config_for_format(text, format) {
                selected = cfg;
                source = Some((*filename).to_string());
                break;
            }
        }
        selected
    };
    overrides.apply(&mut cfg);
    (cfg, source)
}

/// Returns true if pytest would discover a config file (or fallback `setup.py` root) for
/// explicit target files that differs from `root`'s own config selection.
///
/// When `root` has no pytest config, bare `pytest` from `root` roots there, while passing
/// explicit files such as `tests/test_a.py` makes pytest walk up from each target and can
/// pick a nested config (e.g. `tests/pytest.ini`), an ancestor config, or an ancestor
/// `pyproject.toml`/`setup.py` fallback root.
pub fn explicit_targets_would_discover_foreign_config<'a>(
    root: &Path,
    targets: impl IntoIterator<Item = &'a str>,
) -> bool {
    if root
        .ancestors()
        .skip(1)
        .any(directory_triggers_pytest_root_discovery)
    {
        return true;
    }
    let mut checked: HashSet<PathBuf> = HashSet::new();
    for target in targets {
        let path = target.split("::").next().unwrap_or(target);
        let rel = Path::new(path);
        let rel = if rel.is_absolute() {
            match rel.strip_prefix(root) {
                Ok(p) => p,
                Err(_) => continue,
            }
        } else {
            rel
        };
        let Some(parent) = rel.parent() else {
            continue;
        };
        let mut current = root.to_path_buf();
        for component in parent.components() {
            current.push(component);
            if current == root || !checked.insert(current.clone()) {
                continue;
            }
            if directory_triggers_pytest_root_discovery(&current) {
                return true;
            }
        }
    }
    false
}

fn directory_triggers_pytest_root_discovery(dir: &Path) -> bool {
    // pytest records any `pyproject.toml` (even without a `[tool.pytest]` section) as
    // its fallback rootdir/config source, and falls back to directories containing
    // `setup.py` when no config file is found.
    if dir.join("setup.py").is_file() || dir.join("pyproject.toml").is_file() {
        return true;
    }
    CONFIG_SOURCES.iter().any(|(filename, format)| {
        fs::read_to_string(dir.join(filename))
            .ok()
            .is_some_and(|text| parse_config_for_format(&text, format).is_some())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_pytest_config_should_use_first_existing_config_in_pytest9_precedence() {
        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let root = tmp.path();

        // Higher-precedence pytest.ini with only unparsed keys must still win.
        fs::write(root.join("pytest.ini"), "[pytest]\naddopts = -q\n").unwrap();
        fs::write(
            root.join("pyproject.toml"),
            "[tool.pytest.ini_options]\ntestpaths = [\"tests\"]\n",
        )
        .unwrap();
        let cfg = load_pytest_config_with_overrides(root, None, &PytestOverrides::default());
        assert!(cfg.testpaths.is_empty());

        // pytest.toml outranks pytest.ini.
        fs::write(
            root.join("pytest.toml"),
            "[pytest]\ntestpaths = [\"from_toml\"]\n",
        )
        .unwrap();
        let cfg = load_pytest_config_with_overrides(root, None, &PytestOverrides::default());
        assert_eq!(cfg.testpaths, vec!["from_toml"]);

        // Forwarded -c and -o overrides apply on top of the selected file.
        let overrides = PytestOverrides::from_cli_args(&[
            "-c".to_string(),
            "pyproject.toml".to_string(),
            "-o".to_string(),
            "testpaths=cli_dir".to_string(),
        ]);
        let cfg = load_pytest_config_with_overrides(root, None, &overrides);
        assert_eq!(cfg.testpaths, vec!["cli_dir"]);
    }

    #[test]
    fn explicit_targets_would_discover_foreign_config_should_detect_nested_and_ancestor_roots() {
        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let root = tmp.path().join("proj");
        fs::create_dir_all(root.join("tests")).unwrap();
        let target = ["tests/test_a.py"];

        assert!(!explicit_targets_would_discover_foreign_config(
            &root, target
        ));

        fs::write(root.join("tests/pytest.ini"), "[pytest]\n").unwrap();
        assert!(explicit_targets_would_discover_foreign_config(
            &root, target
        ));
        fs::remove_file(root.join("tests/pytest.ini")).unwrap();

        // A nested pyproject.toml without pytest config still anchors rootdir.
        fs::write(
            root.join("tests/pyproject.toml"),
            "[project]\nname = \"nested\"\n",
        )
        .unwrap();
        assert!(explicit_targets_would_discover_foreign_config(
            &root, target
        ));
        fs::remove_file(root.join("tests/pyproject.toml")).unwrap();

        fs::write(root.join("tests/setup.py"), "").unwrap();
        assert!(explicit_targets_would_discover_foreign_config(
            &root, target
        ));

        let child = tmp.path().join("parent/child");
        fs::create_dir_all(child.join("tests")).unwrap();
        fs::write(tmp.path().join("parent/pytest.ini"), "[pytest]\n").unwrap();
        assert!(explicit_targets_would_discover_foreign_config(
            &child,
            ["tests/test_a.py"]
        ));
    }

    #[test]
    fn load_pytest_config_with_overrides_and_source_should_report_selected_file() {
        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let root = tmp.path();

        fs::write(root.join("pytest.ini"), "[pytest]\ntestpaths = tests\n").unwrap();
        let (cfg, source) =
            load_pytest_config_with_overrides_and_source(root, None, &PytestOverrides::default());
        assert_eq!(source.as_deref(), Some("pytest.ini"));
        assert_eq!(cfg.testpaths, vec!["tests"]);

        fs::remove_file(root.join("pytest.ini")).unwrap();
        fs::write(root.join("pyproject.toml"), "[project]\nname = \"x\"\n").unwrap();
        let (_, source) =
            load_pytest_config_with_overrides_and_source(root, None, &PytestOverrides::default());
        assert_eq!(source, None);

        fs::write(
            root.join("pyproject.toml"),
            "[tool.pytest.ini_options]\ntestpaths = [\"unit\"]\n",
        )
        .unwrap();
        let (cfg, source) =
            load_pytest_config_with_overrides_and_source(root, None, &PytestOverrides::default());
        assert_eq!(source.as_deref(), Some("pyproject.toml"));
        assert_eq!(cfg.testpaths, vec!["unit"]);

        fs::write(root.join("custom.ini"), "[pytest]\ntestpaths = custom\n").unwrap();
        let overrides =
            PytestOverrides::from_cli_args(&["-c".to_string(), "custom.ini".to_string()]);
        let (cfg, source) = load_pytest_config_with_overrides_and_source(root, None, &overrides);
        assert_eq!(source.as_deref(), Some("custom.ini"));
        assert_eq!(cfg.testpaths, vec!["custom"]);
    }
}
