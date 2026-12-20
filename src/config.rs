//! How the engine is started: the same JSON a Basalt run configuration is
//! (`exe`, `args`, `cwd`, `env`, `engine_ready_s`, `model_name`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{ensure, Context, Result};

#[derive(Debug, Clone, serde::Deserialize)]
pub struct RunConfig {
    pub exe: PathBuf,
    #[serde(default)]
    pub args: Vec<String>,
    pub cwd: Option<PathBuf>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default = "ready_default")]
    engine_ready_s: u64,
    pub model_name: Option<String>,
    /// The folder of the tokenizer's files, for an engine whose model is not
    /// one file. Basalt's holds its own.
    pub tokenizer: Option<PathBuf>,
}

fn ready_default() -> u64 {
    900
}

impl RunConfig {
    /// # Errors
    /// Not a run configuration, or one whose program is not there.
    pub fn load(path: &Path) -> Result<RunConfig> {
        let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
        let config: RunConfig =
            serde_json::from_str(&text).with_context(|| format!("{} is not a run configuration", path.display()))?;
        ensure!(config.exe.is_file(), "{} is not there", config.exe.display());
        Ok(config)
    }

    pub fn ready_within(&self) -> Duration {
        Duration::from_secs(self.engine_ready_s)
    }

    /// # Errors
    /// The arguments name no model.
    pub fn model_file(&self) -> Result<PathBuf> {
        let path = PathBuf::from(self.flag("--model").context("the engine's args name no --model")?);
        Ok(self.path(&path))
    }

    /// A path of the configuration as the engine would find it.
    pub fn path(&self, path: &Path) -> PathBuf {
        self.cwd.as_ref().map_or_else(|| path.to_owned(), |cwd| cwd.join(path))
    }

    /// Whether the engine holds an answer to a JSON schema. One started
    /// without it reads a request's grammar past and answers freely.
    pub fn grammar(&self) -> bool {
        self.flag("--grammar") == Some("on")
    }

    /// Whether the engine reads pictures. `--vision` is its own switch; the
    /// modes of Basalt's server (`dynamic`, `cpu`) are not arguments of it.
    pub fn vision(&self) -> bool {
        self.args.iter().any(|arg| arg == "--vision")
    }

    fn flag(&self, name: &str) -> Option<&str> {
        let mut args = self.args.iter();
        let mut value = None;
        while let Some(arg) = args.next() {
            if arg == name {
                value = args.next().map(String::as_str);
            } else if let Some(given) = arg.strip_prefix(name).and_then(|rest| rest.strip_prefix('=')) {
                value = Some(given);
            }
        }
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flag_is_read_in_both_spellings_and_the_last_one_counts() {
        let config = |args: &[&str]| RunConfig {
            exe: "basalt".into(),
            args: args.iter().map(|arg| (*arg).to_owned()).collect(),
            cwd: Some("/models".into()),
            env: BTreeMap::new(),
            engine_ready_s: 1,
            model_name: None,
            tokenizer: None,
        };
        assert!(config(&["--grammar", "on"]).grammar());
        assert!(config(&["--grammar=on"]).grammar());
        assert!(!config(&["--grammar", "on", "--grammar", "off"]).grammar());
        assert!(!config(&["--model", "a.basalt"]).grammar());
        assert!(config(&["--grammar", "on", "--vision"]).vision());
        assert!(!config(&["--vision-external"]).vision());
        assert_eq!(config(&["--model", "a.basalt"]).model_file().unwrap(), Path::new("/models/a.basalt"));
        assert_eq!(config(&["--model=/b.basalt"]).model_file().unwrap(), Path::new("/b.basalt"));
    }
}
