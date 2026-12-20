//! How the engine is started: the same JSON a Basalt run configuration is
//! (`exe`, `args`, `cwd`, `env`, `engine_ready_s`, `model_name`), and for
//! Strata the picture reader beside it (`reader`).

use std::collections::BTreeMap;
use std::ffi::OsString;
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
    /// The program that reads pictures for the engine, for one that does not
    /// read them itself: Strata's. Basalt's engine reads its own.
    pub reader: Option<Reader>,
}

fn ready_default() -> u64 {
    900
}

/// Strata's `strata-vision`: it turns a picture into the rows the model reads
/// in place of its pad tokens, with the model's vision encoder.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Reader {
    pub exe: PathBuf,
    /// The vision encoder: the model's `mmproj` GGUF.
    pub mmproj: PathBuf,
    /// Read on the card; without it, on the processor.
    #[serde(default)]
    pub gpu: bool,
    /// The most rows a picture becomes: a larger one is scaled down to it.
    /// Unset: Strata's own default, 1024 on the card and 300 on the processor.
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default = "reader_ready_default")]
    ready_s: u64,
}

fn reader_ready_default() -> u64 {
    300
}

impl Reader {
    pub fn ready_within(&self) -> Duration {
        Duration::from_secs(self.ready_s)
    }

    /// The reader's arguments, with `mmproj` as the configuration finds it.
    pub fn args(&self, mmproj: &Path) -> Vec<OsString> {
        let mut args = vec![OsString::from("--mmproj"), mmproj.into()];
        if self.gpu {
            args.push("--gpu".into());
        }
        let most = self.max_tokens.unwrap_or(if self.gpu { 1024 } else { 300 });
        args.extend(["--max-tokens".into(), most.to_string().into()]);
        args
    }
}

impl RunConfig {
    /// # Errors
    /// Not a run configuration, or one whose program is not there.
    pub fn load(path: &Path) -> Result<RunConfig> {
        let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
        let config: RunConfig =
            serde_json::from_str(&text).with_context(|| format!("{} is not a run configuration", path.display()))?;
        ensure!(config.exe.is_file(), "{} is not there", config.exe.display());
        if let Some(reader) = &config.reader {
            for path in [&reader.exe, &reader.mmproj] {
                let path = config.path(path);
                ensure!(path.is_file(), "{} is not there", path.display());
            }
        }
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

    /// A path of the configuration as a program that runs in another folder
    /// finds it: from the root.
    pub fn absolute(&self, path: &Path) -> Result<PathBuf> {
        let path = self.path(path);
        std::path::absolute(&path).with_context(|| path.display().to_string())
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
            reader: None,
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

    #[test]
    fn a_reader_reads_on_the_card_only_when_told_and_takes_strata_s_limits() {
        let reader = |words: serde_json::Value| serde_json::from_value::<Reader>(words).unwrap();
        let args = |reader: &Reader| reader.args(Path::new("/m/mmproj.gguf"));
        let on_card = reader(serde_json::json!({"exe": "strata-vision", "mmproj": "mmproj.gguf", "gpu": true}));
        assert_eq!(args(&on_card), ["--mmproj", "/m/mmproj.gguf", "--gpu", "--max-tokens", "1024"]);
        assert_eq!(on_card.ready_within(), Duration::from_secs(300));
        let on_processor = reader(serde_json::json!({"exe": "x", "mmproj": "y", "max_tokens": 2048, "ready_s": 5}));
        assert_eq!(args(&on_processor), ["--mmproj", "/m/mmproj.gguf", "--max-tokens", "2048"]);
        assert_eq!(on_processor.ready_within(), Duration::from_secs(5));
    }
}
