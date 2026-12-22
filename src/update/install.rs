//! A new version put in the place of the running one, and taken back.
//!
//! Beside the program, only while there is something to say, lies
//! `<program>.update.json`: the version that is on trial, from its being put in
//! place until it serves, and the last one that never got that far. A server
//! that starts and finds its own version on trial, though no server handed over
//! to it, knows that an earlier start died: it puts `<program>.previous` back
//! and hands over to that. So a crash is mended by whoever starts the server
//! again, systemd or a person, and an error by the new version itself.

use std::env::consts::EXE_SUFFIX;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, SystemTime};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use tempfile::TempDir;
use tokio::process::Command;
use tokio::time::timeout;

use super::fetch::Source;
use super::release::{Release, Version};
use super::{Program, HELD, RESTARTED};

/// Such a server's exit code when it is to be started again: this one with the
/// model unloaded, the next one with it loaded.
const AGAIN: i32 = 75;
/// How long a program may take to say its version.
const ANSWER: Duration = Duration::from_secs(60);

#[derive(Default, Serialize, Deserialize)]
struct Journal {
    trial: Option<Trial>,
    /// Never offered again.
    refused: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    version: String,
    /// The model was, before it.
    loaded: bool,
}

/// The program's file and what lies beside it.
#[derive(Clone)]
pub struct Place {
    program: Program,
    exe: PathBuf,
    folder: PathBuf,
    /// The file's own name, whatever it is called here.
    name: String,
}

/// A newer version, checked, in a folder of its own beside the program.
pub struct Staged {
    pub version: Version,
    dir: TempDir,
    /// The program in `dir`.
    file: OsString,
}

/// The folder in a [`Staged`] with what the archive holds.
const UNPACKED: &str = "new";

impl Place {
    pub fn here(program: Program) -> Result<Place> {
        let exe = std::env::current_exe()?;
        // Through a link to the file itself. (Windows would answer with a `\\?\` path.)
        let exe = if cfg!(windows) { exe } else { exe.canonicalize()? };
        let folder = exe.parent().context("the program is in no folder")?.to_owned();
        let name = exe.file_name().and_then(|name| name.to_str()).context("the program's name is not UTF-8")?;
        let name = name.strip_suffix(EXE_SUFFIX).unwrap_or(name).to_owned();
        Ok(Place { program, exe, folder, name })
    }

    pub fn previous(&self) -> PathBuf {
        self.folder.join(format!("{}.previous{EXE_SUFFIX}", self.name))
    }

    fn journal(&self) -> PathBuf {
        self.folder.join(format!("{}.update.json", self.name))
    }

    /// A folder beside the program, for only there a rename is enough.
    ///
    /// # Errors
    /// The program's folder cannot be written.
    pub fn aside(&self) -> io::Result<TempDir> {
        tempfile::Builder::new().prefix(&self.asides()).tempdir_in(&self.folder)
    }

    fn asides(&self) -> String {
        format!(".{}-update-", self.name)
    }

    /// What a server that was killed left behind. Not what is younger than a
    /// day: another server may run from the same file.
    pub fn sweep(&self) {
        let old = |entry: &fs::DirEntry| {
            let age = entry.metadata().and_then(|meta| meta.modified()).ok()?;
            Some(SystemTime::now().duration_since(age).ok()? > Duration::from_secs(24 * 60 * 60))
        };
        for entry in fs::read_dir(&self.folder).into_iter().flatten().flatten() {
            if entry.file_name().to_string_lossy().starts_with(&self.asides()) && old(&entry) == Some(true) {
                let _ = fs::remove_dir_all(entry.path());
            }
        }
    }

    fn read(&self) -> Journal {
        let text = fs::read(self.journal()).unwrap_or_default();
        serde_json::from_slice(&text).unwrap_or_default()
    }

    fn write(&self, journal: &Journal) -> Result<()> {
        if journal.trial.is_none() && journal.refused.is_none() {
            return match fs::remove_file(self.journal()) {
                Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error.into()),
                _ => Ok(()),
            };
        }
        let mut file = tempfile::NamedTempFile::new_in(&self.folder)?;
        file.write_all(&serde_json::to_vec(journal)?)?;
        file.as_file().sync_all()?;
        file.persist(self.journal())?;
        Ok(())
    }

    /// A version that did not get as far as serving here.
    pub fn refused(&self) -> Option<Version> {
        self.read().refused?.parse().ok()
    }

    /// The trial, if it is this version's.
    fn trial(&self) -> Option<Trial> {
        self.read().trial.filter(|trial| trial.version == self.program.version)
    }

    /// This version serves, or was stopped by somebody before it could: either
    /// way it is no longer on trial.
    pub fn served(&self) {
        if self.trial().is_some() {
            let ended = self.write(&Journal { trial: None, ..self.read() });
            match ended {
                Ok(()) => tracing::info!("{} serves in place of the version before it", self.program.version),
                Err(error) => tracing::error!("{}: {error:#}", self.journal().display()),
            }
        }
    }

    /// Fetched, checked and unpacked beside the program. It takes as long as it
    /// takes, so not on a thread of the server's.
    pub fn stage(&self, source: &Source, release: &Release) -> Result<Staged> {
        let dir = self.aside()?;
        let archive = dir.path().join("archive");
        source.download(release, &archive)?;
        let unpacked = dir.path().join(UNPACKED);
        fs::create_dir(&unpacked)?;
        let path = Path::new(&release.archive.path);
        unpack(File::open(&archive)?, path.parent().context("a program in no folder")?, &unpacked)
            .with_context(|| release.archive.name.clone())?;
        fs::remove_file(&archive)?;
        let file = path.file_name().context("a program with no name")?.to_owned();
        let program = unpacked.join(&file);
        ensure!(program.is_file(), "{} holds no program", release.archive.name);
        #[cfg(unix)]
        fs::set_permissions(&program, std::os::unix::fs::PermissionsExt::from_mode(0o755))?;
        Ok(Staged { version: release.version, dir, file })
    }

    /// Whether the program's file is `version` already: put there by hand, or by
    /// another server that runs from the same file.
    pub async fn is(&self, version: Version) -> bool {
        says(&self.exe, self.program.name, version).await.is_ok()
    }

    /// `staged` in the place of the program, which is kept as `.previous`, and
    /// on trial if the server is to go on as it, with the model `loaded` or not.
    /// With `there` it is in place already.
    ///
    /// # Errors
    /// Nothing is changed then.
    pub fn install(&self, staged: &Staged, there: bool, loaded: Option<bool>) -> Result<()> {
        let trial = loaded.map(|loaded| Trial { version: staged.version.to_string(), loaded });
        let before = self.read();
        if there {
            return self.write(&Journal { trial, ..before });
        }
        let new = staged.program();
        fs::set_permissions(&new, fs::metadata(&self.exe)?.permissions())?;
        // A copy, so that at no moment there is no program.
        let kept = staged.dir.path().join("kept");
        fs::copy(&self.exe, &kept)?;
        replace(&kept, &self.previous(), &staged.dir.path().join("older"))?;
        self.write(&Journal { trial, ..before })?;
        if let Err(error) = replace(&new, &self.exe, &staged.dir.path().join("old")) {
            let _ = self.write(&Journal { trial: None, ..self.read() });
            return Err(error).with_context(|| self.exe.display().to_string());
        }
        if let Err(error) = self.texts(staged) {
            tracing::warn!("the texts beside the program are still the last version's: {error}");
        }
        Ok(())
    }

    /// The archive's texts, the licences among them, where the last ones are. A
    /// program that was put into a folder by itself, `~/bin` say, gets none.
    fn texts(&self, staged: &Staged) -> io::Result<()> {
        if !self.folder.join("THIRD_PARTY_RUST.html").is_file() {
            return Ok(());
        }
        for text in fs::read_dir(staged.dir.path().join(UNPACKED))? {
            let text = text?;
            fs::rename(text.path(), self.folder.join(text.file_name()))?;
        }
        Ok(())
    }

    /// The version before the one that lies here, back in its place.
    pub fn undo(&self, refused: Option<String>) -> Result<()> {
        let aside = self.aside()?;
        replace(&self.previous(), &self.exe, &aside.path().join("new"))
            .with_context(|| self.previous().display().to_string())?;
        self.write(&Journal { trial: None, refused: refused.or(self.read().refused) })
    }

    /// At a server's start: a version on trial that nobody handed over to has
    /// died before, and gives way.
    pub async fn begin(&self) {
        if self.program.restarted().is_none() && self.trial().is_some() {
            tracing::error!("{} ended before it served", self.program.version);
            self.give_way().await;
        }
        // Another version's: its install, or its way back, was cut short.
        let journal = self.read();
        if journal.trial.as_ref().is_some_and(|trial| trial.version != self.program.version) {
            let _ = self.write(&Journal { trial: None, ..journal });
        }
    }

    /// If this version is on trial, the one before it goes on in its place, and
    /// this one is not offered again. It returns only where there is no going
    /// back.
    pub async fn give_way(&self) {
        let Some(trial) = self.trial() else { return };
        tracing::error!("the version before {} is put back", trial.version);
        let error = match self.undo(Some(trial.version)) {
            Ok(()) => self.restart(trial.loaded).await,
            Err(error) => error,
        };
        tracing::error!("it cannot be: {error:#}");
        // Or every start would try the same again.
        let _ = self.write(&Journal { trial: None, ..self.read() });
    }

    /// The program that lies here now goes on in the place of this one, with
    /// the same arguments and environment, and the model as it was. It returns
    /// only with why it does not.
    pub async fn restart(&self, loaded: bool) -> anyhow::Error {
        if cfg!(windows) || super::test(self.program).is_some_and(|test| test.stands) {
            return self.stand(loaded).await;
        }
        // The process stays the same one, so systemd and launchd see nothing.
        #[cfg(unix)]
        let error = std::os::unix::process::CommandExt::exec(&mut self.again(loaded));
        #[cfg(not(unix))]
        let error = io::Error::from(io::ErrorKind::Unsupported);
        anyhow::Error::new(error).context(self.exe.display().to_string())
    }

    fn again(&self, loaded: bool) -> std::process::Command {
        let mut command = std::process::Command::new(&self.exe);
        command.args(std::env::args_os().skip(1));
        command.env(self.program.variable(RESTARTED), if loaded { "loaded" } else { "unloaded" });
        command
    }

    /// Windows has no `exec`. There this process stays and stands for the new
    /// one: the terminal, or the service manager, keeps the process it started,
    /// which ends when the server does and with its exit code. Ended itself, it
    /// ends the server, which stops when its standard input closes. There is
    /// never more than one: a server that has one asks it, by its exit code, to
    /// be started again.
    async fn stand(&self, mut loaded: bool) -> anyhow::Error {
        if self.program.held() {
            std::process::exit(AGAIN + i32::from(loaded));
        }
        loop {
            let mut command = Command::from(self.again(loaded));
            command.env(self.program.variable(HELD), "1").stdin(Stdio::piped());
            let mut server = match command.spawn() {
                Ok(server) => server,
                Err(error) => return anyhow::Error::new(error).context(self.exe.display().to_string()),
            };
            // Out of it, for `wait` would close it.
            let _held = server.stdin.take();
            let ended = loop {
                tokio::select! {
                    ended = server.wait() => break ended,
                    // Ctrl+C goes to both, and the server knows what to do with it.
                    _ = tokio::signal::ctrl_c() => {}
                }
            };
            match ended.map(|status| status.code().unwrap_or(1)) {
                Ok(code) if code == AGAIN || code == AGAIN + 1 => loaded = code > AGAIN,
                Ok(code) => std::process::exit(code),
                Err(error) => return error.into(),
            }
        }
    }
}

impl Staged {
    fn program(&self) -> PathBuf {
        self.dir.path().join(UNPACKED).join(&self.file)
    }

    /// It runs on this computer, and is the version it was signed as.
    pub async fn check(&self, name: &str) -> Result<()> {
        says(&self.program(), name, self.version).await
    }
}

/// The program answers `--version` with this name and version.
async fn says(program: &Path, name: &str, version: Version) -> Result<()> {
    let mut command = Command::new(program);
    command.arg("--version").stdin(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true);
    let out = timeout(ANSWER, command.output()).await.context("it does not say its version")??;
    let said = String::from_utf8_lossy(&out.stdout);
    ensure!(said.trim() == format!("{name} {version}"), "it is not {version}: it says {:?}", said.trim());
    Ok(())
}

/// `new` in the place of `at`, in one step. Windows lets a running program be
/// renamed and not overwritten, so there the old one first goes to `aside`.
fn replace(new: &Path, at: &Path, aside: &Path) -> io::Result<()> {
    if cfg!(windows) && at.exists() {
        fs::rename(at, aside)?;
        return fs::rename(new, at).inspect_err(|_| drop(fs::rename(aside, at)));
    }
    fs::rename(new, at)
}

/// The plain files in the archive's folder `from`, each under its last name in
/// `to`: whatever a path in an archive says, it leads nowhere else.
fn unpack(archive: File, from: &Path, to: &Path) -> Result<()> {
    let put = |path: &Path, file: &mut dyn io::Read| -> Result<()> {
        if let (true, Some(name)) = (path.parent() == Some(from), path.file_name()) {
            let mut out = File::create_new(to.join(name))?;
            io::copy(file, &mut out)?;
            // On the disk before it takes the program's name.
            out.sync_all()?;
        }
        Ok(())
    };
    #[cfg(not(windows))]
    for entry in tar::Archive::new(flate2::read::GzDecoder::new(archive)).entries()? {
        let mut entry = entry?;
        if entry.header().entry_type().is_file() {
            let path = entry.path()?.into_owned();
            put(&path, &mut entry)?;
        }
    }
    #[cfg(windows)]
    {
        let mut archive = zip::ZipArchive::new(archive)?;
        for at in 0..archive.len() {
            let mut entry = archive.by_index(at)?;
            if let (true, Some(path)) = (entry.is_file(), entry.enclosed_name()) {
                put(&path, &mut entry)?;
            }
        }
    }
    Ok(())
}
