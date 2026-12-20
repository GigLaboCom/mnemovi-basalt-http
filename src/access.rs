//! Who may use the server, where more than one person does: one machine with
//! the card in a company network, and only some of the people there. All of it
//! is off by default: with nothing set, the server is as it was, open on
//! loopback, or held to `…_API_KEY`.
//!
//! * An access list (`--access`): people, each with the SHA-256 of a token of
//!   their own and a role. The file is read again when it changes, so a token
//!   is taken back by editing it, with no restart.
//! * Roles: a `user` asks (`/v1/chat/completions`, `/v1/models`,
//!   `/v1/status`); an `admin` may also load, unload and lend the card, so that
//!   one person cannot unload the model for everyone. The key is an admin.
//! * Sources (`--allow`): the addresses requests may come from. Loopback always
//!   may; the address is the connection's own, never a header's.

use std::fmt;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use anyhow::{bail, ensure, Context, Result};
use base64::prelude::{Engine as _, BASE64_STANDARD, BASE64_URL_SAFE_NO_PAD};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// The orders that change the card for everyone.
pub const ADMIN_PATHS: [&str; 3] = ["/v1/load", "/v1/unload", "/v1/vram"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Admin,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Client {
    name: String,
    /// Lowercase hex of the token's SHA-256: the token itself is kept nowhere.
    sha256: String,
    role: Role,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    clients: Vec<Client>,
}

impl File {
    fn parse(text: &str) -> Result<File> {
        let mut file: File = serde_json::from_str(text)?;
        for client in &mut file.clients {
            client.sha256.make_ascii_lowercase();
            ensure!(
                client.sha256.len() == 64 && client.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
                "{}: sha256 is not 64 hex digits",
                client.name
            );
        }
        Ok(file)
    }

    fn read(path: &Path) -> Result<File> {
        let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
        File::parse(&text).with_context(|| path.display().to_string())
    }
}

/// The list as last read well, and what the file looked like then.
struct Read {
    stamp: Option<(SystemTime, u64)>,
    clients: Arc<Vec<Client>>,
}

struct AccessList {
    path: PathBuf,
    read: Mutex<Read>,
}

fn stamp(path: &Path) -> Option<(SystemTime, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.modified().ok()?, meta.len()))
}

impl AccessList {
    fn open(path: PathBuf) -> Result<AccessList> {
        let stamp = stamp(&path);
        let clients = Arc::new(File::read(&path)?.clients);
        Ok(AccessList { path, read: Mutex::new(Read { stamp, clients }) })
    }

    /// The list now: read again if the file changed. A file that does not read
    /// keeps the last good list, and is told once.
    fn clients(&self) -> Arc<Vec<Client>> {
        let now = stamp(&self.path);
        let mut read = self.read.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if now != read.stamp {
            read.stamp = now;
            match File::read(&self.path) {
                Ok(file) => {
                    tracing::info!(clients = file.clients.len(), "the access list is read again");
                    read.clients = Arc::new(file.clients);
                }
                Err(error) => tracing::error!("the access list keeps its last good form: {error:#}"),
            }
        }
        read.clients.clone()
    }
}

/// An address and how many of its leading bits a source must share with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Net {
    ip: IpAddr,
    bits: u8,
}

impl FromStr for Net {
    type Err = String;

    fn from_str(text: &str) -> Result<Net, String> {
        let text = text.trim();
        let (ip, bits) = text.split_once('/').map_or((text, None), |(ip, bits)| (ip, Some(bits)));
        let ip: IpAddr = ip.parse().map_err(|_| format!("{text}: not an address"))?;
        let most = if ip.is_ipv4() { 32 } else { 128 };
        let bits = match bits {
            Some(bits) => {
                bits.parse::<u8>().ok().filter(|&bits| bits <= most).ok_or(format!("{text}: not a prefix"))?
            }
            None => most,
        };
        Ok(Net { ip: ip.to_canonical(), bits })
    }
}

impl Net {
    fn holds(&self, ip: IpAddr) -> bool {
        let shared = |a: u128, b: u128, width: u32| {
            let bits = u32::from(self.bits);
            bits == 0 || (a ^ b) >> (width - bits) == 0
        };
        match (self.ip, ip.to_canonical()) {
            (IpAddr::V4(net), IpAddr::V4(ip)) => shared(u32::from(net).into(), u32::from(ip).into(), 32),
            (IpAddr::V6(net), IpAddr::V6(ip)) => shared(u128::from(net), u128::from(ip), 128),
            _ => false,
        }
    }
}

/// Who a request is from, as the log names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Who {
    /// Nothing is asked for: the server is open on loopback, as it always was.
    Loopback,
    /// The server's key.
    Key,
    Client {
        name: String,
        role: Role,
    },
}

impl Who {
    fn role(&self) -> Role {
        match self {
            Who::Loopback | Who::Key => Role::Admin,
            Who::Client { role, .. } => *role,
        }
    }
}

impl fmt::Display for Who {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Who::Loopback => f.write_str("loopback"),
            Who::Key => f.write_str("key"),
            Who::Client { name, .. } => f.write_str(name),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Denied {
    /// No credentials, or wrong ones: 401.
    Credentials,
    /// A user's request for an administrator's order: 403.
    Role,
}

pub struct Guard {
    key: Option<String>,
    list: Option<AccessList>,
    allow: Vec<Net>,
}

impl Guard {
    /// # Errors
    /// An access list that cannot be read at the start.
    pub fn new(key: Option<String>, access: Option<PathBuf>, allow: Vec<Net>) -> Result<Guard> {
        let list = access.map(AccessList::open).transpose()?;
        if let Some(list) = &list {
            tracing::info!(clients = list.clients().len(), file = %list.path.display(), "an access list is asked for");
        }
        Ok(Guard { key, list, allow })
    }

    /// Something is asked of a client: the key or the list.
    pub fn closed(&self) -> bool {
        self.key.is_some() || self.list.is_some()
    }

    /// May a request from this address be heard at all?
    pub fn source(&self, peer: Option<IpAddr>) -> bool {
        if self.allow.is_empty() {
            return true;
        }
        peer.is_some_and(|peer| peer.to_canonical().is_loopback() || self.allow.iter().any(|net| net.holds(peer)))
    }

    /// Who an `Authorization` header names, and whether they may go to `path`.
    pub fn check(&self, authorization: Option<&str>, path: &str) -> Result<Who, Denied> {
        let who = if self.closed() { self.who(authorization).ok_or(Denied::Credentials)? } else { Who::Loopback };
        if ADMIN_PATHS.contains(&path) && who.role() != Role::Admin {
            return Err(Denied::Role);
        }
        Ok(who)
    }

    fn who(&self, authorization: Option<&str>) -> Option<Who> {
        let authorization = authorization?.trim();
        if let Some(token) = authorization.strip_prefix("Bearer ").map(str::trim) {
            if self.key.as_deref().is_some_and(|key| same(token.as_bytes(), key.as_bytes())) {
                return Some(Who::Key);
            }
            return self.client(None, token);
        }
        let basic = authorization.strip_prefix("Basic ")?.trim();
        let decoded = String::from_utf8(BASE64_STANDARD.decode(basic).ok()?).ok()?;
        let (name, token) = decoded.split_once(':')?;
        self.client(Some(name), token)
    }

    /// The entry whose hash the token has, every entry compared all the way.
    fn client(&self, name: Option<&str>, token: &str) -> Option<Who> {
        let list = self.list.as_ref()?;
        let hash = hex(&Sha256::digest(token.as_bytes()));
        let mut found = None;
        for client in list.clients().iter() {
            let fits = same(hash.as_bytes(), client.sha256.as_bytes());
            if fits && found.is_none() && name.is_none_or(|name| name == client.name) {
                found = Some(Who::Client { name: client.name.clone(), role: client.role });
            }
        }
        found
    }
}

/// Equality whose time does not tell where two keys part.
pub fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |differ, (a, b)| differ | (a ^ b)) == 0
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// `access …`: the list kept by hand, a token made for each person.
#[derive(clap::Subcommand)]
pub enum AccessCommand {
    /// Make a token for a person and add them. The token is printed once and kept nowhere.
    Add {
        name: String,
        /// May also load, unload and lend the card.
        #[arg(long)]
        admin: bool,
        /// The access list, as the server is given it with --access.
        #[arg(long)]
        file: PathBuf,
        /// How MnemoVi reaches the server, for the line to paste there: host:port.
        #[arg(long)]
        address: Option<String>,
    },
    /// Take a person off the list: their token is of no more use.
    Remove {
        name: String,
        #[arg(long)]
        file: PathBuf,
    },
    /// The people on the list and their roles.
    List {
        #[arg(long)]
        file: PathBuf,
    },
}

/// Carry out an `access` command; what it prints goes to `out`. `port` is the
/// server's own default, for the line to paste into MnemoVi.
///
/// # Errors
/// A list that cannot be read or written, a name taken or not there.
pub fn command(command: AccessCommand, port: u16, out: &mut impl std::io::Write) -> Result<()> {
    match command {
        AccessCommand::Add { name, admin, file, address } => {
            ensure!(!name.is_empty() && !name.contains([':', '\n', '\r']), "a name has no ':' and no line break");
            let mut list = existing(&file)?;
            ensure!(list.clients.iter().all(|client| client.name != name), "{name} is on the list already");
            let mut bytes = [0u8; 32];
            getrandom::fill(&mut bytes).map_err(|error| anyhow::anyhow!("no random bytes: {error}"))?;
            let token = BASE64_URL_SAFE_NO_PAD.encode(bytes);
            let role = if admin { Role::Admin } else { Role::User };
            list.clients.push(Client { name: name.clone(), sha256: hex(&Sha256::digest(token.as_bytes())), role });
            write(&file, &list)?;
            let address = address.unwrap_or_else(|| format!("{}:{port}", gethostname::gethostname().to_string_lossy()));
            writeln!(out, "{name} ({}): {token}", if admin { "admin" } else { "user" })?;
            writeln!(out, "It is shown this once and kept nowhere: give it to {name} now.")?;
            writeln!(out, "MnemoVi: address http://{address}, key {token}")?;
        }
        AccessCommand::Remove { name, file } => {
            let mut list = File::read(&file)?;
            let before = list.clients.len();
            list.clients.retain(|client| client.name != name);
            if list.clients.len() == before {
                bail!("{name} is not on the list");
            }
            write(&file, &list)?;
            writeln!(out, "{name} is off the list")?;
        }
        AccessCommand::List { file } => {
            for client in File::read(&file)?.clients {
                let role = if client.role == Role::Admin { "admin" } else { "user" };
                writeln!(out, "{}\t{role}", client.name)?;
            }
        }
    }
    Ok(())
}

/// The list in the file, or none yet.
fn existing(path: &Path) -> Result<File> {
    if path.exists() {
        File::read(path)
    } else {
        Ok(File::default())
    }
}

/// Written whole or not at all: to a file beside it, then put in its place.
/// Only its owner may read it.
fn write(path: &Path, list: &File) -> Result<()> {
    let folder = path.parent().filter(|folder| !folder.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(folder).with_context(|| folder.display().to_string())?;
    serde_json::to_writer_pretty(&mut temp, list)?;
    std::io::Write::write_all(&mut temp, b"\n")?;
    #[cfg(unix)]
    std::fs::set_permissions(temp.path(), std::os::unix::fs::PermissionsExt::from_mode(0o600))?;
    temp.persist(path).with_context(|| path.display().to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ANNA: &str = "anna-token";
    const BORIS: &str = "boris-token";

    fn entry(name: &str, token: &str, role: &str) -> serde_json::Value {
        serde_json::json!({"name": name, "sha256": hex(&Sha256::digest(token.as_bytes())), "role": role})
    }

    fn listed(dir: &Path, clients: &[serde_json::Value]) -> PathBuf {
        let path = dir.join("access.json");
        std::fs::write(&path, serde_json::json!({"clients": clients}).to_string()).unwrap();
        path
    }

    fn basic(name: &str, token: &str) -> String {
        format!("Basic {}", BASE64_STANDARD.encode(format!("{name}:{token}")))
    }

    fn guard(dir: &Path, key: Option<&str>) -> Guard {
        let path = listed(dir, &[entry("anna", ANNA, "user"), entry("boris", BORIS, "admin")]);
        Guard::new(key.map(str::to_owned), Some(path), vec![]).unwrap()
    }

    #[test]
    fn with_nothing_set_all_is_as_it_was() {
        let open = Guard::new(None, None, vec![]).unwrap();
        assert!(!open.closed());
        assert_eq!(open.check(None, "/v1/unload"), Ok(Who::Loopback));
        assert!(open.source(Some("203.0.113.9".parse().unwrap())));
        let keyed = Guard::new(Some("k".into()), None, vec![]).unwrap();
        assert_eq!(keyed.check(Some("Bearer k"), "/v1/unload"), Ok(Who::Key));
        assert_eq!(keyed.check(Some("Bearer x"), "/v1/models"), Err(Denied::Credentials));
        assert_eq!(keyed.check(None, "/v1/models"), Err(Denied::Credentials));
    }

    #[test]
    fn a_person_on_the_list_is_let_in_by_bearer_or_basic_as_their_role_allows() {
        let dir = tempfile::tempdir().unwrap();
        let guard = guard(dir.path(), Some("key"));
        let anna = Who::Client { name: "anna".into(), role: Role::User };
        assert_eq!(guard.check(Some(&format!("Bearer {ANNA}")), "/v1/chat/completions"), Ok(anna.clone()));
        assert_eq!(guard.check(Some(&basic("anna", ANNA)), "/v1/status"), Ok(anna));
        assert_eq!(guard.check(Some(&format!("Bearer {ANNA}")), "/v1/unload"), Err(Denied::Role));
        assert_eq!(guard.check(Some(&format!("Bearer {ANNA}")), "/v1/vram"), Err(Denied::Role));
        let boris = Who::Client { name: "boris".into(), role: Role::Admin };
        assert_eq!(guard.check(Some(&basic("boris", BORIS)), "/v1/load"), Ok(boris));
        // A name that is not the token's own, a token nobody has.
        assert_eq!(guard.check(Some(&basic("boris", ANNA)), "/v1/models"), Err(Denied::Credentials));
        assert_eq!(guard.check(Some("Bearer nobody"), "/v1/models"), Err(Denied::Credentials));
        assert_eq!(guard.check(Some("Basic !!!"), "/v1/models"), Err(Denied::Credentials));
        // The key still works, as an administrator.
        assert_eq!(guard.check(Some("Bearer key"), "/v1/unload"), Ok(Who::Key));
    }

    #[test]
    fn an_edited_list_is_read_again_and_a_broken_one_keeps_the_last_good() {
        let dir = tempfile::tempdir().unwrap();
        let guard = guard(dir.path(), None);
        let anna = format!("Bearer {ANNA}");
        assert!(guard.check(Some(&anna), "/v1/models").is_ok());
        // Anna is taken off.
        let path = listed(dir.path(), &[entry("boris", BORIS, "admin")]);
        touch(&path, 10);
        assert_eq!(guard.check(Some(&anna), "/v1/models"), Err(Denied::Credentials));
        // A broken file: Boris is still let in.
        std::fs::write(&path, "{\"clients\": [").unwrap();
        touch(&path, 20);
        assert!(guard.check(Some(&format!("Bearer {BORIS}")), "/v1/load").is_ok());
        assert_eq!(guard.check(Some(&anna), "/v1/models"), Err(Denied::Credentials));
    }

    /// A change the clock of the file system tells, however fast the test is.
    fn touch(path: &Path, seconds: u64) {
        let at = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000 + seconds);
        std::fs::File::options().write(true).open(path).unwrap().set_modified(at).unwrap();
    }

    #[test]
    fn a_list_that_does_not_read_at_the_start_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("access.json");
        assert!(Guard::new(None, Some(path.clone()), vec![]).is_err());
        std::fs::write(&path, r#"{"clients": [{"name": "a", "sha256": "beef", "role": "user"}]}"#).unwrap();
        assert!(Guard::new(None, Some(path), vec![]).is_err());
    }

    #[test]
    fn sources_are_let_in_by_the_allow_list_and_loopback_always() {
        let allow = ["192.168.1.0/24", "10.0.0.7", "fd00::/8", "2001:db8::1"].map(|net| net.parse().unwrap()).to_vec();
        let guard = Guard::new(Some("k".into()), None, allow).unwrap();
        for ip in ["192.168.1.200", "10.0.0.7", "fd12::5", "2001:db8::1", "127.0.0.1", "::1", "::ffff:192.168.1.3"] {
            assert!(guard.source(Some(ip.parse().unwrap())), "{ip}");
        }
        for ip in ["192.168.2.1", "10.0.0.8", "fe80::1", "2001:db8::2", "::ffff:8.8.8.8"] {
            assert!(!guard.source(Some(ip.parse().unwrap())), "{ip}");
        }
        assert!(!guard.source(None));
        assert!("10.0.0.0/33".parse::<Net>().is_err() && "nonsense".parse::<Net>().is_err());
        assert!("0.0.0.0/0".parse::<Net>().unwrap().holds("8.8.8.8".parse().unwrap()));
    }

    #[test]
    fn access_add_list_and_remove_keep_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("access.json");
        let mut out = Vec::new();
        let add = |name: &str, admin| AccessCommand::Add {
            name: name.into(),
            admin,
            file: file.clone(),
            address: Some("gpu-box:8089".into()),
        };
        command(add("anna", false), 8089, &mut out).unwrap();
        let printed = String::from_utf8(out.clone()).unwrap();
        let token = printed.lines().next().unwrap().rsplit(' ').next().unwrap().to_owned();
        assert_eq!(token.len(), 43, "{printed}");
        assert!(printed.contains(&format!("MnemoVi: address http://gpu-box:8089, key {token}")), "{printed}");
        let written = std::fs::read_to_string(&file).unwrap();
        assert!(!written.contains(&token), "the token is kept nowhere");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&file).unwrap().permissions().mode() & 0o777, 0o600);
        }
        let guard = Guard::new(None, Some(file.clone()), vec![]).unwrap();
        assert_eq!(
            guard.check(Some(&format!("Bearer {token}")), "/v1/models"),
            Ok(Who::Client { name: "anna".into(), role: Role::User })
        );

        command(add("boris", true), 8089, &mut Vec::new()).unwrap();
        assert!(command(add("anna", true), 8089, &mut Vec::new()).is_err());
        let mut listed = Vec::new();
        command(AccessCommand::List { file: file.clone() }, 8089, &mut listed).unwrap();
        assert_eq!(String::from_utf8(listed).unwrap(), "anna\tuser\nboris\tadmin\n");

        command(AccessCommand::Remove { name: "anna".into(), file: file.clone() }, 8089, &mut Vec::new()).unwrap();
        assert!(
            command(AccessCommand::Remove { name: "anna".into(), file: file.clone() }, 8089, &mut Vec::new()).is_err()
        );
        let mut listed = Vec::new();
        command(AccessCommand::List { file }, 8089, &mut listed).unwrap();
        assert_eq!(String::from_utf8(listed).unwrap(), "boris\tadmin\n");
    }
}
