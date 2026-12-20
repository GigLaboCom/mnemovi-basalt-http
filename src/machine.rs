//! Which computer the server runs on, for `/v1/status`: an app tells "this
//! computer" from another one by it, whatever address it reached the server by.
//! The system's own machine id never leaves: only a salted hash of it does.

use std::net::IpAddr;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// What the machine id is hashed with, so that the hash names it here only.
const SALT: &[u8] = b"mnemovi-companion-machine:";

pub struct Machine {
    /// The salted hash of the system's machine id; none where it cannot be read.
    id: Option<String>,
    name: String,
}

impl Machine {
    /// Read once, at the start: the id and the name do not change while it runs.
    pub fn here() -> Machine {
        let name = gethostname::gethostname().to_string_lossy().into_owned();
        Machine { id: raw_id().as_deref().and_then(id), name }
    }

    /// The addresses are read anew each time: a laptop moves between networks.
    pub fn json(&self) -> Value {
        let mut machine = json!({"name": self.name, "addresses": addresses()});
        if let Some(id) = &self.id {
            machine["id"] = json!(id);
        }
        machine
    }
}

/// The id an app compares: lowercase hex of SHA-256 over the salt and the
/// system's id, trimmed and in lowercase.
fn id(raw: &str) -> Option<String> {
    let raw = raw.trim().to_lowercase();
    if raw.is_empty() {
        return None;
    }
    let digest = Sha256::new().chain_update(SALT).chain_update(raw.as_bytes()).finalize();
    Some(digest.iter().map(|byte| format!("{byte:02x}")).collect())
}

/// This machine's addresses but loopback, IPv4 first, each once.
fn addresses() -> Vec<String> {
    let found = if_addrs::get_if_addrs().unwrap_or_default();
    ordered(found.iter().map(if_addrs::Interface::ip))
}

fn ordered(found: impl Iterator<Item = IpAddr>) -> Vec<String> {
    let mut all: Vec<IpAddr> = Vec::new();
    for ip in found.filter(|ip| !ip.is_loopback()) {
        if !all.contains(&ip) {
            all.push(ip);
        }
    }
    // Stable: each kind keeps the order the system gave.
    all.sort_by_key(IpAddr::is_ipv6);
    all.iter().map(IpAddr::to_string).collect()
}

#[cfg(target_os = "linux")]
fn raw_id() -> Option<String> {
    ["/etc/machine-id", "/var/lib/dbus/machine-id"].iter().find_map(|path| std::fs::read_to_string(path).ok())
}

#[cfg(target_os = "macos")]
fn raw_id() -> Option<String> {
    let out =
        std::process::Command::new("/usr/sbin/ioreg").args(["-rd1", "-c", "IOPlatformExpertDevice"]).output().ok()?;
    ioreg_uuid(&String::from_utf8_lossy(&out.stdout))
}

#[cfg(windows)]
fn raw_id() -> Option<String> {
    let out = std::process::Command::new("reg")
        .args(["query", r"HKLM\SOFTWARE\Microsoft\Cryptography", "/v", "MachineGuid"])
        .output()
        .ok()?;
    reg_guid(&String::from_utf8_lossy(&out.stdout))
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn raw_id() -> Option<String> {
    None
}

/// `"IOPlatformUUID" = "…"` of `ioreg -rd1 -c IOPlatformExpertDevice`.
#[cfg_attr(not(any(test, target_os = "macos")), allow(dead_code))]
fn ioreg_uuid(out: &str) -> Option<String> {
    let line = out.lines().find(|line| line.trim_start().starts_with("\"IOPlatformUUID\""))?;
    let value = line.split_once('=')?.1.trim().trim_matches('"');
    (!value.is_empty()).then(|| value.to_owned())
}

/// `MachineGuid    REG_SZ    …` of `reg query …\Cryptography /v MachineGuid`.
#[cfg_attr(not(any(test, windows)), allow(dead_code))]
fn reg_guid(out: &str) -> Option<String> {
    out.lines().find_map(|line| {
        let mut words = line.split_whitespace();
        (words.next()? == "MachineGuid" && words.next()? == "REG_SZ").then(|| words.next().map(str::to_owned))?
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The vector an app checks its own hashing against (in the README too).
    #[test]
    fn the_id_is_a_salted_hash_of_the_trimmed_lowercase_id() {
        let expected = "3cc49d34e5e5ec1f77e299250cfbbf27821f51adb4e26bc36fe08682834f50c9";
        assert_eq!(id("ABC-def\n").as_deref(), Some(expected));
        assert_eq!(id(" abc-def ").as_deref(), Some(expected));
        assert_eq!(id(" \n"), None);
    }

    #[test]
    fn the_platform_uuid_is_read_from_ioreg() {
        let out = r#"+-o J316sAP  <class IOPlatformExpertDevice, id 0x100000202, registered, matched, active, busy 0 (0 ms), retain 30>
    {
      "IOPlatformSerialNumber" = "C02XXXXXXXXX"
      "IOPlatformUUID" = "4C4C4544-0039-5410-8034-B4C04F563132"
      "IOPolledInterface" = "AppleARMWatchdogTimerHibernateHandler is not serializable"
    }
"#;
        assert_eq!(ioreg_uuid(out).as_deref(), Some("4C4C4544-0039-5410-8034-B4C04F563132"));
        assert_eq!(ioreg_uuid("\"IOPlatformSerialNumber\" = \"x\"\n"), None);
    }

    #[test]
    fn the_machine_guid_is_read_from_reg_query() {
        let out = "\r\nHKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\Cryptography\r\n    MachineGuid    REG_SZ    3f2504e0-4f89-11d3-9a0c-0305e82c3301\r\n\r\n";
        assert_eq!(reg_guid(out).as_deref(), Some("3f2504e0-4f89-11d3-9a0c-0305e82c3301"));
        assert_eq!(reg_guid("ERROR: The system was unable to find the specified registry key or value.\r\n"), None);
    }

    #[test]
    fn addresses_leave_out_loopback_and_put_ipv4_first() {
        let found =
            ["::1", "fe80::1", "127.0.0.1", "192.168.1.10", "fe80::1", "10.0.0.5"].map(|ip| ip.parse().unwrap());
        assert_eq!(ordered(found.into_iter()), ["192.168.1.10", "10.0.0.5", "fe80::1"]);
    }
}
