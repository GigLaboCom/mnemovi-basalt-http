//! What a release says of itself: its `release.json`, believed only with a
//! signature by one of the keys in `keys.txt`. It is Ed25519 over the JSON
//! without `signatures`, in the canonical form of RFC 8785, as MnemoVi checks it.

use std::fmt::{self, Write};
use std::str::FromStr;

use anyhow::{bail, ensure, Context, Result};
use base64::prelude::{Engine as _, BASE64_STANDARD};
use ring::signature::{UnparsedPublicKey, ED25519};
use serde::Deserialize;
use serde_json::Value;

/// `X.Y.Z`, which is all a release is ever called.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Version([u64; 3]);

impl FromStr for Version {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Version> {
        let parts: Option<Vec<u64>> = text.split('.').map(|part| part.parse().ok()).collect();
        let parts = parts.and_then(|parts| parts.try_into().ok());
        Ok(Version(parts.with_context(|| format!("{text:?} is not a version"))?))
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let [major, minor, patch] = self.0;
        write!(f, "{major}.{minor}.{patch}")
    }
}

/// Public keys and their ids.
#[derive(Clone)]
pub struct Keys(Vec<(String, Vec<u8>)>);

impl Keys {
    /// The ones built in.
    pub fn ours() -> Keys {
        Keys::parse(include_str!("keys.txt")).expect("keys.txt lists keys")
    }

    /// `<id> <key in hex>` a line, and `#` before a comment.
    pub fn parse(text: &str) -> Result<Keys> {
        let lines = text.lines().filter(|line| !line.starts_with('#') && !line.is_empty());
        let keys = lines.map(|line| {
            let (id, key) = line.split_once(' ').context("not a key")?;
            Ok((id.to_owned(), unhex(key).filter(|key| key.len() == 32).context("not a key")?))
        });
        Ok(Keys(keys.collect::<Result<_>>()?))
    }

    /// Whether one of them signed `said`.
    fn check(&self, said: &Value) -> Result<()> {
        let mut payload = said.as_object().context("release.json is not an object")?.clone();
        let signatures = payload.shift_remove("signatures");
        let signatures = signatures.as_ref().and_then(Value::as_array).context("release.json is not signed")?;
        let payload = canonical(&Value::Object(payload))?;
        let mut known = false;
        for signature in signatures {
            let field = |name: &str| signature[name].as_str().unwrap_or_default();
            let bytes = BASE64_STANDARD.decode(field("sig")).unwrap_or_default();
            for (_, key) in self.0.iter().filter(|(id, _)| id == field("kid") && field("alg") == "ed25519") {
                known = true;
                if UnparsedPublicKey::new(&ED25519, key).verify(payload.as_bytes(), &bytes).is_ok() {
                    return Ok(());
                }
            }
        }
        ensure!(known, "release.json is signed with no key that is known here");
        bail!("release.json is not what was signed")
    }
}

#[derive(Deserialize)]
struct Said {
    schema: u64,
    kind: String,
    name: String,
    version: String,
    files: Vec<Archive>,
}

/// An archive of the release.
#[derive(Clone, Debug, Deserialize)]
pub struct Archive {
    platform: String,
    pub name: String,
    pub size: u64,
    pub sha256: String,
    /// The program inside it.
    pub path: String,
}

/// A release that is signed, and its archive for this system.
#[derive(Clone, Debug)]
pub struct Release {
    pub version: Version,
    pub archive: Archive,
}

impl Release {
    /// # Errors
    /// `bytes` are not a release of `program` signed by one of `keys`, or it
    /// has nothing for this system.
    pub fn read(bytes: &[u8], program: &str, keys: &Keys) -> Result<Release> {
        let said: Value = serde_json::from_slice(bytes).context("release.json is not JSON")?;
        keys.check(&said)?;
        let said: Said = serde_json::from_value(said).context("release.json is of another form")?;
        ensure!(said.schema == 1 && said.kind == "mnemovi-companion", "release.json is of another form");
        ensure!(said.name == program, "release.json is of {}, not of {program}", said.name);
        let version = said.version.parse()?;
        let platform = platform();
        let archive = said.files.into_iter().find(|file| file.platform == platform);
        let archive = archive.with_context(|| format!("{version} has nothing for {platform}"))?;
        // It goes into an address and a path.
        let plain = |c: char| c.is_ascii_alphanumeric() || "._-".contains(c);
        ensure!(archive.name.chars().all(plain), "{:?} is not a file's name", archive.name);
        Ok(Release { version, archive })
    }
}

/// This system as the releases call it.
fn platform() -> String {
    let arch = match std::env::consts::ARCH {
        "x86_64" => "x64",
        "aarch64" => "arm64",
        other => other,
    };
    format!("{}-{arch}", std::env::consts::OS)
}

/// RFC 8785: no white space, an object's names in the order of their UTF-16
/// units, strings and numbers as ECMAScript writes them.
fn canonical(value: &Value) -> Result<String> {
    let mut out = String::new();
    write_canonical(value, &mut out)?;
    Ok(out)
}

fn write_canonical(value: &Value, out: &mut String) -> Result<()> {
    match value {
        Value::Object(members) => {
            let mut members: Vec<(&String, &Value)> = members.iter().collect();
            members.sort_by(|(a, _), (b, _)| a.encode_utf16().cmp(b.encode_utf16()));
            out.push('{');
            for (at, (name, member)) in members.into_iter().enumerate() {
                if at > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(name)?);
                out.push(':');
                write_canonical(member, out)?;
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (at, item) in items.iter().enumerate() {
                if at > 0 {
                    out.push(',');
                }
                write_canonical(item, out)?;
            }
            out.push(']');
        }
        Value::Number(number) => {
            let number = number.as_f64().context("a number of no use")?;
            // Outside of this ECMAScript writes an exponent, and Rust does not.
            ensure!(number == 0.0 || (1e-6..1e21).contains(&number.abs()), "{number} is not in a release.json");
            write!(out, "{}", if number == 0.0 { 0.0 } else { number })?;
        }
        // The escapes are the same in both.
        Value::Null | Value::Bool(_) | Value::String(_) => out.push_str(&serde_json::to_string(value)?),
    }
    Ok(())
}

fn unhex(text: &str) -> Option<Vec<u8>> {
    let digits = text.as_bytes();
    let byte = |pair: &[u8]| u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok();
    digits.len().is_multiple_of(2).then(|| digits.chunks(2).map(byte).collect())?
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use sha2::{Digest, Sha256};

    use super::*;

    /// Signed by the tool that signs the releases, with a key made for it and
    /// thrown away. Beside what a release has there are names, numbers and
    /// strings in it that a wrong canonical form would show by.
    const RELEASE: &str = include_str!("../../tests/fixtures/release.json");
    const KEY: &str = "11d5ef61ce195006 26a3244e53c3f1bde288dbcf0e0aaacd7702adb014bdd41a612744bde20a2531";

    #[test]
    fn a_release_signed_by_the_release_tool_is_read() {
        let release = Release::read(RELEASE.as_bytes(), "basalt-http", &Keys::parse(KEY).unwrap()).unwrap();
        assert_eq!(release.version, "1.2.3".parse().unwrap());
        assert_eq!(release.archive.platform, platform());
        assert!(release.archive.name.starts_with(&format!("basalt-http-{}.", platform())));
        assert!(release.archive.size > 34384266512);
    }

    #[test]
    fn a_release_with_a_byte_changed_or_another_key_is_refused() {
        let refused = |text: &str, program: &str, keys: &str| {
            let read = Release::read(text.as_bytes(), program, &Keys::parse(keys).unwrap());
            format!("{:#}", read.unwrap_err())
        };
        let changed = RELEASE.replacen("1.2.3", "1.2.4", 1);
        assert_eq!(refused(&changed, "basalt-http", KEY), "release.json is not what was signed");
        let more = RELEASE.replacen("\"schema\": 1", "\"schema\": 1, \"more\": 1", 1);
        assert_eq!(refused(&more, "basalt-http", KEY), "release.json is not what was signed");
        assert!(refused(RELEASE, "strata-http", KEY).contains("is of basalt-http"));
        let ours = Release::read(RELEASE.as_bytes(), "basalt-http", &Keys::ours()).unwrap_err();
        assert!(ours.to_string().contains("no key that is known"), "{ours}");
        assert_eq!(refused("{}", "basalt-http", KEY), "release.json is not signed");
        assert_eq!(refused("<html>", "basalt-http", KEY).split(':').next(), Some("release.json is not JSON"));
    }

    #[test]
    fn the_keys_are_two_and_named_after_themselves() {
        let Keys(keys) = Keys::ours();
        assert_eq!(keys.len(), 2);
        for (id, key) in keys {
            assert_eq!(unhex(&id).unwrap(), Sha256::digest(key)[..8]);
        }
    }

    #[test]
    fn a_version_is_three_numbers_in_their_order() {
        let version = |text: &str| text.parse::<Version>().unwrap();
        assert!(version("0.10.0") > version("0.9.9") && version("1.0.0") > version("0.10.0"));
        assert_eq!(version("0.2.0").to_string(), "0.2.0");
        for text in ["", "1.2", "1.2.3.4", "1.2.3-beta.1", "v1.2.3"] {
            assert!(text.parse::<Version>().is_err(), "{text}");
        }
    }

    /// The names by UTF-16: an emoji before U+FB33, which UTF-8 has after it.
    #[test]
    fn canonical_json_is_ecmascripts() {
        let value = json!({"\u{fb33}": 1e20, "\u{1f602}": 0.1, "1": -0.0, "a": ["\u{7f}\u{1}\n/", null, true]});
        assert_eq!(
            canonical(&value).unwrap(),
            "{\"1\":0,\"a\":[\"\u{7f}\\u0001\\n/\",null,true],\"\u{1f602}\":0.1,\"\u{fb33}\":100000000000000000000}"
        );
        assert!(canonical(&json!(1e21)).is_err());
    }
}
