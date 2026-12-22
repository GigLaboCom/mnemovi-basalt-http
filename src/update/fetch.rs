//! Where releases come from: the pages of the program's repository on GitHub.
//! It is only a place to fetch from, never to be believed: a release is
//! believed by its signature, and a file by the sum in it.

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use sha2::{Digest, Sha256};
use ureq::http::{header, Uri};
use ureq::tls::TlsConfig;
use ureq::{Agent, Body};

use super::release::{Archive, Keys, Release};
use super::Program;

/// A `release.json` is far smaller.
const RELEASE_BYTES: u64 = 1 << 20;
/// To the newest release, then to where its files are; and some to spare.
const REDIRECTS: usize = 4;

#[derive(Clone)]
pub struct Source {
    program: &'static str,
    releases: String,
    keys: Keys,
    agent: Agent,
}

impl Source {
    /// `releases`: another address than GitHub's, for the tests.
    pub fn new(program: Program, releases: Option<String>, keys: Keys) -> Source {
        let github = || format!("https://github.com/GigLaboCom/mnemovi-{}/releases", program.name);
        // Deprecated for having nothing against the quantum computers to come,
        // which would read here what anybody can fetch.
        #[allow(deprecated)]
        let ring = Arc::new(rustls::crypto::ring::default_provider());
        let tls = TlsConfig::builder().unversioned_rustls_crypto_provider(ring).build();
        let agent = Agent::config_builder()
            .tls_config(tls)
            // The program's name, which the address says too, and nothing else.
            .user_agent(program.name)
            // Each is looked at before it is followed.
            .max_redirects(0)
            .http_status_as_error(false)
            .timeout_resolve(Some(Duration::from_secs(30)))
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            .timeout_recv_body(Some(Duration::from_secs(30 * 60)))
            .build()
            .into();
        Source { program: program.name, releases: releases.unwrap_or_else(github), keys, agent }
    }

    /// The newest release, whatever its version. `None`: nothing is published.
    ///
    /// # Errors
    /// It could not be asked for, or it is not to be believed.
    pub fn newest(&self) -> Result<Option<Release>> {
        let Some(mut body) = self.get(&format!("{}/latest/download/release.json", self.releases))? else {
            return Ok(None);
        };
        let bytes = body.with_config().limit(RELEASE_BYTES).read_to_vec().context("release.json")?;
        Release::read(&bytes, self.program, &self.keys).map(Some)
    }

    /// The release's archive in the file `to`, held to its size and its sum.
    pub fn download(&self, release: &Release, to: &Path) -> Result<()> {
        let Archive { name, size, sha256, .. } = &release.archive;
        let body = self.get(&format!("{}/download/v{}/{name}", self.releases, release.version))?;
        // One byte more than it should have, to see one that is too long.
        let mut body = body.with_context(|| format!("{name} is not there"))?.into_reader().take(size + 1);
        let mut file = File::create_new(to)?;
        let mut sum = Sha256::new();
        let mut length = 0;
        let mut piece = vec![0; 64 << 10];
        loop {
            let read = match body.read(&mut piece) {
                Ok(0) => break,
                Ok(read) => read,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error).with_context(|| name.clone()),
            };
            sum.update(&piece[..read]);
            file.write_all(&piece[..read])?;
            length += read as u64;
        }
        let sum: String = sum.finalize().iter().map(|byte| format!("{byte:02x}")).collect();
        ensure!(length == *size && sum == *sha256, "{name} is not the file that was signed");
        Ok(())
    }

    /// `None`: there is no such page.
    fn get(&self, address: &str) -> Result<Option<Body>> {
        let mut uri: Uri = address.parse()?;
        for _ in 0..=REDIRECTS {
            let host = uri.host().unwrap_or_default().to_owned();
            ensure!(self.may_ask(&uri), "{host} is not asked: only GitHub is, over https");
            let response = self.agent.get(&uri).call().with_context(|| host.clone())?;
            match response.status().as_u16() {
                200 => return Ok(Some(response.into_body())),
                404 => return Ok(None),
                301 | 302 | 303 | 307 | 308 => {
                    let to = response.headers().get(header::LOCATION).and_then(|to| to.to_str().ok());
                    uri = to.and_then(|to| to.parse().ok()).with_context(|| format!("{host} leads nowhere"))?;
                }
                other => bail!("{host} answered {other}"),
            }
        }
        bail!("{address} leads on and on")
    }

    pub(super) fn may_ask(&self, uri: &Uri) -> bool {
        let host = uri.host().unwrap_or_default();
        // An address of the tests' own is http, and nothing leads away from it.
        if !self.releases.starts_with("https:") {
            return uri.to_string().starts_with(&self.releases);
        }
        uri.scheme_str() == Some("https") && (host == "github.com" || host.ends_with(".githubusercontent.com"))
    }
}
