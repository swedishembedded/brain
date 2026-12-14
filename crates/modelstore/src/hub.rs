// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The remote side of the resolution ladder: listing and downloading files
//! from a model host. [`Hub`] is the seam [`crate::plan`] is tested against -
//! every test in this crate uses [`FakeHub`], never the network. [`HfHub`] is
//! the one real implementation, restricted to a host allowlist so a redirect
//! can never be used to exfiltrate a fetch to an arbitrary origin - a mirror
//! ([`hub_endpoint_override`]) is reachable only by naming it explicitly, via
//! the endpoint that also redirects the base URL there.

use std::io::Read;
use std::path::Path;

use crate::fetch::stream_to_file;

/// Domains a fetch is ever allowed to touch, including redirect targets,
/// checked as an exact match OR a `.`-delimited suffix (`host == domain ||
/// host.ends_with(".{domain}")`) -- never a bare substring, so
/// `evilhuggingface.co`/`huggingface.co.evil.example` are still refused (see
/// [`host_is_allowed`]'s tests). Both domains are needed: `huggingface.co`
/// itself for the API + the legacy Git-LFS CDN
/// (`cdn-lfs[-us-1].huggingface.co`); `hf.co` for the newer Xet content
/// storage backend large files are served from today (verified live: `GET
/// .../resolve/main/<file>` 302s to `<region>.aws.cdn.hf.co/xet-bridge-
/// <region>/...`, and that response's own `Link`/CORS headers point back at
/// `xethub.hf.co`/`huggingface.co`, confirming common ownership). A per-
/// region subdomain list would need updating every time HF adds a region;
/// the suffix check is what makes that not this crate's problem, while still
/// refusing anything NOT under HF's own domains BY DEFAULT -- see
/// [`hub_endpoint_override`] for the one explicit escape hatch.
const ALLOWED_HOST_SUFFIXES: &[&str] = &["huggingface.co", "hf.co"];

/// The mirror endpoint a caller published (the CLI's `--hub-endpoint`).
static PUBLISHED_ENDPOINT: std::sync::RwLock<Option<String>> = std::sync::RwLock::new(None);

/// Publish (or, with `None`, clear) the mirror endpoint: a full `scheme://host`
/// URL such as `https://hf-mirror.com`. A blank value counts as not set.
pub fn publish_hub_endpoint(endpoint: Option<String>) {
    *PUBLISHED_ENDPOINT.write().unwrap_or_else(|e| e.into_inner()) = endpoint;
}

/// An explicit, opt-in mirror endpoint: the one published with
/// [`publish_hub_endpoint`] first, else the ecosystem-standard `HF_ENDPOINT`
/// (the same var `huggingface_hub`/`hf` honor for e.g. `hf-mirror.com`), else
/// `None` meaning "just huggingface.co". A full `scheme://host` URL, same
/// shape both those tools expect (`https://hf-mirror.com`, no trailing slash
/// requirement -- trimmed here).
///
/// This is the one place [`HfHub`]'s "which host" question is answered, and
/// [`host_is_allowed`] reads it too (not a second, drifting copy) so setting
/// it does exactly one thing: this ONE additional host becomes reachable, as
/// a base URL AND as a redirect target -- never a blanket "trust any host a
/// redirect names," which is what the allowlist exists to prevent. Read fresh
/// on every call rather than cached once, same discipline as [`hf_token`]: a
/// fetch can span the lifetime of a long-running process, and an endpoint
/// published after start should still take effect on the next request.
fn hub_endpoint_override() -> Option<String> {
    let published = PUBLISHED_ENDPOINT.read().unwrap_or_else(|e| e.into_inner()).clone();
    published.into_iter().chain(std::env::var("HF_ENDPOINT")).find_map(|v| {
        let v = v.trim().trim_end_matches('/');
        (!v.is_empty()).then(|| v.to_string())
    })
}

/// The host [`hub_endpoint_override`] names, if it is set AND parses as an
/// `http(s)://` URL. A set-but-unparseable override yields no extra allowed
/// host (never a wildcard) - the subsequent request against that same
/// malformed URL fails loudly on its own, which is preferable to silently
/// widening the allowlist for a value nothing could ever have connected to.
fn override_host() -> Option<String> {
    hub_endpoint_override().and_then(|url| url_host(&url).ok())
}

/// Is `host` exactly one of [`ALLOWED_HOST_SUFFIXES`] (or a subdomain of one),
/// OR exactly the [`override_host`] (or a subdomain of it)?
fn host_is_allowed(host: &str) -> bool {
    if ALLOWED_HOST_SUFFIXES.iter().any(|domain| host == *domain || host.ends_with(&format!(".{domain}"))) {
        return true;
    }
    match override_host() {
        Some(extra) => host == extra || host.ends_with(&format!(".{extra}")),
        None => false,
    }
}

/// The caller's HF auth token, if any: `HF_TOKEN` env var first (the
/// standard override every HF client honors), else `~/.cache/huggingface/
/// token` -- written by `huggingface-cli login` / `hf auth login`, so a box
/// where the user has already logged in via the `hf` CLI gets faster,
/// higher-rate-limit fetches with no extra brain-side setup. `None` means
/// anonymous requests, same as before this existed: unauthenticated HF
/// traffic works for public repos, just throttled hard (HF's own `resolve/`
/// response carries an `x-hf-warning` saying so).
///
/// Read fresh on every call rather than cached once -- a fetch can span
/// hours for a large checkpoint, and a login performed after brain started
/// (or a token that gets revoked) should take effect/fail on the NEXT
/// request rather than being frozen at process start.
fn hf_token() -> Option<String> {
    if let Ok(t) = std::env::var("HF_TOKEN") {
        let t = t.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    let home = std::env::var("HOME").ok()?;
    let bytes = std::fs::read_to_string(std::path::Path::new(&home).join(".cache/huggingface/token")).ok()?;
    let t = bytes.trim();
    (!t.is_empty()).then(|| t.to_string())
}

#[derive(Debug)]
pub enum HubError {
    NotFound(String),
    Network(String),
    BadResponse(String),
    /// The caller stopped the transfer (its `stop` returned `true`); nothing
    /// it was writing is left on disk.
    Cancelled,
}

impl std::fmt::Display for HubError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HubError::NotFound(s) => write!(f, "not found: {s}"),
            HubError::Network(s) => write!(f, "network error: {s}"),
            HubError::BadResponse(s) => write!(f, "bad response: {s}"),
            HubError::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for HubError {}

/// A model host: list what a repo offers, read a small file whole, or stream
/// a large one to disk. `revision` is always a branch/tag/sha the caller
/// supplies; [`resolve_revision`](Hub::resolve_revision) pins it to a sha for
/// provenance recording, but callers are free to pass a sha directly and skip
/// that call.
pub trait Hub: Send + Sync {
    fn resolve_revision(&self, vendor: &str, repo: &str, revision: &str) -> Result<String, HubError>;
    fn list_files(&self, vendor: &str, repo: &str, revision: &str) -> Result<Vec<String>, HubError>;
    /// Each file's size in bytes, as the host reports it, for the files it
    /// reports a size for. A file missing from the map is a file whose size
    /// the host did not disclose -- callers must treat that as "unknown",
    /// never as zero.
    ///
    /// Required rather than defaulted: a caller sizing a download before it
    /// starts (`brain pull`'s progress budget) needs a real answer, and a
    /// blanket default returning an empty map would let a new [`Hub`] silently
    /// disable that budget instead of failing to compile.
    fn file_sizes(&self, vendor: &str, repo: &str, revision: &str) -> Result<std::collections::BTreeMap<String, u64>, HubError>;
    /// Reads one file fully into memory -- only for small files (`config.json`,
    /// index manifests). Weight files use [`download`](Hub::download).
    fn read_file(&self, vendor: &str, repo: &str, revision: &str, file: &str) -> Result<Vec<u8>, HubError>;
    /// Streams one file to `dest` ([`stream_to_file`]): `stop` is asked between
    /// chunks, and `true` ends the transfer with [`HubError::Cancelled`].
    fn download(
        &self,
        vendor: &str,
        repo: &str,
        revision: &str,
        file: &str,
        dest: &Path,
        stop: &dyn Fn() -> bool,
        progress: &mut dyn FnMut(u64, Option<u64>),
    ) -> Result<(), HubError>;
}

/// A failed transfer: [`HubError::Cancelled`] when the caller stopped it,
/// otherwise the I/O failure as a network error.
fn transfer_error(e: &std::io::Error, stop: &dyn Fn() -> bool) -> HubError {
    if e.kind() == std::io::ErrorKind::Interrupted && stop() {
        HubError::Cancelled
    } else {
        HubError::Network(e.to_string())
    }
}

/// The real Hub, talking to Hugging Face's model hub over HTTPS.
pub struct HfHub {
    base_url: String,
}

impl HfHub {
    /// Talks to `huggingface.co` by default, or to [`hub_endpoint_override`]
    /// when one is set - the same var also widens [`host_is_allowed`], so a
    /// mirror's own redirects (e.g. to ITS cdn subdomain) keep working rather
    /// than tripping the allowlist the moment the base URL moves.
    pub fn new() -> HfHub {
        HfHub { base_url: hub_endpoint_override().unwrap_or_else(|| "https://huggingface.co".to_string()) }
    }

    fn api_url(&self, vendor: &str, repo: &str, revision: &str) -> String {
        format!("{}/api/models/{vendor}/{repo}/revision/{revision}", self.base_url)
    }

    fn resolve_url(&self, vendor: &str, repo: &str, revision: &str, file: &str) -> String {
        format!("{}/{vendor}/{repo}/resolve/{revision}/{file}", self.base_url)
    }

    fn revision_info(&self, vendor: &str, repo: &str, revision: &str) -> Result<serde_json::Value, HubError> {
        self.revision_info_opt(vendor, repo, revision, false)
    }

    /// [`revision_info`](Self::revision_info), optionally asking the API to
    /// expand each sibling with its blob metadata (`?blobs=true`), which is
    /// where the per-file `size` lives. Off by default: the expansion costs
    /// the host a blob lookup per file, and only [`Hub::file_sizes`] needs it.
    fn revision_info_opt(&self, vendor: &str, repo: &str, revision: &str, blobs: bool) -> Result<serde_json::Value, HubError> {
        let url = self.api_url(vendor, repo, revision);
        let url = if blobs { format!("{url}?blobs=true") } else { url };
        let resp = get_following_allowed_redirects(&url)?;
        if resp.status() == 404 {
            return Err(HubError::NotFound(format!("{vendor}/{repo}@{revision}")));
        }
        resp.into_body()
            .into_with_config()
            .limit(REVISION_INFO_MAX_BYTES)
            .read_json()
            .map_err(|e| HubError::BadResponse(e.to_string()))
    }
}

/// The largest revision listing [`HfHub::revision_info_opt`] reads. A model
/// repository's listing, blob metadata included, is kilobytes to a few
/// megabytes; a reply past this is refused instead of buffered.
const REVISION_INFO_MAX_BYTES: u64 = 64 << 20;

impl Default for HfHub {
    fn default() -> Self {
        Self::new()
    }
}

impl Hub for HfHub {
    fn resolve_revision(&self, vendor: &str, repo: &str, revision: &str) -> Result<String, HubError> {
        let info = self.revision_info(vendor, repo, revision)?;
        info.get("sha")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .ok_or_else(|| HubError::BadResponse("revision info missing \"sha\"".into()))
    }

    fn list_files(&self, vendor: &str, repo: &str, revision: &str) -> Result<Vec<String>, HubError> {
        let info = self.revision_info(vendor, repo, revision)?;
        let siblings = info
            .get("siblings")
            .and_then(|v| v.as_array())
            .ok_or_else(|| HubError::BadResponse("revision info missing \"siblings\"".into()))?;
        Ok(siblings.iter().filter_map(|s| s.get("rfilename").and_then(|v| v.as_str()).map(str::to_string)).collect())
    }

    fn file_sizes(&self, vendor: &str, repo: &str, revision: &str) -> Result<std::collections::BTreeMap<String, u64>, HubError> {
        let info = self.revision_info_opt(vendor, repo, revision, true)?;
        let siblings = info
            .get("siblings")
            .and_then(|v| v.as_array())
            .ok_or_else(|| HubError::BadResponse("revision info missing \"siblings\"".into()))?;
        Ok(siblings
            .iter()
            .filter_map(|s| {
                let name = s.get("rfilename").and_then(|v| v.as_str())?;
                // A plain file carries `size`; an LFS-backed one (every large
                // weight file) carries the authoritative size under `lfs`,
                // and its top-level `size` is the pointer file's. Prefer
                // `lfs.size` so a multi-GB shard is not reported as ~130
                // bytes.
                let size = s.get("lfs").and_then(|l| l.get("size")).and_then(serde_json::Value::as_u64).or_else(|| s.get("size").and_then(serde_json::Value::as_u64))?;
                Some((name.to_string(), size))
            })
            .collect())
    }

    fn read_file(&self, vendor: &str, repo: &str, revision: &str, file: &str) -> Result<Vec<u8>, HubError> {
        let url = self.resolve_url(vendor, repo, revision, file);
        let resp = get_following_allowed_redirects(&url)?;
        if resp.status() == 404 {
            return Err(HubError::NotFound(format!("{vendor}/{repo}@{revision}/{file}")));
        }
        let mut buf = Vec::new();
        resp.into_body().into_reader().read_to_end(&mut buf).map_err(|e| HubError::Network(e.to_string()))?;
        Ok(buf)
    }

    fn download(
        &self,
        vendor: &str,
        repo: &str,
        revision: &str,
        file: &str,
        dest: &Path,
        stop: &dyn Fn() -> bool,
        progress: &mut dyn FnMut(u64, Option<u64>),
    ) -> Result<(), HubError> {
        let url = self.resolve_url(vendor, repo, revision, file);
        let resp = get_following_allowed_redirects(&url)?;
        if resp.status() == 404 {
            return Err(HubError::NotFound(format!("{vendor}/{repo}@{revision}/{file}")));
        }
        let total = header(&resp, "Content-Length").and_then(|s| s.parse::<u64>().ok());
        // An LFS-backed file (every weight file) is checked against the digest
        // the host lists for it, so a corrupted transfer of the declared size
        // is refused like a short one; a plain file has none to check.
        let digest = lfs_sha256(&self.revision_info_opt(vendor, repo, revision, true)?, file);
        stream_to_file(resp.into_body().into_reader(), dest, total, digest.as_deref(), stop, progress).map_err(|e| transfer_error(&e, stop))
    }
}

/// The SHA-256 the revision listing (`?blobs=true`) records for `file`'s LFS
/// object, when it has one: a 64-digit lowercase hex digest. A plain (non-LFS)
/// file, or a value that is not such a digest, gives `None`.
fn lfs_sha256(info: &serde_json::Value, file: &str) -> Option<String> {
    let siblings = info.get("siblings")?.as_array()?;
    let entry = siblings.iter().find(|s| s.get("rfilename").and_then(serde_json::Value::as_str) == Some(file))?;
    let sha = entry.get("lfs")?.get("sha256")?.as_str()?;
    (sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))).then(|| sha.to_string())
}

/// GETs `url`, manually following redirects one hop at a time and refusing
/// any whose `Location` host is not [`host_is_allowed`]. `ureq`'s built-in
/// redirect handling has no host-inspection hook, so this loop exists
/// specifically to make an off-host redirect a hard error instead of a
/// silent follow.
///
/// With `max_redirects(0)`, `ureq` hands back a 3xx as `Ok(resp)` (its own
/// docs: "no redirects are followed and the response is always returned"),
/// and with `http_status_as_error(false)` a 4xx/5xx too: this function sorts
/// them itself, returning a 404 for the caller to report as not found and
/// any other failure status as a network error. An earlier version of this function
/// checked for the redirect ONLY in the `Err` arm, so it never actually
/// triggered: every redirect fell straight through `Ok(resp) => return
/// Ok(resp)` and handed the caller the 3xx response's OWN body (HF's
/// `resolve/<rev>/<file>` endpoint replies with a plain-text "Temporary
/// Redirect..." page) instead of ever fetching the real file. Caught by
/// actually running the auto-fetch acceptance test end to end against
/// `huggingface.co`, not by the (host-only) unit tests below.
fn get_following_allowed_redirects(url: &str) -> Result<HubResponse, HubError> {
    let agent: ureq::Agent = ureq::Agent::config_builder().max_redirects(0).http_status_as_error(false).build().into();
    let token = hf_token();
    let mut current = url.to_string();
    for _ in 0..10 {
        let mut req = agent.get(&current);
        // Every hop by this point has already passed `check_redirect_allowed`
        // (the very first request is to `self.base_url`, always
        // huggingface.co) -- the token never reaches a host outside
        // `ALLOWED_HOST_SUFFIXES`, so attaching it unconditionally here is
        // safe, and matches how `huggingface_hub` itself forwards auth
        // across the API -> CDN redirect (needed for a gated/private repo's
        // signed CDN URL to authorize at all).
        if let Some(t) = &token {
            req = req.header("Authorization", &format!("Bearer {t}"));
        }
        match req.call() {
            Ok(resp) if resp.status().is_redirection() => {
                let location = header(&resp, "Location").ok_or_else(|| HubError::BadResponse("redirect with no Location header".into()))?.to_string();
                let absolute = resolve_redirect_location(&current, &location)?;
                check_redirect_allowed(&absolute)?;
                current = absolute;
            }
            Ok(resp) if resp.status() == 404 || !(resp.status().is_client_error() || resp.status().is_server_error()) => return Ok(resp),
            // The status alone: the URL of a later hop is a signed CDN link, not for an error message.
            Ok(resp) => return Err(HubError::Network(format!("the hub replied http status {}", resp.status().as_u16()))),
            Err(e) => return Err(HubError::Network(e.to_string())),
        }
    }
    Err(HubError::Network(format!("too many redirects following {url}")))
}

/// A hub reply: the status and headers, and the body still to be read.
type HubResponse = ureq::http::Response<ureq::Body>;

/// `name`'s value in `resp`, when it is present and visible ASCII.
fn header<'a>(resp: &'a HubResponse, name: &str) -> Option<&'a str> {
    resp.headers().get(name).and_then(|v| v.to_str().ok())
}

/// Resolve a `Location` header against the URL that produced it, into an
/// absolute URL. HF's own `resolve/<rev>/<file>` -> CDN redirect is
/// ABSOLUTE-PATH relative (`/api/resolve-cache/...`, no scheme/host) per RFC
/// 7231 §7.1.2 -- with automatic redirect-following disabled, nothing
/// resolves that for us the way a browser or `curl -L` would, so this does:
/// an already-absolute `http(s)://` location is used as-is; an absolute-path
/// location (`/...`) resolves against `base`'s origin. Anything else
/// (relative-to-current-path, protocol-relative `//host/...`, etc.) is a
/// hard error rather than a guess -- HF has never sent brain anything else,
/// and guessing wrong here is exactly the kind of thing
/// [`check_redirect_allowed`] exists to not have to reason about.
fn resolve_redirect_location(base: &str, location: &str) -> Result<String, HubError> {
    if location.starts_with("http://") || location.starts_with("https://") {
        return Ok(location.to_string());
    }
    let Some(path) = location.strip_prefix('/') else {
        return Err(HubError::BadResponse(format!("unsupported relative redirect (not absolute-path): {location}")));
    };
    Ok(format!("{}/{path}", url_origin(base)?))
}

/// The host-allowlist check, pulled out as a pure function so it is testable
/// without a live server or a mock HTTP stack.
fn check_redirect_allowed(location: &str) -> Result<(), HubError> {
    let url = parse_url(location)?;
    // The hub token rides every hop: only https, and no credentials of the
    // location's own, which a server could use to make a URL read as one host
    // and connect to another.
    if url.scheme() != "https" || !url.username().is_empty() || url.password().is_some() {
        return Err(HubError::Network(format!("refused redirect to {location}: only plain https locations are followed")));
    }
    let host = url_host(location)?;
    if !host_is_allowed(&host) {
        return Err(HubError::Network(format!("refused off-host redirect to {host}")));
    }
    Ok(())
}

/// `url` parsed as an absolute http(s) URL.
fn parse_url(url: &str) -> Result<url::Url, HubError> {
    let parsed = url::Url::parse(url).map_err(|e| HubError::BadResponse(format!("redirect to an unparsable url {url}: {e}")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(HubError::BadResponse(format!("redirect to a non-http(s) url: {url}")));
    }
    Ok(parsed)
}

/// The host a URL connects to, parsed as the HTTP client parses it: a
/// `?`, `#`, `@` or `\\` cannot make a URL read as one host here and connect
/// to another.
fn url_host(url: &str) -> Result<String, HubError> {
    let parsed = parse_url(url)?;
    match parsed.host_str() {
        Some(host) if !host.is_empty() => Ok(host.to_ascii_lowercase()),
        _ => Err(HubError::BadResponse(format!("redirect url has no host: {url}"))),
    }
}

/// The `scheme://host[:port]` prefix of an absolute `http(s)://` URL.
fn url_origin(url: &str) -> Result<String, HubError> {
    let parsed = parse_url(url)?;
    url_host(url)?;
    Ok(parsed.origin().ascii_serialization())
}

/// An in-memory [`Hub`] for tests: no network, no filesystem beyond writing
/// the destination `download` is asked for. Every [`crate::plan`] test uses
/// this, never [`HfHub`].
#[derive(Default)]
pub struct FakeHub {
    // (vendor, repo, revision) -> file name -> bytes.
    files: std::collections::HashMap<(String, String, String), std::collections::HashMap<String, Vec<u8>>>,
}

impl FakeHub {
    pub fn new() -> FakeHub {
        FakeHub::default()
    }

    /// Registers one file's content under `vendor/repo@revision`. Repeated
    /// calls for the same repo/revision accumulate into one file listing.
    pub fn add_file(&mut self, vendor: &str, repo: &str, revision: &str, file: &str, bytes: impl Into<Vec<u8>>) -> &mut Self {
        self.files
            .entry((vendor.to_string(), repo.to_string(), revision.to_string()))
            .or_default()
            .insert(file.to_string(), bytes.into());
        self
    }

    /// The files of `vendor/repo` at `revision`: a branch name, or the commit [`Hub::resolve_revision`] pinned it to.
    fn repo(&self, vendor: &str, repo: &str, revision: &str) -> Result<&std::collections::HashMap<String, Vec<u8>>, HubError> {
        let revision = revision.strip_prefix(FAKE_COMMIT_PREFIX).unwrap_or(revision);
        self.files
            .get(&(vendor.to_string(), repo.to_string(), revision.to_string()))
            .ok_or_else(|| HubError::NotFound(format!("{vendor}/{repo}@{revision}")))
    }
}

/// What [`FakeHub`] calls the commit a branch points at: the branch name behind this prefix.
const FAKE_COMMIT_PREFIX: &str = "fake-sha-";

impl Hub for FakeHub {
    fn resolve_revision(&self, vendor: &str, repo: &str, revision: &str) -> Result<String, HubError> {
        self.repo(vendor, repo, revision)?;
        Ok(format!("{FAKE_COMMIT_PREFIX}{revision}"))
    }

    fn list_files(&self, vendor: &str, repo: &str, revision: &str) -> Result<Vec<String>, HubError> {
        Ok(self.repo(vendor, repo, revision)?.keys().cloned().collect())
    }

    fn file_sizes(&self, vendor: &str, repo: &str, revision: &str) -> Result<std::collections::BTreeMap<String, u64>, HubError> {
        // Real sizes of the real registered bytes -- the same numbers
        // `download` will actually stream, so a size-driven progress budget
        // tested here is tested against the truth, not against a placeholder.
        Ok(self.repo(vendor, repo, revision)?.iter().map(|(k, v)| (k.clone(), v.len() as u64)).collect())
    }

    fn read_file(&self, vendor: &str, repo: &str, revision: &str, file: &str) -> Result<Vec<u8>, HubError> {
        self.repo(vendor, repo, revision)?
            .get(file)
            .cloned()
            .ok_or_else(|| HubError::NotFound(format!("{vendor}/{repo}@{revision}/{file}")))
    }

    fn download(
        &self,
        vendor: &str,
        repo: &str,
        revision: &str,
        file: &str,
        dest: &Path,
        stop: &dyn Fn() -> bool,
        progress: &mut dyn FnMut(u64, Option<u64>),
    ) -> Result<(), HubError> {
        let bytes = self.read_file(vendor, repo, revision, file)?;
        stream_to_file(&bytes[..], dest, Some(bytes.len() as u64), None, stop, progress).map_err(|e| transfer_error(&e, stop))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Spec: an LFS-backed file's digest is read off the revision listing
    /// (`?blobs=true`), so a download can be checked against it; a plain file
    /// has none, and a malformed value is not taken as a digest.
    #[test]
    fn the_listing_gives_each_lfs_file_its_sha256() {
        let sha = "a".repeat(64);
        let info = serde_json::json!({"siblings": [
            {"rfilename": "config.json", "size": 120},
            {"rfilename": "model.safetensors", "size": 135, "lfs": {"size": 4000, "sha256": sha, "pointerSize": 135}},
            {"rfilename": "bad.bin", "lfs": {"size": 9, "sha256": "not-hex"}},
        ]});
        assert_eq!(lfs_sha256(&info, "model.safetensors").as_deref(), Some(sha.as_str()));
        assert_eq!(lfs_sha256(&info, "config.json"), None);
        assert_eq!(lfs_sha256(&info, "bad.bin"), None);
        assert_eq!(lfs_sha256(&info, "missing.bin"), None);
    }

    #[test]
    fn hf_token_prefers_the_env_var_over_the_token_file() {
        // Same save/mutate/assert/restore discipline as `default_root`'s own
        // test in `lib.rs` -- env vars are process-global, so a test touching
        // them must never leave a real value clobbered for whatever runs
        // next in this process.
        let orig = std::env::var_os("HF_TOKEN");
        unsafe {
            std::env::set_var("HF_TOKEN", "hf_from_env_var");
        }
        assert_eq!(hf_token().as_deref(), Some("hf_from_env_var"));

        unsafe {
            std::env::set_var("HF_TOKEN", "  ");
        }
        // A whitespace-only override must not be mistaken for "set" -- falls
        // through to the token-file lookup (which may itself be `None` on a
        // box with no `hf auth login`, and that's fine to assert either way
        // here since this test only pins the env-var branch's own emptiness
        // check, not the file fallback).
        assert_ne!(hf_token().as_deref(), Some("  "));

        unsafe {
            match orig {
                Some(v) => std::env::set_var("HF_TOKEN", v),
                None => std::env::remove_var("HF_TOKEN"),
            }
        }
    }

    /// The override is off by default (this crate's other host tests rely on
    /// exactly that), takes the published endpoint over `HF_ENDPOINT` when both
    /// are set, ignores a blank value, and widens [`host_is_allowed`] to
    /// exactly the one host it names - a subdomain of it, never a substring.
    #[test]
    fn the_published_endpoint_outranks_hf_endpoint_and_widens_the_allowlist() {
        let orig_hf = std::env::var_os("HF_ENDPOINT");
        unsafe {
            std::env::remove_var("HF_ENDPOINT");
        }
        publish_hub_endpoint(None);

        assert_eq!(hub_endpoint_override(), None);
        assert!(!host_is_allowed("hf-mirror.com"));
        assert_eq!(HfHub::new().base_url, "https://huggingface.co");

        unsafe {
            std::env::set_var("HF_ENDPOINT", "https://hf-mirror.com/");
        }
        assert_eq!(hub_endpoint_override().as_deref(), Some("https://hf-mirror.com"));
        assert!(host_is_allowed("hf-mirror.com"));
        assert!(host_is_allowed("cdn.hf-mirror.com"));
        assert!(!host_is_allowed("evilhf-mirror.com"));
        assert_eq!(HfHub::new().base_url, "https://hf-mirror.com");

        publish_hub_endpoint(Some("https://internal-mirror.example".to_string()));
        assert_eq!(hub_endpoint_override().as_deref(), Some("https://internal-mirror.example"), "the published endpoint must win over HF_ENDPOINT");

        publish_hub_endpoint(Some("   ".to_string()));
        assert_eq!(hub_endpoint_override().as_deref(), Some("https://hf-mirror.com"), "a blank endpoint must fall through to HF_ENDPOINT, not be treated as set");

        publish_hub_endpoint(None);
        unsafe {
            match orig_hf {
                Some(v) => std::env::set_var("HF_ENDPOINT", v),
                None => std::env::remove_var("HF_ENDPOINT"),
            }
        }
    }

    #[test]
    fn fake_hub_lists_and_reads_registered_files() {
        let mut hub = FakeHub::new();
        hub.add_file("Qwen", "Qwen3-0.6B", "main", "config.json", b"{}".to_vec());
        hub.add_file("Qwen", "Qwen3-0.6B", "main", "model.safetensors", vec![1, 2, 3]);

        let mut files = hub.list_files("Qwen", "Qwen3-0.6B", "main").unwrap();
        files.sort();
        assert_eq!(files, vec!["config.json".to_string(), "model.safetensors".to_string()]);
        assert_eq!(hub.read_file("Qwen", "Qwen3-0.6B", "main", "config.json").unwrap(), b"{}");
    }

    #[test]
    fn fake_hub_unknown_repo_is_not_found() {
        let hub = FakeHub::new();
        assert!(matches!(hub.list_files("nobody", "nothing", "main"), Err(HubError::NotFound(_))));
    }

    #[test]
    fn fake_hub_download_streams_to_dest() {
        let mut hub = FakeHub::new();
        hub.add_file("Qwen", "Qwen3-0.6B-GGUF", "main", "Qwen3-0.6B-Q8_0.gguf", vec![9, 9, 9]);
        let dir = brain_testutil::Scratch::dir("modelstore-hub-test-download");
        let dest = dir.join("Q8_0.gguf");
        hub.download("Qwen", "Qwen3-0.6B-GGUF", "main", "Qwen3-0.6B-Q8_0.gguf", &dest, &|| false, &mut |_, _| {}).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), vec![9, 9, 9]);
    }

    #[test]
    fn url_host_extracts_host_from_https_and_rejects_non_http() {
        assert_eq!(url_host("https://cdn-lfs.huggingface.co/repos/abc").unwrap(), "cdn-lfs.huggingface.co");
        assert_eq!(url_host("http://huggingface.co:443/x").unwrap(), "huggingface.co");
        assert!(url_host("ftp://evil.example/x").is_err());
        assert!(url_host("https://").is_err());
        // A host suffix in a query, a fragment or userinfo is not the host.
        for trick in ["https://evil.example?x.hf.co/", "https://evil.example#.huggingface.co/", "https://huggingface.co@evil.example/", "https://evil.example\\@huggingface.co/"] {
            assert!(check_redirect_allowed(trick).is_err(), "{trick}");
        }
        assert!(check_redirect_allowed("http://huggingface.co/x").is_err(), "the token never travels in plaintext");
    }

    #[test]
    fn redirect_allowlist_accepts_known_hosts_and_refuses_others() {
        assert!(check_redirect_allowed("https://huggingface.co/x").is_ok());
        assert!(check_redirect_allowed("https://cdn-lfs.huggingface.co/x").is_ok());
        assert!(check_redirect_allowed("https://cdn-lfs-us-1.huggingface.co/x").is_ok());
        // The newer Xet CDN backend (verified live -- see `host_is_allowed`'s
        // doc comment): a `hf.co` subdomain, not `huggingface.co`.
        assert!(check_redirect_allowed("https://us.aws.cdn.hf.co/xet-bridge-us/x").is_ok());
        assert!(check_redirect_allowed("https://cas-server.xethub.hf.co/v1/x").is_ok());
        assert!(check_redirect_allowed("https://evil.example/steal").is_err());
        assert!(check_redirect_allowed("https://huggingface.co.evil.example/x").is_err());
    }

    #[test]
    fn host_is_allowed_matches_the_bare_domain_and_any_subdomain_never_a_substring() {
        for domain in ["huggingface.co", "hf.co"] {
            assert!(host_is_allowed(domain), "{domain}");
            assert!(host_is_allowed(&format!("cdn.{domain}")), "cdn.{domain}");
            assert!(host_is_allowed(&format!("a.b.{domain}")), "a.b.{domain}");
        }
        // A substring match (no '.' separator) must NOT pass -- these are
        // attacker-registerable domains that merely CONTAIN the allowed name.
        assert!(!host_is_allowed("evilhuggingface.co"));
        assert!(!host_is_allowed("notahf.co"));
        assert!(!host_is_allowed("huggingface.co.evil.example"));
        assert!(!host_is_allowed("hf.co.evil.example"));
        assert!(!host_is_allowed("evil.example"));
    }

    #[test]
    fn resolve_redirect_location_keeps_an_already_absolute_url_as_is() {
        assert_eq!(
            resolve_redirect_location("https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/config.json", "https://cdn-lfs.huggingface.co/repos/x").unwrap(),
            "https://cdn-lfs.huggingface.co/repos/x"
        );
    }

    /// Regression for the real bug: HF's `resolve/<rev>/<file>` redirect is
    /// ABSOLUTE-PATH relative (no scheme/host), e.g.
    /// `/api/resolve-cache/models/Qwen/Qwen3-0.6B/<sha>/config.json?...` -
    /// verified against the actual live response. This must resolve onto the
    /// SAME origin as the request that produced it, not be rejected or
    /// mis-treated as a host.
    #[test]
    fn resolve_redirect_location_resolves_an_absolute_path_onto_the_request_origin() {
        let resolved = resolve_redirect_location(
            "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/config.json",
            "/api/resolve-cache/models/Qwen/Qwen3-0.6B/deadbeef/config.json?etag=%22abc%22",
        )
        .unwrap();
        assert_eq!(resolved, "https://huggingface.co/api/resolve-cache/models/Qwen/Qwen3-0.6B/deadbeef/config.json?etag=%22abc%22");
    }

    #[test]
    fn resolve_redirect_location_rejects_a_relative_to_current_path_location() {
        // Not absolute-path (no leading '/') and not an absolute URL -- HF
        // never sends this shape; refuse rather than guess a resolution.
        assert!(resolve_redirect_location("https://huggingface.co/a/b/resolve/main/config.json", "config.json").is_err());
    }

    #[test]
    fn resolve_redirect_location_still_enforces_the_allowlist_after_resolving() {
        // An absolute-path redirect resolves onto the CURRENT request's own
        // origin -- so if that origin were ever something other than an
        // allowed host, resolution must not be what launders it past
        // `check_redirect_allowed`, which runs on the resolved URL right
        // after this in `get_following_allowed_redirects`.
        let resolved = resolve_redirect_location("https://evil.example/x", "/y").unwrap();
        assert!(check_redirect_allowed(&resolved).is_err());
    }
}
