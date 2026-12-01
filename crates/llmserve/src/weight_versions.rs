// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving every version of a policy that is trained online, whole
// weights included, without a request ever decoding across a version change, for its clients. If your team needs
// expertise in serving a model while it trains then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Versions of a policy's whole weights served beside the base, for a run that trains every weight and so has no
//! adapter to offer ([`crate::adapter_registry`] is the path of one that has).
//!
//! A version is a model of its own. [`WeightVersions::publish`] takes a checkpoint directory the trainer wrote
//! (the snapshot), asks the [`WeightHost`] for a resident that serves it under the version's id
//! (`<published id>:v<N>`, an adapter-shaped reference so every client that follows adapter ids follows these), and
//! registers it with the executor. Everything the discipline needs follows from that being a separate model:
//!
//! * **No request decodes across a version.** A request is routed to a model id when it is accepted; the executor
//!   keeps a withdrawn model until its last accepted job is done ([`Executor::unregister`]), so a request that began
//!   on version N finishes on N while N+1 is already listed, and a request accepted after the publication is
//!   answered by N+1 or by whichever version it named.
//! * **Replies name their version.** The resident answers every request with the version's [`AdapterIdentity`]
//!   (id, weight digest, version, and the run's lineage), the same record an adapter reply carries, so a client
//!   reads `policy_version` where it does for an adapter.
//! * **A KV block is never reused across versions.** Each resident builds an instance of its own, with its own paged
//!   pool and prefix cache, keyed by the version's id: there is no shared structure for a block of one version to
//!   be found in by another.
//! * **Retention.** At most the `retain` a publication names are served; publishing past it withdraws the oldest. Its
//!   instance goes when its last job is done ([`residency`]'s retirement), and the snapshot files go when the
//!   resident is dropped ([`Snapshot`]).
//!
//! The price of the separation is that a version holds a copy of the weights beside the trainer's own, in the tier
//! the trainer saved them in (what the family's checkpoint export keeps: a bf16 run is served in bf16, never
//! widened). A server and a trainer that shared one canonical parameter store would hold none; this module is the
//! seam such a store would plug into ([`WeightHost`] builds the resident from whatever the snapshot names).

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use residency::{AdapterIdentity, Executor, PolicyLineage, ResidentModel};

/// A checkpoint directory a version is served from. The directory is removed when the last holder lets go: the
/// resident serving it holds one for as long as it lives, so files are never taken from under a model that may still
/// be rebuilt from them.
#[derive(Debug)]
pub struct Snapshot {
    dir: PathBuf,
}

impl Snapshot {
    /// Take ownership of the directory `dir`.
    pub fn own(dir: PathBuf) -> Arc<Snapshot> {
        Arc::new(Snapshot { dir })
    }

    pub fn path(&self) -> &Path {
        &self.dir
    }

    /// The identity of the weights in the snapshot: the digest of its one `.safetensors` file, or of the digests of
    /// all of them in name order.
    fn digest(&self) -> Result<String, String> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&self.dir)
            .map_err(|e| format!("{}: {e}", self.dir.display()))?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        files.sort();
        let digest = |path: &Path| brain_modelstore::fetch::file_digest(path).map_err(|e| format!("{}: {e}", path.display()));
        match files.as_slice() {
            [] => Err(format!("{}: the snapshot holds no weights (.safetensors)", self.dir.display())),
            [only] => digest(only),
            many => {
                let listing = many.iter().map(|path| Ok(format!("{}:{}\n", path.file_name().unwrap_or_default().to_string_lossy(), digest(path)?))).collect::<Result<String, String>>()?;
                Ok(format!("sha256:{}", brain_modelstore::fetch::bytes_digest(listing.as_bytes())))
            }
        }
    }
}

impl Drop for Snapshot {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

/// What builds the resident that serves a snapshot: the one thing that differs between families.
pub trait WeightHost: Send + Sync {
    /// The model that serves the checkpoint in `snapshot` under the id `identity` names, every reply naming
    /// `identity`. It holds `snapshot` for as long as it lives.
    ///
    /// # Errors
    ///
    /// The checkpoint is not one this host serves.
    fn weights_model(&self, snapshot: Arc<Snapshot>, identity: AdapterIdentity) -> Result<Arc<dyn ResidentModel>, String>;
}

/// Where a published version comes from, named by the run that trained it: what its lineage records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Provenance {
    pub run: String,
    pub epoch: u64,
    pub update: u32,
    /// The digest of the base checkpoint the run started from.
    pub base_digest: String,
}

/// The version numbering and retention of one published id.
#[derive(Default)]
struct Line {
    /// The digest and number of the newest version: publishing the same weights again keeps their number, so a run
    /// resumed from the weights it last published offers nothing new.
    newest: Option<(String, u64)>,
    /// The ids of the versions served, oldest first.
    served: VecDeque<String>,
}

/// The versions of whole weights a server offers, by published id.
pub struct WeightVersions {
    host: Arc<dyn WeightHost>,
    executor: Executor,
    lines: Mutex<HashMap<String, Line>>,
}

impl WeightVersions {
    /// Versions served on `executor`, the one `host`'s residents are registered with.
    pub fn new(host: Arc<dyn WeightHost>, executor: Executor) -> WeightVersions {
        WeightVersions { host, executor, lines: Mutex::new(HashMap::new()) }
    }

    /// The id version `version` of `id` is served under: `id:v<version>`.
    pub fn version_id(id: &str, version: u64) -> String {
        format!("{id}:v{version}")
    }

    /// Serve the weights in `snapshot` as the next version of `id` (`<vendor>/<repo>:<owner>:<name>`), and withdraw the
    /// versions beyond `retain` (at least one); returns the identity every reply from the version names. The version is
    /// listed, and takes requests, when this returns. Weights the newest version already holds are not served again:
    /// their identity is returned and `snapshot` is released.
    ///
    /// # Errors
    ///
    /// `id` does not make an adapter-shaped version id, the snapshot holds no weights, or the host cannot serve
    /// them; the versions served before stay served and unchanged.
    pub fn publish(&self, id: &str, snapshot: Arc<Snapshot>, provenance: Option<Provenance>, retain: usize) -> Result<AdapterIdentity, String> {
        let digest = snapshot.digest()?;
        // Held across the whole publication: two publications of one id are ordered, and a version's number is its
        // place in that order.
        let mut lines = self.lines.lock().unwrap_or_else(|e| e.into_inner());
        let line = lines.entry(id.to_string()).or_default();
        if let Some((newest, version)) = &line.newest {
            if *newest == digest {
                let served = line.served.back().ok_or_else(|| format!("{id}: version {version} is no longer served"))?;
                return self.executor.served_adapter(served).ok_or_else(|| format!("{served} is not listed"));
            }
        }
        let version = line.newest.as_ref().map_or(1, |(_, version)| version + 1);
        let versioned = Self::version_id(id, version);
        if !brain_modelref::ModelRef::parse(&versioned).is_ok_and(|r| r.adapter().is_some()) {
            return Err(format!("{id} does not make a served version id: <vendor>/<repo>:<owner>:<name>, as the server offers an adapter, without its tag (got {versioned})"));
        }
        let lineage = provenance.map(|p| PolicyLineage { run: p.run, epoch: p.epoch, update: p.update, base_digest: p.base_digest, adapter_digest: digest.clone() });
        let identity = AdapterIdentity { id: versioned.clone(), digest: digest.clone(), version, lineage };
        let model = self.host.weights_model(snapshot, identity.clone()).map_err(|e| format!("serving {versioned}: {e}"))?;
        self.executor.register(model);
        line.newest = Some((digest, version));
        line.served.push_back(versioned);
        while line.served.len() > retain.max(1) {
            if let Some(oldest) = line.served.pop_front() {
                self.executor.unregister(&oldest);
            }
        }
        Ok(identity)
    }

    /// The identity of the newest version of `id`, when one is served.
    pub fn newest(&self, id: &str) -> Option<AdapterIdentity> {
        let lines = self.lines.lock().unwrap_or_else(|e| e.into_inner());
        let newest = lines.get(id)?.served.back()?;
        self.executor.served_adapter(newest)
    }

    /// The ids of the versions of `id` served now, oldest first.
    pub fn served(&self, id: &str) -> Vec<String> {
        self.lines.lock().unwrap_or_else(|e| e.into_inner()).get(id).map(|line| line.served.iter().cloned().collect()).unwrap_or_default()
    }
}
