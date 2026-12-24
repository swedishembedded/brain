// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements distributed training jobs that launchers can
// start on any number of machines for its clients. If your team needs expertise
// in multi-node training runtimes or cluster job contracts, you can procure our
// services by sending an email to info@swedishembedded.com.

//! One distributed training job: the plan every rank is given, and the group
//! it joins.
//!
//! A launcher (a scheduler, a batch system, or a test) starts one process per
//! rank with the same [`JobPlan`], the same secret file, and a different rank. The plan is the
//! agreement the processes make before any tensor moves: it names the job, the
//! world size, the parallelism grid and the coordinator. Every rank sends the
//! plan's exact bytes when it joins, so a process started with a different
//! world size, grid or job cannot silently take part in someone else's
//! collective - the coordinator refuses it and says why.
//!
//! The plan is deliberately a value the launcher writes, not something brain
//! reads from a scheduler: brain stays runnable under plain `srun`, a batch
//! script or a single process, and neither Slurm nor any other scheduler is a
//! dependency of this crate.
//!
//! Transport failures are bounded: the handshake and every collective op carry
//! a timeout from the plan, so a rank that dies cannot block its peers forever.
//! A peer that fails validation receives an explicit abort with the reason
//! instead of waiting for a result that will never arrive.

use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use sha2::{Digest as _, Sha256};

use crate::collective::{Collective, CollectiveError, CollectiveFuture, Payload, TransportReport};
use crate::devcollective::{CollectivePath, JobCollective};
use crate::grid::Grid;
use crate::netcollective::{GroupHello, NetworkCollective};
use crate::ringcollective::RingCollective;
use crate::sealedwire::JobSecret;

/// How long a rank waits for its peers to join, when the plan does not say.
pub const DEFAULT_HANDSHAKE_TIMEOUT_MS: u64 = 120_000;

/// How long one collective op may block on a peer, when the plan does not say.
pub const DEFAULT_OP_TIMEOUT_MS: u64 = 600_000;

/// A distributed training job as its launcher describes it to every rank.
///
/// One plan is written once per job and handed to every process unchanged; the
/// rank is the only per-process part and travels separately ([`JobContext`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobPlan {
    /// The job's durable identity, as the launcher names it.
    pub job: String,
    /// How many ranks the job has.
    pub world_size: usize,
    /// Tensor-parallel group size.
    pub tp: usize,
    /// Pipeline-parallel group size.
    pub pp: usize,
    /// Data-parallel group size; `tp * cp * pp * dp` must equal `world_size`.
    pub dp: usize,
    /// Context-parallel group size (`1`, the default a plan leaves out, for none).
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub cp: usize,
    /// Expert-parallel group size: how many of the `dp * cp` replicas of each
    /// tensor/pipeline slot split the experts between them (`1`, the default a
    /// plan leaves out, for every replica holding every expert). Must divide `dp * cp`.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub ep: usize,
    /// Where rank 0 binds and every other rank connects (`host:port`).
    pub coordinator: String,
    /// How long the group waits for every rank to join.
    pub handshake_timeout_ms: u64,
    /// How long one collective op may wait on a peer.
    pub op_timeout_ms: u64,
    /// Where gradients are reduced: on the device when every rank can
    /// (`auto`, the default a plan leaves out), always through the host star
    /// (`host`), or on the device or not at all (`device`).
    #[serde(default, skip_serializing_if = "CollectivePath::is_auto")]
    pub collectives: CollectivePath,
    /// The cap, in MiB, of a packed gradient bucket on the device path:
    /// tensors below it are reduced together from flat buffers, larger ones
    /// where they live; `0` packs nothing. Every rank reduces the same layout,
    /// which is why it is part of the plan.
    #[serde(default = "default_bucket_mib", skip_serializing_if = "is_default_bucket_mib")]
    pub bucket_mib: u32,
    /// What the data-parallel group shards across its ranks ([`crate::zero::Sharding`]): nothing (`replicated`, the
    /// default a plan leaves out), the optimizer state (`optimizer`), or the optimizer state and the reduced gradients
    /// (`gradients`). Every rank must shard alike, which is why it is part of the plan.
    #[serde(default, skip_serializing_if = "crate::zero::Sharding::is_replicated")]
    pub sharding: crate::zero::Sharding,
    /// How the host transport sums a reduction ([`HostReduce`]): through the coordinator star (`star`, the default a
    /// plan leaves out) or around a ring of neighbour connections (`ring`). The two sum in different orders, so every
    /// rank must reduce alike, which is why it is part of the plan.
    #[serde(default, skip_serializing_if = "HostReduce::is_star")]
    pub host_reduce: HostReduce,
}

/// The host transport's topology for a job's payload ops (reductions, gathers, broadcasts).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostReduce {
    /// Every rank's payload through rank 0 ([`NetworkCollective`]), summed in rank order.
    #[default]
    Star,
    /// Each rank sealed to its two neighbours ([`RingCollective`], formed over the star), moving `2 (world - 1) /
    /// world` of the payload per rank whatever the world size; sums in the ring's fixed order.
    Ring,
}

impl HostReduce {
    fn is_star(&self) -> bool {
        *self == HostReduce::Star
    }
}

/// The bucket cap a plan that names none uses: none. Packing copies every small tensor into its bucket and back one
/// copy at a time, and on a Qwen3-4B LoRA step (504 tensors, 132 MB, 4 GH200 ranks) that cost more than it saved:
/// every cap from 4 to 128 MiB reduced slower than the tensors reduced as one NCCL group where they live (the sweep
/// is in the distributed-execution ledger's Measured section). A cap pays once the packing is one gather kernel.
pub const DEFAULT_BUCKET_MIB: u32 = 0;

fn default_bucket_mib() -> u32 {
    DEFAULT_BUCKET_MIB
}

fn one() -> usize {
    1
}

fn is_one(n: &usize) -> bool {
    *n == 1
}

fn is_default_bucket_mib(mib: &u32) -> bool {
    *mib == DEFAULT_BUCKET_MIB
}

impl JobPlan {
    /// The plan for a job.
    pub fn new(job: impl Into<String>, world_size: usize, coordinator: impl Into<String>) -> JobPlan {
        JobPlan {
            job: job.into(),
            world_size,
            tp: 1,
            pp: 1,
            dp: world_size.max(1),
            cp: 1,
            ep: 1,
            coordinator: coordinator.into(),
            handshake_timeout_ms: DEFAULT_HANDSHAKE_TIMEOUT_MS,
            op_timeout_ms: DEFAULT_OP_TIMEOUT_MS,
            collectives: CollectivePath::Auto,
            bucket_mib: DEFAULT_BUCKET_MIB,
            sharding: crate::zero::Sharding::Replicated,
            host_reduce: HostReduce::Star,
        }
    }

    /// The plan as every rank must receive it: the bytes compared at join.
    pub fn identity(&self) -> String {
        serde_json::to_string(self).expect("a job plan is plain data")
    }

    /// The rank-to-coordinate grid the plan describes.
    pub fn grid(&self) -> Grid {
        Grid::new(self.tp, self.pp, self.dp).with_cp(self.cp).with_ep(self.ep)
    }

    /// Check what every rank relies on before starting: a non-empty job,
    /// a grid whose dimensions multiply to the world size and whose expert
    /// size divides its replicas, a coordinator that
    /// can be dialled, and non-zero timeouts.
    pub fn validate(&self) -> Result<(), String> {
        if self.job.trim().is_empty() {
            return Err("a job plan names no job".into());
        }
        if self.world_size == 0 {
            return Err(format!("job {:?} has no ranks", self.job));
        }
        if self.tp == 0 || self.cp == 0 || self.pp == 0 || self.dp == 0 || self.ep == 0 {
            return Err(format!("job {:?} has a zero-sized parallelism dimension", self.job));
        }
        let product = self.tp.saturating_mul(self.cp).saturating_mul(self.pp).saturating_mul(self.dp);
        if product != self.world_size {
            let cp = if self.cp == 1 { String::new() } else { format!(" x cp={}", self.cp) };
            return Err(format!(
                "job {:?} is tp={}{cp} x pp={} x dp={} ({product} ranks) but declares world_size {}",
                self.job, self.tp, self.pp, self.dp, self.world_size
            ));
        }
        self.grid().check().map_err(|e| format!("job {:?}: {e}", self.job))?;
        if !self.coordinator.contains(':') {
            return Err(format!("job {:?} coordinator {:?} is not host:port", self.job, self.coordinator));
        }
        if self.handshake_timeout_ms == 0 || self.op_timeout_ms == 0 {
            return Err(format!("job {:?} asks for a zero timeout", self.job));
        }
        Ok(())
    }

    /// Read a plan a launcher wrote.
    pub fn read(path: &Path) -> Result<JobPlan, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
        let plan: JobPlan = serde_json::from_slice(&bytes).map_err(|e| format!("parsing {}: {e}", path.display()))?;
        plan.validate()?;
        Ok(plan)
    }

    /// Write a plan so a launcher can hand the same bytes to every rank,
    /// durably ([`checkpoint::st::write_durable`]): a reader sees the whole
    /// file or none of it, after a process kill or a power loss alike.
    pub fn write(&self, path: &Path) -> Result<(), String> {
        self.validate()?;
        let mut body = serde_json::to_vec_pretty(self).map_err(|e| format!("serialising the job plan: {e}"))?;
        body.push(b'\n');
        checkpoint::st::write_durable(path, &body).map_err(|e| format!("writing {}: {e}", path.display()))
    }

    fn handshake_timeout(&self) -> Duration {
        Duration::from_millis(self.handshake_timeout_ms)
    }

    fn op_timeout(&self) -> Duration {
        Duration::from_millis(self.op_timeout_ms)
    }
}

/// This process's part of a job: the plan every rank shares, the secret that
/// proves membership, and the rank it is.
#[derive(Clone, Debug)]
pub struct JobContext {
    plan: JobPlan,
    secret: JobSecret,
    rank: usize,
}

impl JobContext {
    /// The context of `rank` in `plan`, refusing a rank the plan does not have.
    pub fn new(plan: JobPlan, secret: JobSecret, rank: usize) -> Result<JobContext, String> {
        plan.validate()?;
        if rank >= plan.world_size {
            return Err(format!("rank {rank} is outside job {:?}'s {} ranks", plan.job, plan.world_size));
        }
        Ok(JobContext { plan, secret, rank })
    }

    /// The context a launcher asked for: the plan file and the secret file it
    /// handed every rank ([`JobSecret::read`]).
    pub fn from_plan_file(path: &Path, rank: usize, secret: &Path) -> Result<JobContext, String> {
        JobContext::new(JobPlan::read(path)?, JobSecret::read(secret)?, rank)
    }

    /// The plan every rank was given.
    pub fn plan(&self) -> &JobPlan {
        &self.plan
    }

    /// This process's rank.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// The grid coordinate this rank owns.
    pub fn coord(&self) -> crate::grid::Coord {
        self.plan.grid().coord(self.rank)
    }

    /// Join the job's collective, or say why the group could not be formed.
    ///
    /// Rank 0 binds the coordinator address and waits for every other rank;
    /// every other rank dials it. Each connection first proves the job secret
    /// both ways and is sealed with keys of its own (`crate::sealedwire`), so
    /// a host without the secret can neither join nor read the traffic. Both
    /// sides then exchange the plan's identity, so a rank started with a
    /// different plan is refused with the mismatch rather than joining the
    /// wrong collective.
    pub fn collective(&self) -> Result<NetworkCollective, CollectiveError> {
        let hello = GroupHello { plan: self.plan.identity(), world: self.plan.world_size, rank: self.rank };
        if self.rank == 0 {
            let listener = std::net::TcpListener::bind(&self.plan.coordinator)
                .map_err(|e| CollectiveError::Transport(format!("job {:?} rank 0 cannot bind {}: {e}", self.plan.job, self.plan.coordinator)))?;
            NetworkCollective::coordinator(&listener, &hello, &self.secret, self.plan.handshake_timeout(), self.plan.op_timeout())
        } else {
            NetworkCollective::worker(&hello, &self.plan.coordinator, &self.secret, self.plan.handshake_timeout(), self.plan.op_timeout())
        }
    }
}

impl JobContext {
    /// [`Self::collective`], wrapped so gradient reductions run on the card
    /// over a device collective when every rank can, as the plan's
    /// `collectives` field allows ([`JobCollective`]). Forming the device group
    /// waits on the plan's handshake timeout, each device reduction on its op
    /// timeout.
    pub fn job_collective(&self) -> Result<JobCollective<HostGroup>, CollectiveError> {
        Ok(JobCollective::new(self.host_group()?, self.plan.collectives, self.plan.handshake_timeout(), self.plan.op_timeout()).with_bucket_bytes(u64::from(self.plan.bucket_mib) << 20))
    }

    /// The host transport the plan's `host_reduce` selects: the star ([`Self::collective`]) alone, or a ring formed
    /// over it. A ring rank listens on the address of its own interface toward the coordinator (the one its
    /// neighbours reach it by on the job's network) and connects within the plan's handshake timeout.
    pub fn host_group(&self) -> Result<HostGroup, CollectiveError> {
        let star = self.collective()?;
        match self.plan.host_reduce {
            HostReduce::Star => Ok(HostGroup::Star(star)),
            HostReduce::Ring => {
                let listener = self.ring_listener().map_err(|e| CollectiveError::Transport(format!("job {:?} rank {}: a ring listener: {e}", self.plan.job, self.rank)))?;
                let ring = RingCollective::form(&star, self.rank, listener, &self.secret, self.plan.handshake_timeout(), self.plan.op_timeout())?;
                Ok(HostGroup::Ring { ring: Box::new(ring), star })
            }
        }
    }

    /// A listener on this host's address toward the coordinator, any free port: the route a connected datagram
    /// socket picks (no packet is sent) names the interface the other ranks reach this one through.
    fn ring_listener(&self) -> io::Result<std::net::TcpListener> {
        use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs, UdpSocket};
        let coordinator = self.plan.coordinator.to_socket_addrs()?.next().ok_or_else(|| io::Error::other(format!("coordinator {:?} resolves to nothing", self.plan.coordinator)))?;
        let unspecified = if coordinator.is_ipv4() { IpAddr::V4(Ipv4Addr::UNSPECIFIED) } else { IpAddr::V6(Ipv6Addr::UNSPECIFIED) };
        let probe = UdpSocket::bind((unspecified, 0))?;
        probe.connect(coordinator)?;
        std::net::TcpListener::bind((probe.local_addr()?.ip(), 0))
    }
}

/// A job's host transport as its plan selects it ([`HostReduce`]). A ring keeps the star it was formed over open for
/// the job's life, so rank 0's coordinator sees no member leave; every op after forming runs on the ring.
#[derive(Debug)]
pub enum HostGroup {
    /// The coordinator star.
    Star(NetworkCollective),
    /// A ring, and the star it was formed over (the ring boxed: its two sealed streams would size every star too).
    Ring { ring: Box<RingCollective>, star: NetworkCollective },
}

impl HostGroup {
    fn ops(&self) -> &dyn Collective {
        match self {
            HostGroup::Star(star) => star,
            HostGroup::Ring { ring, .. } => &**ring,
        }
    }
}

impl Collective for HostGroup {
    fn world_size(&self) -> usize {
        self.ops().world_size()
    }
    fn transport(&self) -> TransportReport {
        self.ops().transport()
    }
    fn all_reduce<'a>(&'a self, rank: usize, local: Payload) -> CollectiveFuture<'a, Payload> {
        self.ops().all_reduce(rank, local)
    }
    fn all_gather<'a>(&'a self, rank: usize, local: Payload) -> CollectiveFuture<'a, Payload> {
        self.ops().all_gather(rank, local)
    }
    fn reduce_scatter<'a>(&'a self, rank: usize, local: Payload) -> CollectiveFuture<'a, Payload> {
        self.ops().reduce_scatter(rank, local)
    }
    fn broadcast<'a>(&'a self, rank: usize, local: Payload, root: usize) -> CollectiveFuture<'a, Payload> {
        self.ops().broadcast(rank, local, root)
    }
    /// Always through the star: an all-to-all moves distinct parts between every pair, which a ring would only
    /// relay hop by hop, and the star's coordinator regroups them in one pass.
    fn all_to_all_v<'a>(&'a self, rank: usize, parts: Vec<Payload>) -> CollectiveFuture<'a, Vec<Payload>> {
        match self {
            HostGroup::Star(star) | HostGroup::Ring { star, .. } => star.all_to_all_v(rank, parts),
        }
    }
    /// Breaks both: the ring's neighbours fail at once, and the star's coordinator sees the member go.
    fn abort(&self, why: &str) {
        if let HostGroup::Ring { ring, star } = self {
            ring.abort(why);
            star.abort(why);
        } else {
            self.ops().abort(why);
        }
    }
}

// ---- the committed checkpoint of a distributed job -------------------------

/// One file a commit names: its role, its path relative to the checkpoint
/// directory, and the digest of its bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommitFile {
    /// What the file is for ("weights", "state", "config", ...).
    pub role: String,
    /// The file's path inside the checkpoint directory.
    pub path: String,
    /// Its exact length in bytes.
    pub len: u64,
    /// `sha256:<hex>` of its bytes.
    pub sha256: String,
}

/// One committed checkpoint generation of a distributed job.
///
/// The manifest is written once, atomically, by rank 0 after the files it
/// names are durable: a step is committed when and only when its manifest
/// exists. A crash before the rename leaves the previous generation the newest
/// one, and a reader that finds a manifest verifies every file against it
/// rather than trusting a directory listing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointCommit {
    /// The job this checkpoint belongs to.
    pub job: String,
    /// The plan identity every rank ran under.
    pub plan: String,
    /// The global optimizer step committed.
    pub step: u32,
    /// How many ranks committed it.
    pub world_size: usize,
    /// Every file the commit is made of.
    pub files: Vec<CommitFile>,
}

impl CheckpointCommit {
    /// Measure `files` (role, path relative to `dir`) and build the manifest.
    pub fn build(job: &str, plan: &str, step: u32, world_size: usize, dir: &Path, files: &[(&str, &Path)]) -> io::Result<CheckpointCommit> {
        if files.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "a checkpoint commit names no files"));
        }
        let mut entries = Vec::with_capacity(files.len());
        for (role, path) in files {
            let relative = path.strip_prefix(dir).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, format!("{} is not inside {}", path.display(), dir.display())))?;
            let relative = relative.to_string_lossy().into_owned();
            if relative.split('/').any(|part| part == "..") {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{} leaves the checkpoint directory", path.display())));
            }
            let (len, sha256) = file_digest(path)?;
            entries.push(CommitFile { role: (*role).to_string(), path: relative, len, sha256 });
        }
        entries.sort_by_key(|entry| entry.role.clone());
        Ok(CheckpointCommit { job: job.to_string(), plan: plan.to_string(), step, world_size, files: entries })
    }

    /// Write the manifest as `commit-<step>.json`, durable before its name
    /// exists ([`checkpoint::st::write_durable`]).
    pub fn write(&self, dir: &Path) -> io::Result<PathBuf> {
        let path = dir.join(format!("commit-{:08}.json", self.step));
        let mut body = serde_json::to_vec_pretty(self).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        body.push(b'\n');
        checkpoint::st::write_durable(&path, &body)?;
        Ok(path)
    }

    /// The commit a manifest file names, verified against its own content.
    pub fn read(path: &Path) -> Result<CheckpointCommit, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
        let commit: CheckpointCommit = serde_json::from_slice(&bytes).map_err(|e| format!("parsing {}: {e}", path.display()))?;
        if commit.files.is_empty() {
            return Err(format!("{} names no files", path.display()));
        }
        Ok(commit)
    }

    /// The newest committed generation in `dir`, if any. A temporary manifest
    /// left by a crashed commit is not a generation.
    pub fn latest(dir: &Path) -> io::Result<Option<CheckpointCommit>> {
        Ok(committed(dir)?.into_iter().next())
    }

    /// Whether this commit belongs to a rank that runs under `plan` with
    /// `world_size`: the same job, plan bytes and world.
    pub fn compatible_with(&self, job: &str, plan: &str, world_size: usize) -> bool {
        self.job == job && self.plan == plan && self.world_size == world_size
    }

    /// Check every named file exists with the length and digest the manifest
    /// records. A commit that fails this must not be resumed from.
    pub fn verify(&self, dir: &Path) -> Result<(), String> {
        for file in &self.files {
            let path = dir.join(&file.path);
            let (len, sha256) = file_digest(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            if len != file.len {
                return Err(format!("{} is {len} bytes, the commit records {}", path.display(), file.len));
            }
            if sha256 != file.sha256 {
                return Err(format!("{} hashes to {sha256}, the commit records {}", path.display(), file.sha256));
            }
        }
        Ok(())
    }
}

/// Every committed generation in `dir`, newest step first.
pub fn committed(dir: &Path) -> io::Result<Vec<CheckpointCommit>> {
    let mut commits = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(step) = name.strip_prefix("commit-").and_then(|rest| rest.strip_suffix(".json")) else { continue };
        if step.parse::<u32>().is_err() {
            continue;
        }
        if let Ok(commit) = CheckpointCommit::read(&entry.path()) {
            commits.push(commit);
        }
    }
    commits.sort_by_key(|commit| std::cmp::Reverse(commit.step));
    Ok(commits)
}

/// The length and `sha256:<hex>` of a file, streamed.
fn file_digest(path: &Path) -> io::Result<(u64, String)> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    let mut len = 0u64;
    loop {
        let n = match file.read(&mut buffer) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        hasher.update(&buffer[..n]);
        len += n as u64;
    }
    Ok((len, format!("sha256:{}", hex::encode(hasher.finalize()))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_must_describe_a_grid_that_covers_its_world() {
        let mut plan = JobPlan::new("run", 4, "127.0.0.1:7000");
        assert_eq!(plan.grid().world_size(), 4);
        plan.dp = 3;
        let err = plan.validate().expect_err("3 x 1 x 1 is not four ranks");
        assert!(err.contains("world_size 4"), "{err}");
    }

    /// Context and expert parallelism are left out of a plan that does not use
    /// them, so every existing plan keeps the identity its ranks compare.
    #[test]
    fn a_plan_without_context_or_expert_parallelism_keeps_its_identity() {
        let plan = JobPlan::new("run", 2, "127.0.0.1:7000");
        assert!(!plan.identity().contains("\"cp\"") && !plan.identity().contains("\"ep\""), "{}", plan.identity());
        let old = r#"{"job":"run","world_size":2,"tp":1,"pp":1,"dp":2,"coordinator":"127.0.0.1:7000","handshake_timeout_ms":1,"op_timeout_ms":1}"#;
        let read: JobPlan = serde_json::from_str(old).unwrap();
        assert_eq!((read.cp, read.ep), (1, 1));
        let mut ep = plan.clone();
        ep.ep = 2;
        assert!(ep.identity().contains(r#""ep":2"#), "{}", ep.identity());
        assert_ne!(ep.identity(), plan.identity(), "ranks that disagree on the expert layout are refused at join");
    }

    #[test]
    fn a_plan_counts_context_ranks_and_needs_an_expert_size_that_divides_its_replicas() {
        let mut plan = JobPlan::new("run", 8, "127.0.0.1:7000");
        plan.dp = 4;
        plan.cp = 2;
        plan.validate().unwrap();
        assert_eq!(plan.grid().world_size(), 8);
        plan.ep = 8;
        plan.validate().unwrap();
        plan.ep = 3;
        let err = plan.validate().expect_err("3 does not divide 4 x 2 replicas");
        assert!(err.contains("ep=3"), "{err}");
        plan.ep = 1;
        plan.cp = 3;
        let err = plan.validate().expect_err("1 x 3 x 1 x 4 is not 8 ranks");
        assert!(err.contains("cp=3") && err.contains("world_size 8"), "{err}");
    }

    #[test]
    fn a_rank_outside_the_world_is_refused() {
        let plan = JobPlan::new("run", 2, "127.0.0.1:7000");
        let err = JobContext::new(plan, crate::sealedwire::JobSecret::random(), 2).expect_err("rank 2 of a two-rank job");
        assert!(err.contains("outside"), "{err}");
    }

    /// A plan that leaves the collective path out is `auto`, and an `auto`
    /// plan's identity is the bytes it had before the field existed.
    #[test]
    fn a_plan_without_a_collective_path_is_auto_and_keeps_its_identity() {
        let plan = JobPlan::new("run", 2, "127.0.0.1:7000");
        assert!(!plan.identity().contains("collectives"), "{}", plan.identity());
        let old = r#"{"job":"run","world_size":2,"tp":1,"pp":1,"dp":2,"coordinator":"127.0.0.1:7000","handshake_timeout_ms":1,"op_timeout_ms":1}"#;
        assert_eq!(serde_json::from_str::<JobPlan>(old).unwrap().collectives, CollectivePath::Auto);
        let mut host = plan.clone();
        host.collectives = CollectivePath::Host;
        assert!(host.identity().contains(r#""collectives":"host""#), "{}", host.identity());
        assert_ne!(host.identity(), plan.identity(), "ranks that disagree on the path are refused at join");
        assert!(serde_json::from_str::<JobPlan>(&old.replace("}", r#","collectives":"nccl"}"#)).is_err());
    }

    /// A loopback address free when asked: rank 0 binds it again as the job's coordinator.
    fn free_address() -> String {
        std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string()
    }

    /// A plan selects the host reduction's topology: one that leaves it out reduces through the star and keeps the
    /// bytes it had before the field existed; `ring` is part of the identity every rank compares at join; and a ring
    /// job's ranks sum in the ring's order, not the star's.
    #[test]
    fn a_plan_selects_the_ring_for_its_host_reductions() {
        let plan = JobPlan::new("run", 3, "127.0.0.1:7000");
        assert!(!plan.identity().contains("host_reduce"), "{}", plan.identity());
        let old = r#"{"job":"run","world_size":2,"tp":1,"pp":1,"dp":2,"coordinator":"127.0.0.1:7000","handshake_timeout_ms":1,"op_timeout_ms":1}"#;
        assert_eq!(serde_json::from_str::<JobPlan>(old).unwrap().host_reduce, HostReduce::Star);
        assert!(serde_json::from_str::<JobPlan>(&old.replace("}", r#","host_reduce":"tree"}"#)).is_err());
        let mut ring = plan.clone();
        ring.host_reduce = HostReduce::Ring;
        assert!(ring.identity().contains(r#""host_reduce":"ring""#), "{}", ring.identity());
        assert_ne!(ring.identity(), plan.identity(), "ranks that disagree on the topology are refused at join");

        // Element 0 of each rank: 1, 1e8, -1e8. The star sums in rank order, (1 + 1e8) - 1e8 = 0 in f32; the ring
        // starts chunk 0 at rank 1, (1e8 - 1e8) + 1 = 1.
        let reduce = |topology: HostReduce| -> Vec<f32> {
            let mut plan = JobPlan::new("ring", 3, free_address());
            plan.host_reduce = topology;
            plan.handshake_timeout_ms = 60_000;
            plan.op_timeout_ms = 60_000;
            let secret = crate::sealedwire::JobSecret::random();
            let handles: Vec<_> = (0..3)
                .map(|rank| {
                    let context = JobContext::new(plan.clone(), secret.clone(), rank).unwrap();
                    std::thread::spawn(move || {
                        let group = context.job_collective().unwrap();
                        let local = [1.0f32, 1e8, -1e8][rank];
                        let summed = pollster::block_on(group.all_reduce(rank, Payload::f32(vec![local, rank as f32, 0.5]))).unwrap();
                        assert_eq!(summed.data[1..], [3.0, 1.5], "rank {rank}");
                        summed.data[0]
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        };
        assert_eq!(reduce(HostReduce::Star), vec![0.0; 3]);
        assert_eq!(reduce(HostReduce::Ring), vec![1.0; 3]);
    }

    #[test]
    fn a_plan_round_trips_through_its_file() {
        let dir = std::env::temp_dir().join(format!("brain-job-plan-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("plan.json");
        let plan = JobPlan::new("run", 2, "127.0.0.1:7000");
        plan.write(&path).unwrap();
        assert_eq!(JobPlan::read(&path).unwrap(), plan);
        std::fs::remove_dir_all(&dir).ok();
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("brain-commit-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_commit_is_the_generation_a_reader_verifies() {
        let dir = scratch("commit");
        let weights = dir.join("weights.safetensors");
        std::fs::write(&weights, b"weights-v1").unwrap();
        let plan = JobPlan::new("run", 2, "127.0.0.1:7000");
        let commit = CheckpointCommit::build("run", &plan.identity(), 4, 2, &dir, &[("weights", &weights)]).unwrap();
        commit.write(&dir).unwrap();
        assert_eq!(CheckpointCommit::latest(&dir).unwrap().as_ref(), Some(&commit));
        commit.verify(&dir).unwrap();
        assert!(commit.compatible_with("run", &plan.identity(), 2));
        assert!(!commit.compatible_with("other", &plan.identity(), 2));
        assert!(!commit.compatible_with("run", &plan.identity(), 3));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_crashed_commit_leaves_the_previous_generation_and_a_tampered_file_is_refused() {
        let dir = scratch("crash");
        let weights = dir.join("weights.safetensors");
        std::fs::write(&weights, b"weights-v1").unwrap();
        let plan = JobPlan::new("run", 1, "127.0.0.1:7000");
        let first = CheckpointCommit::build("run", &plan.identity(), 4, 1, &dir, &[("weights", &weights)]).unwrap();
        first.write(&dir).unwrap();

        // A commit that died before its rename is not a generation.
        std::fs::write(dir.join("commit-00000005.json.tmp"), b"{not json").unwrap();
        assert_eq!(CheckpointCommit::latest(&dir).unwrap().unwrap().step, 4);

        // A newer generation whose file no longer matches is not resumable.
        std::fs::write(&weights, b"weights-v2").unwrap();
        let second = CheckpointCommit::build("run", &plan.identity(), 5, 1, &dir, &[("weights", &weights)]).unwrap();
        second.write(&dir).unwrap();
        assert_eq!(CheckpointCommit::latest(&dir).unwrap().unwrap().step, 5);
        std::fs::write(&weights, b"weights-v3").unwrap();
        assert!(second.verify(&dir).is_err());
        // The older generation's file is gone as well, so neither is resumable.
        assert!(first.verify(&dir).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
