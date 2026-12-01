// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements distributed training runtimes that keep
// gradient traffic on the accelerator interconnect for its clients. If your
// team needs expertise in multi-node collectives and their failure semantics,
// you can procure our services by sending an email to info@swedishembedded.com.

//! A distributed job's collective with a device-resident gradient path.
//!
//! [`JobCollective`] wraps the job's sealed host transport (the coordinator
//! star every rank joined with the job secret). Its payload ops are the host
//! transport's, unchanged: small scalars such as a step's token count or an
//! evaluation broadcast. Its [`Collective::all_reduce_device`] reduces
//! gradients where they live, on the card, over a device collective (NCCL),
//! so a data-parallel step stages none of them through host memory.
//!
//! The device collective is formed on the first device reduction, by
//! [`rendezvous`] over the host transport: every rank states whether it can
//! take part, rank 0 creates the rendezvous id and broadcasts it over the
//! sealed channel - so only holders of the job secret ever see it - and every
//! rank joins with it and reports whether it did. Only when every rank joined
//! does any rank use it; otherwise every rank reduces through the host star,
//! and each says why, once. A plan that asks for [`CollectivePath::Device`]
//! fails instead of falling back.
//!
//! Every device reduction is waited for within the plan's op timeout, so a
//! peer that dies mid-reduction is an error on the surviving ranks (and the
//! communicator is aborted), not a hang.
//!
//! Reproducibility: every rank receives the same reduced bytes from the device
//! all-reduce (NCCL computes each element once and distributes it), so the
//! replicas stay bit-identical. The sum is not the host star's rank-ordered
//! sum, and NCCL may pick another algorithm for another world size, topology or
//! library version, so a device run is not bitwise comparable with a host run;
//! for a fixed world, card set and library it repeats bit for bit (measured by
//! `crates/model/tests/it/nccl_job.rs`, not a guarantee NCCL documents).

use std::sync::Mutex;
use std::time::Duration;

use gpu_core::devgroup::RankGroup;
use gpu_core::{CollectiveDtype, CollectiveId, DeviceBuffer, Gpu};
use serde::{Deserialize, Serialize};

use crate::collective::{Collective, CollectiveError, CollectiveFuture, CollectiveResult, Payload};

/// Which transport a distributed job reduces its gradients over; the plan's
/// `collectives` field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CollectivePath {
    /// On the device when every rank can, otherwise through the host star,
    /// saying why.
    #[default]
    Auto,
    /// Always through the host star.
    Host,
    /// On the device, or the job fails.
    Device,
}

impl CollectivePath {
    /// Whether this is the default, which a plan file leaves out.
    pub fn is_auto(&self) -> bool {
        *self == CollectivePath::Auto
    }
}

fn flag(ok: bool) -> f32 {
    if ok {
        1.0
    } else {
        0.0
    }
}

/// The ranks whose gathered flag is not set.
fn unset(flags: &[f32]) -> Vec<usize> {
    flags.iter().enumerate().filter(|(_, f)| **f != 1.0).map(|(r, _)| r).collect()
}

/// The id as the payload rank 0 broadcasts: a presence flag, then one byte per
/// element (exact in fp32).
fn encode(id: Option<&CollectiveId>) -> Vec<f32> {
    match id {
        Some(id) => std::iter::once(1.0).chain(id.0.iter().map(|&b| b as f32)).collect(),
        None => vec![0.0],
    }
}

/// The inverse of [`encode`], refusing anything it could not have produced.
fn decode(data: &[f32]) -> CollectiveResult<Option<CollectiveId>> {
    let malformed = || CollectiveError::Transport(format!("the rendezvous id rank 0 sent is malformed ({} values)", data.len()));
    match data.split_first() {
        Some((&0.0, [])) => Ok(None),
        Some((&1.0, bytes)) if bytes.len() == CollectiveId::BYTES => {
            let mut id = [0u8; CollectiveId::BYTES];
            for (out, &v) in id.iter_mut().zip(bytes) {
                if !(0.0..=255.0).contains(&v) || v.fract() != 0.0 {
                    return Err(malformed());
                }
                *out = v as u8;
            }
            Ok(Some(CollectiveId(id)))
        }
        _ => Err(malformed()),
    }
}

/// Form a device collective over the ranks of `host`, or agree on why not.
///
/// `local` is whether this rank could take part. Rank 0 calls `make_id` and
/// sends the id over `host` (the job's authenticated channel); every rank then
/// calls `join` with it. Every rank returns the same verdict: `Ok(Ok(group))`
/// only when every rank joined, `Ok(Err(reason))` when any could not (a group
/// this rank did form is dropped), and `Err` when `host` itself failed.
pub fn rendezvous<G>(
    host: &dyn Collective,
    rank: usize,
    local: Result<(), String>,
    make_id: impl FnOnce() -> Result<CollectiveId, String>,
    join: impl FnOnce(&CollectiveId) -> Result<G, String>,
) -> CollectiveResult<Result<G, String>> {
    let ready = pollster::block_on(host.all_gather(rank, Payload::f32(vec![flag(local.is_ok())])))?.data;
    if let Err(why) = local {
        return Ok(Err(why));
    }
    let missing = unset(&ready);
    if !missing.is_empty() {
        return Ok(Err(format!("rank(s) {missing:?} cannot use a device collective")));
    }
    let mut make_error = None;
    let offer = if rank == 0 {
        match make_id() {
            Ok(id) => encode(Some(&id)),
            Err(e) => {
                make_error = Some(e);
                encode(None)
            }
        }
    } else {
        Vec::new()
    };
    let sent = pollster::block_on(host.broadcast(rank, Payload::f32(offer), 0))?.data;
    let Some(id) = decode(&sent)? else {
        return Ok(Err(make_error.map_or_else(|| "rank 0 could not create the rendezvous id".to_string(), |e| format!("rank 0 could not create the rendezvous id: {e}"))));
    };
    let joined = join(&id);
    let joins = pollster::block_on(host.all_gather(rank, Payload::f32(vec![flag(joined.is_ok())])))?.data;
    let failed = unset(&joins);
    Ok(match joined {
        Err(e) => Err(format!("joining the device collective: {e}")),
        Ok(_) if !failed.is_empty() => Err(format!("rank(s) {failed:?} could not join the device collective")),
        Ok(group) => Ok(group),
    })
}

/// What a [`JobCollective`] has settled on for device reductions.
enum DevicePath {
    Undecided,
    Device(Box<RankGroup>),
    Host,
}

/// A job's collective: payload ops over the sealed host transport, gradient
/// reductions on the device when every rank can (module documentation).
pub struct JobCollective<C: Collective> {
    host: C,
    path: CollectivePath,
    join_timeout: Duration,
    op_timeout: Duration,
    device: Mutex<DevicePath>,
    /// The cap of a packed gradient bucket, in bytes (`0`: every tensor reduced where it lives).
    bucket_bytes: u64,
    /// The bucket layout of the last reduction and its flat buffers, kept for the next one: a training run reduces
    /// the same tensors every step, so the buffers are allocated once.
    buckets: Mutex<Vec<Buckets>>,
    /// What [`Collective::abort`] needs while another thread holds `device` inside an op: the device group's aborter
    /// once it is formed, and the reason once the group was aborted (a group formed after that is aborted at once).
    aborting: Mutex<Aborting>,
}

#[derive(Default)]
struct Aborting {
    aborter: Option<gpu_core::CommAborter>,
    why: Option<String>,
}

/// A bucket layout and the flat buffers of its packed buckets, for one element type and set of tensor sizes.
struct Buckets {
    dtype: CollectiveDtype,
    counts: Vec<u64>,
    slots: Vec<crate::gradbucket::Slot>,
    flats: Vec<DeviceBuffer>,
}

impl<C: Collective> JobCollective<C> {
    /// Wrap the job's host transport; `join_timeout` bounds forming the device
    /// collective and `op_timeout` every device reduction.
    pub fn new(host: C, path: CollectivePath, join_timeout: Duration, op_timeout: Duration) -> JobCollective<C> {
        JobCollective { host, path, join_timeout, op_timeout, device: Mutex::new(DevicePath::Undecided), bucket_bytes: 0, buckets: Mutex::new(Vec::new()), aborting: Mutex::default() }
    }

    /// Pack device reductions into flat buckets of at most `bytes` of gradient ([`crate::gradbucket::plan`]); `0`
    /// reduces every tensor where it lives. Every rank must use the same cap.
    pub fn with_bucket_bytes(mut self, bytes: u64) -> JobCollective<C> {
        self.bucket_bytes = bytes;
        self
    }

    /// Reduce `bufs` over `group`, packed into buckets: small tensors are copied into their bucket's flat buffer, the
    /// flat buffers and the large tensors are reduced as one group, and the packed tensors are copied back.
    fn reduce_bucketed(&self, group: &RankGroup, gpu: &Gpu, bufs: &[(&DeviceBuffer, u64)], dtype: CollectiveDtype, scale: f32) -> Result<(), String> {
        use crate::gradbucket::Slot;
        let width = dtype.bytes();
        // A copy moves whole 32-bit words, so a packed member starts on one: bf16 members start on an even element.
        let align = 4 / width;
        let counts: Vec<u64> = bufs.iter().map(|(_, n)| *n).collect();
        let mut cache = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
        let at = match cache.iter().position(|b| b.dtype == dtype && b.counts == counts) {
            Some(at) => at,
            None => {
                let slots = crate::gradbucket::plan(&counts, self.bucket_bytes / width, align);
                let flats = slots
                    .iter()
                    .filter_map(|s| match s {
                        Slot::Packed { elems, .. } => Some(gpu.storage((elems * width).div_ceil(4))),
                        Slot::InPlace(_) => None,
                    })
                    .collect();
                // A run reduces one or two layouts (one per gradient type); keep a few, never grow without bound.
                if cache.len() >= 4 {
                    cache.remove(0);
                }
                cache.push(Buckets { dtype, counts, slots, flats });
                cache.len() - 1
            }
        };
        let buckets = &cache[at];
        let packed = || {
            buckets
                .slots
                .iter()
                .filter_map(|s| match s {
                    Slot::Packed { members, .. } => Some(members),
                    Slot::InPlace(_) => None,
                })
                .zip(&buckets.flats)
        };
        let words = |count: u64| (count * width).div_ceil(4) * 4;
        for (members, flat) in packed() {
            for &(index, offset, count) in members {
                gpu.copy_to(bufs[index].0, 0, gpu, flat, offset * width, words(count));
            }
        }
        let mut flat = packed().map(|(_, flat)| flat);
        let units: Vec<(&DeviceBuffer, u64)> = buckets
            .slots
            .iter()
            .map(|s| match s {
                Slot::InPlace(index) => bufs[*index],
                Slot::Packed { elems, .. } => (flat.next().expect("one flat buffer per packed bucket"), *elems),
            })
            .collect();
        group.all_reduce_sum(&units, dtype, scale)?;
        for (members, flat) in packed() {
            for &(index, offset, count) in members {
                gpu.copy_to(flat, offset * width, gpu, bufs[index].0, 0, words(count));
            }
        }
        group.wait(self.op_timeout)
    }

    /// Who reduces device gradients: the device library's name (`"nccl"`),
    /// `"host"` once the ranks settled on the host star, `None` before the first
    /// device reduction decided it.
    pub fn device_provider(&self) -> Option<&'static str> {
        match &*self.device.lock().unwrap_or_else(|e| e.into_inner()) {
            DevicePath::Undecided => None,
            DevicePath::Device(group) => Some(group.provider()),
            DevicePath::Host => Some("host"),
        }
    }

    /// Settle the path on the first device reduction (every rank calls it at
    /// the same point of the step, so the rendezvous lines up).
    fn decide(&self, rank: usize, gpu: &Gpu) -> CollectiveResult<DevicePath> {
        if self.path == CollectivePath::Host {
            eprintln!("brain: rank {rank}: gradients reduce through the host star (the job plan asks for host collectives)");
            return Ok(DevicePath::Host);
        }
        let world = self.host.world_size();
        let verdict = rendezvous(&self.host, rank, RankGroup::supported(gpu), || RankGroup::id(gpu), |id| RankGroup::join(gpu, id, world, rank, self.join_timeout))?;
        match verdict {
            Ok(group) => {
                eprintln!("brain: rank {rank}: gradients reduce on the device over {} ({world} ranks)", group.provider());
                // Every operation is bounded by the op timeout on the card, not only when a wait is made for it: a rank
                // whose thread is blocked on the card behind a collective a lost peer never completes (a read of its
                // result, a full stream) would otherwise wait forever.
                if let Err(why) = group.bound_in_flight(self.op_timeout) {
                    eprintln!("brain: rank {rank}: a device collective is bounded by the op timeout only when it is waited for: {why}");
                }
                // A rank that fails ends the group's operations on every card at once ([`Collective::abort`]).
                let mut aborting = self.aborting.lock().unwrap_or_else(|e| e.into_inner());
                aborting.aborter = group.aborter();
                if let (Some(abort), Some(why)) = (&aborting.aborter, &aborting.why) {
                    abort(why);
                }
                drop(aborting);
                Ok(DevicePath::Device(Box::new(group)))
            }
            Err(why) if self.path == CollectivePath::Device => Err(CollectiveError::Transport(format!("the job plan asks for device collectives, but {why}"))),
            Err(why) => {
                eprintln!("brain: rank {rank}: gradients reduce through the host star ({why})");
                Ok(DevicePath::Host)
            }
        }
    }
}

impl<C: Collective> Collective for JobCollective<C> {
    fn world_size(&self) -> usize {
        self.host.world_size()
    }

    /// The host transport's, with the device reductions as this group settled them ([`Self::device_provider`]):
    /// `None` until the first device reduction decided where gradients are summed.
    fn transport(&self) -> crate::collective::TransportReport {
        crate::collective::TransportReport { reductions: self.device_provider(), ..self.host.transport() }
    }

    /// Aborts the device group, when one was formed, without waiting for the thread inside one of its operations
    /// (the operation then ends with `why`), and breaks the host transport.
    fn abort(&self, why: &str) {
        let mut aborting = self.aborting.lock().unwrap_or_else(|e| e.into_inner());
        aborting.why.get_or_insert_with(|| why.to_string());
        if let Some(abort) = &aborting.aborter {
            abort(why);
        }
        drop(aborting);
        self.host.abort(why);
    }

    /// On the device group once the ranks formed one: a step's scalars (its token count, an evaluation's result)
    /// then cost an NCCL round of microseconds instead of a sealed host-star round trip. Before that, through the
    /// host star.
    fn all_reduce<'a>(&'a self, rank: usize, local: Payload) -> CollectiveFuture<'a, Payload> {
        Box::pin(async move {
            {
                let path = self.device.lock().unwrap_or_else(|e| e.into_inner());
                if let DevicePath::Device(group) = &*path {
                    if let Some(out) = device_all_reduce(group, &local, self.op_timeout)? {
                        return Ok(out);
                    }
                }
            }
            self.host.all_reduce(rank, local).await
        })
    }

    fn all_gather<'a>(&'a self, rank: usize, local: Payload) -> CollectiveFuture<'a, Payload> {
        self.host.all_gather(rank, local)
    }

    fn reduce_scatter<'a>(&'a self, rank: usize, local: Payload) -> CollectiveFuture<'a, Payload> {
        self.host.reduce_scatter(rank, local)
    }

    /// On the device group once the ranks formed one, like [`Collective::all_reduce`] here.
    fn broadcast<'a>(&'a self, rank: usize, local: Payload, root: usize) -> CollectiveFuture<'a, Payload> {
        Box::pin(async move {
            {
                let path = self.device.lock().unwrap_or_else(|e| e.into_inner());
                if let DevicePath::Device(group) = &*path {
                    if let Some(out) = device_broadcast(group, rank, &local, root, self.op_timeout)? {
                        return Ok(out);
                    }
                }
            }
            self.host.broadcast(rank, local, root).await
        })
    }

    fn all_reduce_device<'a>(&'a self, rank: usize, gpu: &'a Gpu, bufs: &'a [(&'a DeviceBuffer, u64)], dtype: CollectiveDtype, scale: f32) -> CollectiveFuture<'a, bool> {
        Box::pin(async move {
            let mut path = self.device.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(*path, DevicePath::Undecided) {
                *path = self.decide(rank, gpu)?;
            }
            match &*path {
                DevicePath::Device(group) => {
                    self.reduce_bucketed(group, gpu, bufs, dtype, scale).map_err(CollectiveError::Transport)?;
                    Ok(true)
                }
                _ => Ok(false),
            }
        })
    }

    fn reduce_scatter_device<'a>(&'a self, rank: usize, gpu: &'a Gpu, send: &'a DeviceBuffer, recv: &'a DeviceBuffer, count: u64, dtype: CollectiveDtype, scale: f32) -> CollectiveFuture<'a, bool> {
        Box::pin(async move { self.on_device(rank, gpu, |group| group.reduce_scatter(send, recv, count, dtype, scale)) })
    }

    fn all_gather_device<'a>(&'a self, rank: usize, gpu: &'a Gpu, send: &'a DeviceBuffer, recv: &'a DeviceBuffer, count: u64, dtype: CollectiveDtype) -> CollectiveFuture<'a, bool> {
        Box::pin(async move { self.on_device(rank, gpu, |group| group.all_gather(send, recv, count, dtype)) })
    }

    fn all_to_all_v<'a>(&'a self, rank: usize, parts: Vec<Payload>) -> CollectiveFuture<'a, Vec<Payload>> {
        self.host.all_to_all_v(rank, parts)
    }

    fn all_to_all_v_device<'a>(
        &'a self,
        rank: usize,
        gpu: &'a Gpu,
        send: &'a DeviceBuffer,
        send_splits: &'a [(u64, u64)],
        recv: &'a DeviceBuffer,
        recv_splits: &'a [(u64, u64)],
        dtype: CollectiveDtype,
    ) -> CollectiveFuture<'a, bool> {
        Box::pin(async move { self.on_device(rank, gpu, |group| group.all_to_all_v(send, send_splits, recv, recv_splits, dtype)) })
    }

    fn settle_device<'a>(&'a self, _rank: usize, _gpu: &'a Gpu) -> CollectiveFuture<'a, ()> {
        Box::pin(async move {
            match &*self.device.lock().unwrap_or_else(|e| e.into_inner()) {
                DevicePath::Device(group) => group.wait(self.op_timeout).map_err(CollectiveError::Transport),
                _ => Ok(()),
            }
        })
    }
}

impl<C: Collective> JobCollective<C> {
    /// Enqueue `op` on the device group (settling the path on first use); `false` when the ranks settled on the host
    /// star. The op is stream-ordered and not waited for: [`Collective::settle_device`] waits, within the op timeout.
    fn on_device(&self, rank: usize, gpu: &Gpu, op: impl FnOnce(&RankGroup) -> Result<(), String>) -> CollectiveResult<bool> {
        let mut path = self.device.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*path, DevicePath::Undecided) {
            *path = self.decide(rank, gpu)?;
        }
        match &*path {
            DevicePath::Device(group) => {
                op(group).map_err(CollectiveError::Transport)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

/// The fp32 slot one rank's scalars travel in over the device group: length, element type, then up to 62 values. A
/// longer payload takes the host path, on every rank alike.
const SCALAR_SLOT: usize = 64;

/// The index of `dtype` in [`gpu_core::select::Dtype::ALL`], exact in fp32.
fn dtype_code(dtype: gpu_core::select::Dtype) -> f32 {
    gpu_core::select::Dtype::ALL.iter().position(|d| *d == dtype).unwrap_or(usize::MAX >> 40) as f32
}

/// Upload `data` to a fresh buffer of the group's card.
fn upload(group: &RankGroup, data: &[f32]) -> DeviceBuffer {
    let buf = group.gpu().storage(data.len().max(1) as u64);
    if !data.is_empty() {
        group.gpu().write_f32(&buf, data);
    }
    buf
}

/// Run `ops` on the group, wait for them within `timeout`, and read `n` values of `buf` back.
fn settle_read(group: &RankGroup, buf: &DeviceBuffer, n: usize, timeout: Duration, ops: Result<(), String>) -> CollectiveResult<Vec<f32>> {
    ops.and_then(|()| group.wait(timeout)).map_err(CollectiveError::Transport)?;
    Ok(if n == 0 { Vec::new() } else { group.gpu().read(buf, n) })
}

/// [`Collective::all_reduce`] over the device group, as ONE device round: every rank's length, type and values are
/// gathered, each rank checks them as the host star does and sums them in rank order, so every rank computes the same
/// bytes; `None` when the payload is too long for this path (every rank sees every length, so all agree).
fn device_all_reduce(group: &RankGroup, local: &Payload, timeout: Duration) -> CollectiveResult<Option<Payload>> {
    let world = group.world();
    let n = local.data.len();
    // A step's scalars are a few values; a longer payload is a gradient, which has its own device path.
    if n > SCALAR_SLOT - 2 {
        return Ok(None);
    }
    let mut mine = vec![0f32; SCALAR_SLOT];
    mine[0] = n as f32;
    mine[1] = dtype_code(local.dtype);
    mine[2..2 + n].copy_from_slice(&local.data);
    let send = upload(group, &mine);
    let all = group.gpu().storage((SCALAR_SLOT * world) as u64);
    let slots = settle_read(group, &all, SCALAR_SLOT * world, timeout, group.all_gather(&send, &all, SCALAR_SLOT as u64, CollectiveDtype::F32))?;
    let first = &slots[..SCALAR_SLOT];
    let mut sum = vec![0f32; first[0] as usize];
    for (rank, slot) in slots.chunks(SCALAR_SLOT).enumerate() {
        if slot[0] > (SCALAR_SLOT - 2) as f32 {
            // Another rank's payload is too long for a slot: every rank sees it and all take the host path.
            return Ok(None);
        }
        if slot[1] != first[1] {
            let named = |code: f32| gpu_core::select::Dtype::ALL.get(code as usize).copied().unwrap_or(local.dtype);
            return Err(CollectiveError::DtypeMismatch { rank, expected: named(first[1]), got: named(slot[1]) });
        }
        if slot[0] != first[0] {
            return Err(CollectiveError::LengthMismatch { rank, expected: first[0] as usize, got: slot[0] as usize });
        }
        for (s, v) in sum.iter_mut().zip(&slot[2..]) {
            *s += v;
        }
    }
    Ok(Some(Payload::new(local.dtype, sum)))
}

/// [`Collective::broadcast`] over the device group, as ONE device round of a fixed slot carrying the root's length,
/// type and values, so a rank that passed nothing knows what it receives; `None` when the root's payload is too long
/// for a slot (every rank learns that from the slot itself).
fn device_broadcast(group: &RankGroup, rank: usize, local: &Payload, root: usize, timeout: Duration) -> CollectiveResult<Option<Payload>> {
    crate::collective::check_rank(root, group.world())?;
    let mut mine = vec![0f32; SCALAR_SLOT];
    if rank == root {
        let n = local.data.len();
        mine[0] = n.min(SCALAR_SLOT - 1) as f32;
        mine[1] = dtype_code(local.dtype);
        if n <= SCALAR_SLOT - 2 {
            mine[2..2 + n].copy_from_slice(&local.data);
        }
    }
    let buf = upload(group, &mine);
    let slot = settle_read(group, &buf, SCALAR_SLOT, timeout, group.broadcast(&buf, SCALAR_SLOT as u64, CollectiveDtype::F32, root))?;
    let n = slot[0] as usize;
    if n > SCALAR_SLOT - 2 {
        return Ok(None);
    }
    let dtype = gpu_core::select::Dtype::ALL.get(slot[1] as usize).copied().unwrap_or(local.dtype);
    Ok(Some(Payload::new(dtype, slot[2..2 + n].to_vec())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HostCollective;

    /// Run `body(rank)` on one thread per rank and collect the results in rank order.
    fn ranks<T: Send>(world: usize, body: impl Fn(usize) -> T + Sync) -> Vec<T> {
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..world).map(|r| s.spawn({
                let body = &body;
                move || body(r)
            })).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    fn one_rank() -> HostCollective {
        std::sync::Arc::into_inner(HostCollective::new(1)).expect("a fresh group has one owner")
    }

    fn id(byte: u8) -> CollectiveId {
        let mut bytes = [0u8; CollectiveId::BYTES];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = byte.wrapping_add(i as u8);
        }
        CollectiveId(bytes)
    }

    #[test]
    fn every_rank_joins_with_the_id_rank_zero_made() {
        let host = HostCollective::new(3);
        let joined = ranks(3, |r| rendezvous(&*host, r, Ok(()), || Ok(id(200)), |got| Ok(got.clone())).unwrap());
        for got in joined {
            assert_eq!(got.unwrap(), id(200));
        }
    }

    #[test]
    fn a_rank_that_cannot_take_part_sends_every_rank_to_the_host() {
        let host = HostCollective::new(3);
        let made = std::sync::atomic::AtomicBool::new(false);
        let out = ranks(3, |r| {
            let local = if r == 2 { Err("no CUDA card".to_string()) } else { Ok(()) };
            rendezvous(&*host, r, local, || {
                made.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(id(1))
            }, |_| Ok(()))
            .unwrap()
        });
        assert_eq!(out[2], Err("no CUDA card".to_string()));
        for r in [0, 1] {
            assert!(out[r].as_ref().unwrap_err().contains("[2]"), "{:?}", out[r]);
        }
        assert!(!made.into_inner(), "no id is created when a rank cannot use it");
    }

    #[test]
    fn a_failed_id_or_join_anywhere_is_every_rank_s_fallback() {
        let host = HostCollective::new(2);
        let out = ranks(2, |r| rendezvous(&*host, r, Ok(()), || Err("bootstrap failed".to_string()), |_| Ok(())).unwrap());
        for o in &out {
            assert!(o.as_ref().unwrap_err().contains("rank 0 could not create"), "{o:?}");
        }
        let host = HostCollective::new(2);
        let out = ranks(2, |r| rendezvous(&*host, r, Ok(()), || Ok(id(7)), |_| if r == 1 { Err("timed out".to_string()) } else { Ok(()) }).unwrap());
        assert!(out[0].as_ref().unwrap_err().contains("[1]"), "{:?}", out[0]);
        assert!(out[1].as_ref().unwrap_err().contains("timed out"), "{:?}", out[1]);
    }

    #[test]
    fn a_malformed_id_payload_is_refused() {
        assert_eq!(decode(&encode(Some(&id(9)))).unwrap(), Some(id(9)));
        assert_eq!(decode(&encode(None)).unwrap(), None);
        assert!(decode(&[1.0, 2.0]).is_err());
        let mut bad = encode(Some(&id(9)));
        bad[5] = 256.0;
        assert!(decode(&bad).is_err());
        bad[5] = 1.5;
        assert!(decode(&bad).is_err());
    }

    #[test]
    fn a_plan_that_asks_for_the_host_never_forms_a_device_group() {
        let job = JobCollective::new(one_rank(), CollectivePath::Host, Duration::from_secs(1), Duration::from_secs(1));
        assert_eq!(job.device_provider(), None);
        let gpu = gpu_core::Gpu::new_cpu(&[]);
        let buf = gpu.storage(4);
        let bufs = [(&buf, 4u64)];
        assert!(!pollster::block_on(job.all_reduce_device(0, &gpu, &bufs, CollectiveDtype::F32, 1.0)).unwrap());
        assert_eq!(job.device_provider(), Some("host"));
    }

    #[test]
    fn a_plan_that_requires_the_device_fails_where_there_is_none() {
        let job = JobCollective::new(one_rank(), CollectivePath::Device, Duration::from_secs(1), Duration::from_secs(1));
        let gpu = gpu_core::Gpu::new_cpu(&[]);
        let buf = gpu.storage(4);
        let bufs = [(&buf, 4u64)];
        let err = pollster::block_on(job.all_reduce_device(0, &gpu, &bufs, CollectiveDtype::F32, 1.0)).unwrap_err();
        assert!(err.to_string().contains("asks for device collectives"), "{err}");
        let auto = JobCollective::new(one_rank(), CollectivePath::Auto, Duration::from_secs(1), Duration::from_secs(1));
        assert!(!pollster::block_on(auto.all_reduce_device(0, &gpu, &bufs, CollectiveDtype::F32, 1.0)).unwrap());
        assert_eq!(auto.device_provider(), Some("host"));
    }
}
