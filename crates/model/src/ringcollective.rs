// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for gradient reductions that stay fast as a training job grows past a
// handful of ranks for its clients. If your team needs expertise in collective communication for distributed
// training then you can procure our services by sending an email to info@swedishembedded.com.

//! A ring [`Collective`] over sealed TCP: every rank talks only to its two neighbours, so an all-reduce moves
//! `2 (world - 1) / world` of the payload per rank whatever the world size, where the coordinator star
//! ([`crate::netcollective::NetworkCollective`]) moves the whole payload through rank 0 once per peer. The sealing
//! (`crate::sealedwire`) is spread over every rank's cores the same way.
//!
//! # Forming
//!
//! [`RingCollective::form`] runs over a group the job already has (the star, typically): each rank binds a listener
//! on an address its predecessor can reach, the addresses are all-gathered over that group, and each rank dials its
//! successor `(rank + 1) % world` while accepting its predecessor `(rank - 1) % world`. Both connections prove the
//! job's [`JobSecret`] and announce rank and world before they are used; a connection from a host without the secret
//! is dropped and the wait goes on, one from a member announcing another rank or world is an error.
//!
//! # Order of the sums
//!
//! The payload is cut into `world` contiguous chunks, chunk `c` being `[c n / world, (c + 1) n / world)`. The
//! reduce-scatter phase starts chunk `c` at rank `c + 1` and adds each next rank's values in ring order, so chunk
//! `c`'s sum is `((v[c+1] + v[c+2]) + ...) + v[c]` (indices mod `world`) and ends on rank `c`; the all-gather phase
//! passes the finished chunks around once more. The order is fixed by the world size alone, so a ring result is
//! bit-reproducible, and every rank receives the same bytes; it is not the star's rank-order sum bit for bit.
//! [`Collective::reduce_scatter`] is the first phase alone (rank `r` keeps chunk `r`, the contiguous slice the trait
//! promises), [`Collective::all_gather`] passes each rank's block around the ring, and [`Collective::broadcast`]
//! forwards the root's payload from neighbour to neighbour.
//!
//! # Failures
//!
//! Each frame carries its dtype and the sender's whole payload length, so a rank whose neighbour contributed another
//! dtype or length fails with [`CollectiveError::DtypeMismatch`] or [`CollectiveError::LengthMismatch`] naming that
//! neighbour. Any error breaks the ring: the rank sends its successor the reason and shuts both connections, so each
//! neighbour fails at once and breaks the ring in turn, rather than waiting out the I/O timeout; every later op of
//! the broken ring fails with the first reason.

use std::io;
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::ops::Range;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::collective::{check_rank, Collective, CollectiveError, CollectiveFuture, CollectiveResult, Payload, TransportReport};
use crate::netcollective::{dtype_from_tag, dtype_tag, ABORT_TAG, AUTH_TIMEOUT, MAX_MSG_ELEMS};
use crate::sealedwire::{JobSecret, SealedStream};
use gpu_core::select::Dtype;

/// The bytes a rank's listening address may take when the addresses are exchanged.
const ADDRESS_BYTES: usize = 256;

/// Bytes ahead of a frame's elements: the dtype tag and the sender's whole payload length.
const FRAME_HEADER: usize = 1 + 8;

/// A ring of ranks over sealed TCP ([module docs](self)).
#[derive(Debug)]
pub struct RingCollective {
    rank: usize,
    world: usize,
    /// To `(rank + 1) % world`; `None` for a world of one.
    next: Option<Mutex<SealedStream>>,
    /// From `(rank - 1) % world`; `None` for a world of one.
    prev: Option<Mutex<SealedStream>>,
    /// The sockets under both streams, outside their locks: breaking the ring shuts them while another thread may be
    /// blocked on one.
    sockets: Vec<TcpStream>,
    /// Why the ring broke, once it has.
    broken: Mutex<Option<String>>,
}

fn transport(what: impl std::fmt::Display) -> CollectiveError {
    CollectiveError::Transport(what.to_string())
}

/// The announcement each side of a ring connection sends once the secret is proven: its rank and the world.
fn hello(rank: usize, world: usize) -> Vec<u8> {
    let mut frame = Vec::with_capacity(16);
    frame.extend_from_slice(&(rank as u64).to_le_bytes());
    frame.extend_from_slice(&(world as u64).to_le_bytes());
    frame
}

fn read_hello(stream: &mut SealedStream) -> io::Result<(usize, usize)> {
    let frame = stream.recv(16)?;
    if frame.len() != 16 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "a ring announcement of the wrong length"));
    }
    let word = |i: usize| u64::from_le_bytes(frame[i..i + 8].try_into().expect("eight bytes")) as usize;
    Ok((word(0), word(8)))
}

/// Dial `addr` until `deadline`, prove the secret and announce this rank.
fn dial(addr: &str, rank: usize, world: usize, secret: &JobSecret, deadline: Instant) -> CollectiveResult<SealedStream> {
    let target = addr.to_socket_addrs().map_err(|e| transport(format!("ring rank {rank}: successor address {addr:?}: {e}")))?.next().ok_or_else(|| transport(format!("ring rank {rank}: successor address {addr:?} resolves to nothing")))?;
    let stream = loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(transport(format!("ring rank {rank}/{world} could not reach its successor at {addr} in time")));
        }
        match TcpStream::connect_timeout(&target, remaining) {
            Ok(stream) => break stream,
            // Not listening yet is the successor still forming: the deadline bounds the wait.
            Err(e) if matches!(e.kind(), io::ErrorKind::ConnectionRefused | io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock) => std::thread::sleep(Duration::from_millis(5)),
            Err(e) => return Err(transport(format!("ring rank {rank}/{world} dialing {addr}: {e}"))),
        }
    };
    stream.set_nodelay(true).ok();
    stream.set_read_timeout(Some(AUTH_TIMEOUT)).ok();
    stream.set_write_timeout(Some(AUTH_TIMEOUT)).ok();
    let mut sealed = SealedStream::connect(stream, secret).map_err(|e| transport(format!("ring rank {rank}/{world} authenticating with its successor at {addr}: {e}")))?;
    sealed.send(&hello(rank, world)).map_err(|e| transport(format!("ring rank {rank}/{world} announcing itself: {e}")))?;
    Ok(sealed)
}

/// Accept the predecessor `prev` on `listener` until `deadline`. A connection that does not prove the secret is
/// dropped and the wait goes on; a member announcing another rank or world is an error.
fn accept_prev(listener: &TcpListener, rank: usize, prev: usize, world: usize, secret: &JobSecret, deadline: Instant) -> CollectiveResult<SealedStream> {
    listener.set_nonblocking(true).map_err(|e| transport(format!("ring rank {rank}: listener: {e}")))?;
    loop {
        match listener.accept() {
            Ok((stream, peer)) => {
                stream.set_nonblocking(false).ok();
                stream.set_nodelay(true).ok();
                stream.set_read_timeout(Some(AUTH_TIMEOUT)).ok();
                stream.set_write_timeout(Some(AUTH_TIMEOUT)).ok();
                let mut sealed = match SealedStream::accept(stream, secret) {
                    Ok(sealed) => sealed,
                    Err(e) => {
                        eprintln!("ring rank {rank}: refused a connection from {peer}: {e}");
                        continue;
                    }
                };
                let (their_rank, their_world) = read_hello(&mut sealed).map_err(|e| transport(format!("ring rank {rank}: reading its predecessor's announcement: {e}")))?;
                if their_rank != prev || their_world != world {
                    return Err(transport(format!("ring rank {rank}/{world}: rank {their_rank}/{their_world} connected, expected its predecessor {prev}/{world}")));
                }
                return Ok(sealed);
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return Err(transport(format!("ring rank {rank}/{world}: its predecessor {prev} did not connect in time")));
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(e) => return Err(transport(format!("ring rank {rank}: accepting its predecessor: {e}"))),
        }
    }
}

/// Chunk `c` of an `n`-element payload cut into `world` contiguous chunks.
fn chunk(n: usize, world: usize, c: usize) -> Range<usize> {
    c * n / world..(c + 1) * n / world
}

/// One received frame: the sender's dtype, its whole payload length, and the elements.
struct Frame {
    dtype: Dtype,
    total: usize,
    data: Vec<f32>,
}

fn send_frame(stream: &mut SealedStream, dtype: Dtype, total: usize, data: &[f32]) -> io::Result<()> {
    if data.len() > MAX_MSG_ELEMS {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("a {}-element chunk is over the {MAX_MSG_ELEMS}-element wire limit", data.len())));
    }
    let mut frame = Vec::with_capacity(FRAME_HEADER + 4 * data.len());
    frame.push(dtype_tag(dtype));
    frame.extend_from_slice(&(total as u64).to_le_bytes());
    for x in data {
        frame.extend_from_slice(&x.to_le_bytes());
    }
    stream.send(&frame)
}

fn recv_frame(stream: &mut SealedStream) -> io::Result<Frame> {
    let frame = stream.recv(FRAME_HEADER + 4 * MAX_MSG_ELEMS)?;
    match frame.split_first() {
        Some((&ABORT_TAG, reason)) => Err(io::Error::other(format!("the ring was broken: {}", String::from_utf8_lossy(reason)))),
        Some((&tag, rest)) if rest.len() >= 8 && (rest.len() - 8) % 4 == 0 => {
            let dtype = dtype_from_tag(tag).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("a ring frame with unknown dtype tag {tag}")))?;
            let total = u64::from_le_bytes(rest[..8].try_into().expect("eight bytes")) as usize;
            let data = rest[8..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            Ok(Frame { dtype, total, data })
        }
        _ => Err(io::Error::new(io::ErrorKind::InvalidData, "a malformed ring frame")),
    }
}

impl RingCollective {
    /// Form the ring of `group`'s ranks, this one being `rank`: bind-side `listener` (on an address the predecessor
    /// can reach, its local address is what the others dial), addresses exchanged over `group`, both neighbours
    /// connected and proven by `secret` within `connect_timeout`; every op after waits on a neighbour at most
    /// `io_timeout`. Every rank of `group` calls it.
    pub fn form(group: &dyn Collective, rank: usize, listener: TcpListener, secret: &JobSecret, connect_timeout: Duration, io_timeout: Duration) -> CollectiveResult<RingCollective> {
        let world = group.world_size();
        check_rank(rank, world)?;
        if world == 1 {
            return Ok(RingCollective { rank, world, next: None, prev: None, sockets: Vec::new(), broken: Mutex::new(None) });
        }
        let deadline = Instant::now() + connect_timeout;
        let mut address = listener.local_addr().map_err(|e| transport(format!("ring rank {rank}: listener address: {e}")))?.to_string().into_bytes();
        if address.len() > ADDRESS_BYTES {
            return Err(transport(format!("ring rank {rank}: a listening address of {} bytes is over {ADDRESS_BYTES}", address.len())));
        }
        address.resize(ADDRESS_BYTES, 0);
        let all = pollster::block_on(group.all_gather(rank, Payload::f32(address.iter().map(|&b| f32::from(b)).collect())))?;
        if all.data.len() != world * ADDRESS_BYTES {
            return Err(transport(format!("ring rank {rank}: the address exchange returned {} values, expected {}", all.data.len(), world * ADDRESS_BYTES)));
        }
        let (next_rank, prev_rank) = ((rank + 1) % world, (rank + world - 1) % world);
        let next_address: Vec<u8> = all.data[next_rank * ADDRESS_BYTES..(next_rank + 1) * ADDRESS_BYTES].iter().take_while(|&&v| v != 0.0).map(|&v| v as u8).collect();
        let next_address = String::from_utf8(next_address).map_err(|_| transport(format!("ring rank {rank}: its successor's address is not UTF-8")))?;
        let (next, prev) = std::thread::scope(|s| {
            let dialing = s.spawn(|| dial(&next_address, rank, world, secret, deadline));
            let prev = accept_prev(&listener, rank, prev_rank, world, secret, deadline);
            (dialing.join().unwrap_or_else(|_| Err(transport("dialing the successor panicked"))), prev)
        });
        let (next, prev) = (next?, prev?);
        for stream in [&next, &prev] {
            stream.tcp().set_read_timeout(Some(io_timeout)).ok();
            stream.tcp().set_write_timeout(Some(io_timeout)).ok();
        }
        let sockets = [&next, &prev].iter().filter_map(|s| s.tcp().try_clone().ok()).collect();
        Ok(RingCollective { rank, world, next: Some(Mutex::new(next)), prev: Some(Mutex::new(prev)), sockets, broken: Mutex::new(None) })
    }

    fn next(&self) -> std::sync::MutexGuard<'_, SealedStream> {
        self.next.as_ref().expect("a ring of more than one rank").lock().unwrap_or_else(|e| e.into_inner())
    }

    fn prev(&self) -> std::sync::MutexGuard<'_, SealedStream> {
        self.prev.as_ref().expect("a ring of more than one rank").lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wire(&self, what: &str, e: io::Error) -> CollectiveError {
        transport(format!("ring rank {}/{}: {what}: {e}", self.rank, self.world))
    }

    /// Break the ring with `why` (the first reason is kept): the successor is told, both connections are shut.
    fn break_ring(&self, why: &str) {
        {
            let mut broken = self.broken.lock().unwrap_or_else(|e| e.into_inner());
            if broken.is_some() {
                return;
            }
            *broken = Some(why.to_string());
        }
        if let Some(next) = &self.next {
            // A successor connection another thread holds is mid-send: shutting it below ends that send.
            if let Ok(mut stream) = next.try_lock() {
                let mut frame = vec![ABORT_TAG];
                frame.extend_from_slice(&why.as_bytes()[..why.len().min(ADDRESS_BYTES * 16)]);
                let _ = stream.send(&frame);
            }
        }
        for socket in &self.sockets {
            let _ = socket.shutdown(std::net::Shutdown::Both);
        }
    }

    /// Run one op: refused at once on a broken ring, and any failure breaks it so the neighbours fail too.
    fn op<T>(&self, rank: usize, body: impl FnOnce() -> CollectiveResult<T>) -> CollectiveResult<T> {
        check_rank(rank, self.world)?;
        if let Some(why) = self.broken.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            return Err(transport(format!("ring rank {}/{} is broken: {why}", self.rank, self.world)));
        }
        let out = body();
        if let Err(e) = &out {
            self.break_ring(&format!("rank {}: {e}", self.rank));
        }
        out
    }

    /// Send `out` to the successor while receiving the predecessor's frame: both neighbours send at once in every
    /// step, so a send waits for nothing but the wire.
    fn exchange(&self, dtype: Dtype, total: usize, out: &[f32]) -> CollectiveResult<Frame> {
        std::thread::scope(|s| {
            let sending = s.spawn(|| send_frame(&mut self.next(), dtype, total, out));
            let received = recv_frame(&mut self.prev());
            if received.is_err() {
                // Unblock a send to a successor that stopped reading.
                for socket in &self.sockets {
                    let _ = socket.shutdown(std::net::Shutdown::Both);
                }
            }
            let sent = sending.join().unwrap_or_else(|_| Err(io::Error::other("the sending thread panicked")));
            let frame = received.map_err(|e| self.wire("receiving from its predecessor", e))?;
            sent.map_err(|e| self.wire("sending to its successor", e))?;
            Ok(frame)
        })
    }

    /// The predecessor's frame must carry this rank's dtype and payload length, and `len` elements.
    fn check(&self, frame: &Frame, dtype: Dtype, total: usize, len: usize) -> CollectiveResult<()> {
        let prev = (self.rank + self.world - 1) % self.world;
        if frame.dtype != dtype {
            return Err(CollectiveError::DtypeMismatch { rank: prev, expected: dtype, got: frame.dtype });
        }
        if frame.total != total {
            return Err(CollectiveError::LengthMismatch { rank: prev, expected: total, got: frame.total });
        }
        if frame.data.len() != len {
            return Err(transport(format!("ring rank {}: its predecessor sent {} elements of a {len}-element chunk", self.rank, frame.data.len())));
        }
        Ok(())
    }

    /// The reduce-scatter phase in place: on return chunk `rank` of `buf` is the sum over the ring ([module
    /// docs](self) for the order); the other chunks hold partial sums.
    fn reduce_phase(&self, dtype: Dtype, buf: &mut [f32]) -> CollectiveResult<()> {
        let (w, r, n) = (self.world, self.rank, buf.len());
        for s in 0..w - 1 {
            let (send, recv) = (chunk(n, w, (r + 2 * w - 1 - s) % w), chunk(n, w, (r + 2 * w - 2 - s) % w));
            let frame = self.exchange(dtype, n, &buf[send])?;
            self.check(&frame, dtype, n, recv.len())?;
            for (own, partial) in buf[recv].iter_mut().zip(&frame.data) {
                *own += partial;
            }
        }
        Ok(())
    }

    /// The all-gather phase in place: each rank holds its finished chunk `rank`; on return every chunk is finished.
    fn gather_phase(&self, dtype: Dtype, buf: &mut [f32]) -> CollectiveResult<()> {
        let (w, r, n) = (self.world, self.rank, buf.len());
        for s in 0..w - 1 {
            let (send, recv) = (chunk(n, w, (r + w - s) % w), chunk(n, w, (r + 2 * w - 1 - s) % w));
            let frame = self.exchange(dtype, n, &buf[send])?;
            self.check(&frame, dtype, n, recv.len())?;
            buf[recv].copy_from_slice(&frame.data);
        }
        Ok(())
    }
}

impl Collective for RingCollective {
    fn world_size(&self) -> usize {
        self.world
    }

    /// Ranks on other processes or machines, summing on the host around a ring of sealed TCP connections.
    fn transport(&self) -> TransportReport {
        TransportReport { reductions: Some("host"), host: Some("tcp"), network: None }
    }

    fn abort(&self, why: &str) {
        self.break_ring(why);
    }

    fn all_reduce<'a>(&'a self, rank: usize, local: Payload) -> CollectiveFuture<'a, Payload> {
        Box::pin(async move {
            self.op(rank, || {
                if self.world == 1 {
                    return Ok(local);
                }
                let Payload { dtype, mut data } = local;
                self.reduce_phase(dtype, &mut data)?;
                self.gather_phase(dtype, &mut data)?;
                Ok(Payload::new(dtype, data))
            })
        })
    }

    fn reduce_scatter<'a>(&'a self, rank: usize, local: Payload) -> CollectiveFuture<'a, Payload> {
        Box::pin(async move {
            self.op(rank, || {
                let Payload { dtype, mut data } = local;
                if data.len() % self.world != 0 {
                    return Err(CollectiveError::WorldSizeMismatch { world_size: self.world, len: data.len() });
                }
                if self.world > 1 {
                    self.reduce_phase(dtype, &mut data)?;
                }
                let mine = chunk(data.len(), self.world, self.rank);
                Ok(Payload::new(dtype, data[mine].to_vec()))
            })
        })
    }

    fn all_gather<'a>(&'a self, rank: usize, local: Payload) -> CollectiveFuture<'a, Payload> {
        Box::pin(async move {
            self.op(rank, || {
                let (w, r, dtype) = (self.world, self.rank, local.dtype);
                let mut blocks: Vec<Vec<f32>> = vec![Vec::new(); w];
                blocks[r] = local.data;
                for s in 0..w - 1 {
                    let (send, recv) = ((r + w - s) % w, (r + 2 * w - 1 - s) % w);
                    let len = blocks[send].len();
                    let frame = self.exchange(dtype, len, &blocks[send])?;
                    if frame.dtype != dtype {
                        return Err(CollectiveError::DtypeMismatch { rank: (r + w - 1) % w, expected: dtype, got: frame.dtype });
                    }
                    blocks[recv] = frame.data;
                }
                Ok(Payload::new(dtype, blocks.concat()))
            })
        })
    }

    fn broadcast<'a>(&'a self, rank: usize, local: Payload, root: usize) -> CollectiveFuture<'a, Payload> {
        Box::pin(async move {
            self.op(rank, || {
                check_rank(root, self.world)?;
                if self.world == 1 {
                    return Ok(local);
                }
                let payload = if self.rank == root {
                    local
                } else {
                    let frame = recv_frame(&mut self.prev()).map_err(|e| self.wire("receiving the broadcast", e))?;
                    Payload::new(frame.dtype, frame.data)
                };
                if (self.rank + 1) % self.world != root {
                    send_frame(&mut self.next(), payload.dtype, payload.data.len(), &payload.data).map_err(|e| self.wire("forwarding the broadcast", e))?;
                }
                Ok(payload)
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::netcollective::{GroupHello, NetworkCollective};
    use std::sync::Arc;

    /// Generous: only a broken test waits it out.
    const TIMEOUT: Duration = Duration::from_secs(60);

    /// Form a ring of `world` ranks (threads) over a loopback star and run `body` on each; every rank's result.
    fn ring<T: Send + 'static>(world: usize, body: impl Fn(&RingCollective, usize) -> T + Send + Sync + 'static) -> Vec<T> {
        let star = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = star.local_addr().unwrap().to_string();
        let secret = JobSecret::random();
        let body = Arc::new(body);
        let mut star = Some(star);
        let handles: Vec<_> = (0..world)
            .map(|rank| {
                let (body, secret, addr, star) = (body.clone(), secret.clone(), addr.clone(), if rank == 0 { star.take() } else { None });
                std::thread::spawn(move || {
                    let hello = GroupHello { plan: "ring-test".into(), world, rank };
                    let group = match star {
                        Some(listener) => NetworkCollective::coordinator(&listener, &hello, &secret, TIMEOUT, TIMEOUT),
                        None => NetworkCollective::worker(&hello, &addr, &secret, TIMEOUT, TIMEOUT),
                    }
                    .unwrap();
                    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                    let ring = RingCollective::form(&group, rank, listener, &secret, TIMEOUT, TIMEOUT).unwrap();
                    body(&ring, rank)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    }

    /// Rank `rank`'s contribution: values of very different magnitudes, so the order of a sum shows in its bits.
    fn contribution(rank: usize, n: usize) -> Vec<f32> {
        // seed: a fixed stream per rank, so a failing order reproduces
        let mut lcg = data::rng::Lcg::new(17 + rank as u64);
        (0..n).map(|i| lcg.signed() * 10f32.powi((i % 9) as i32 - 3)).collect()
    }

    /// The fixed-order oracle, written from the definition: chunk `c` summed from rank `c + 1` around the ring.
    fn ring_order_sum(contributions: &[Vec<f32>]) -> Vec<f32> {
        let (w, n) = (contributions.len(), contributions[0].len());
        (0..n)
            .map(|i| {
                let c = (0..w).find(|&c| (c * n / w..(c + 1) * n / w).contains(&i)).unwrap();
                (2..=w).fold(contributions[(c + 1) % w][i], |acc, k| acc + contributions[(c + k) % w][i])
            })
            .collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn ring_reductions_equal_the_fixed_order_oracle_bit_for_bit() {
        for world in [2, 3, 4, 5] {
            // Not a multiple of the world, and for five ranks a world larger than some chunks.
            for n in [3usize, 37, 1000] {
                let mut inputs: Vec<Vec<f32>> = (0..world).map(|r| contribution(r, n)).collect();
                let constructed = world >= 3 && n >= world;
                if constructed {
                    // Element 0 is in chunk 0, which the ring starts at rank 1: (1e8 - 1e8) + 1 = 1, where the rank
                    // order gives (1 + 1e8) - 1e8 = 0. The oracle's order is the one under test.
                    for (r, row) in inputs.iter_mut().enumerate() {
                        row[0] = match r {
                            0 => 1.0,
                            1 => 1e8,
                            2 => -1e8,
                            _ => 0.0,
                        };
                    }
                }
                let oracle = ring_order_sum(&inputs);
                if constructed {
                    assert_eq!(oracle[0], 1.0);
                }
                let shared = Arc::new(inputs.clone());
                let out = ring(world, move |ring, rank| pollster::block_on(ring.all_reduce(rank, Payload::f32(shared[rank].clone()))).unwrap());
                for (rank, got) in out.iter().enumerate() {
                    assert_eq!(bits(&got.data), bits(&oracle), "world {world}, n {n}: rank {rank}'s all-reduce");
                }
            }
            // The reduce-scatter: rank r keeps its contiguous slice r of the same sum.
            let n = 6 * world;
            let inputs: Vec<Vec<f32>> = (0..world).map(|r| contribution(r, n)).collect();
            let oracle = ring_order_sum(&inputs);
            let shared = Arc::new(inputs);
            let out = ring(world, move |ring, rank| pollster::block_on(ring.reduce_scatter(rank, Payload::f32(shared[rank].clone()))).unwrap());
            for (rank, got) in out.iter().enumerate() {
                assert_eq!(bits(&got.data), bits(&oracle[rank * 6..(rank + 1) * 6]), "world {world}: rank {rank}'s reduce-scatter slice");
            }
        }
    }

    #[test]
    fn a_ring_gathers_in_rank_order_and_broadcasts_from_any_root() {
        let out = ring(4, |ring, rank| {
            let gathered = pollster::block_on(ring.all_gather(rank, Payload::f32(vec![rank as f32; rank]))).unwrap();
            let local = if rank == 2 { vec![7.0, 8.0] } else { Vec::new() };
            let broadcast = pollster::block_on(ring.broadcast(rank, Payload::f32(local), 2)).unwrap();
            (gathered.data, broadcast.data)
        });
        for (gathered, broadcast) in out {
            assert_eq!(gathered, vec![1.0, 2.0, 2.0, 3.0, 3.0, 3.0]);
            assert_eq!(broadcast, vec![7.0, 8.0]);
        }
    }

    /// A rank contributing another length, or one that breaks the ring, fails every rank at once with a reason, not
    /// after the I/O timeout, and the broken ring refuses later ops.
    #[test]
    fn a_disagreeing_or_failing_rank_breaks_the_whole_ring_at_once() {
        let out = ring(3, |ring, rank| {
            let started = Instant::now();
            let n = if rank == 1 { 5 } else { 4 };
            let err = pollster::block_on(ring.all_reduce(rank, Payload::f32(vec![1.0; n]))).unwrap_err();
            let later = pollster::block_on(ring.all_reduce(rank, Payload::f32(vec![1.0; 4]))).unwrap_err();
            (started.elapsed(), err.to_string(), later.to_string())
        });
        assert!(out.iter().any(|(_, err, _)| err.contains("expected 4") || err.contains("expected 5")), "{out:?}");
        for (waited, _, later) in &out {
            assert!(*waited < TIMEOUT / 2, "a rank waited {waited:?}");
            assert!(later.contains("broken"), "{later}");
        }

        let out = ring(3, |ring, rank| {
            if rank == 2 {
                ring.abort("rank 2 failed: its card is gone");
                return (Duration::ZERO, String::new());
            }
            let started = Instant::now();
            let err = pollster::block_on(ring.all_reduce(rank, Payload::f32(vec![1.0; 8]))).unwrap_err();
            (started.elapsed(), err.to_string())
        });
        for (waited, _) in &out {
            assert!(*waited < TIMEOUT / 2, "a rank waited {waited:?}");
        }
        assert!(out[0].1.contains("its card is gone"), "the successor of the failed rank names its reason: {}", out[0].1);
    }
}
