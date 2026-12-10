// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements conditional-memory layers for language models for its clients. If your team needs
// expertise in hashed n-gram memories served from tables far larger than device memory then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Engram: a hashed n-gram conditional memory written into a residual stream (DeepSeek-V4's `Engram`,
//! `inference/engram.py` and `model.py` 296-365 at `deepseek-ai/DeepSeek-V4.1-Flash-1017@08c8657f`, which this
//! module reproduces). A different design from `crates/mirage`'s engram (32-bit single-prime hash, f32 tables, a
//! convolution over the values); nothing is shared with it.
//!
//! Four stages, each its own piece here:
//!
//! 1. **Hashing** ([`NgramHashLayout`], [`NgramHistory`]), host, exact integers. Token ids are first mapped onto a
//!    compressed vocabulary (`data::engram_vocab`); a position whose token takes no part in an n-gram (an image
//!    token) is dead. For each position and look-back `s < N` the token `s` places back, or the pad id when the
//!    look-back reaches before the sequence or crosses a dead position (cumulatively); `P_s = tok_s * mult[s]` in
//!    wrapping int64, `R_1 = P_0 ^ P_1`, `R_i = R_{i-1} ^ P_i`, and column `(i-1) * heads + h` is
//!    `R_i mod prime[i-1][h] + offset[(i-1) * heads + h]` (a floor modulo, as torch's `%`). One row id per column, per
//!    memory layer. [`NgramHistory`] carries the last `N - 1` positions across a prefill/decode split.
//! 2. **Row lookup** ([`Fp8RowTable`], [`RowLookup`]), host. The tables hold fp8 e4m3 rows with one E8M0 scale per
//!    32 values (hundreds of millions of rows: they are never loaded whole, never decoded whole); only the rows a batch
//!    touches are decoded, once each, into a compact table, and a one-tap [`crate::postable::TapPlan`] maps every
//!    (token, column) to its compact row. The device gathers the per-token rows with `rows_gather_weighted`.
//! 3. **Projection**: the gathered `[tokens, columns * head_dim]` rows through the memory's `wkv` linear give one key
//!    per stream copy and a shared value, `[tokens, (copies + 1) * dim]` (an ordinary matmul, the caller's).
//! 4. **Gated write** ([`engram_gate_fwd`], `engram_gate.wgsl`): per (token, copy) a per-copy normalised dot of
//!    stream and key, `gate = sigmoid(sign(dot) sqrt(max(|dot|, clamp)))`, `y = x + gate * value`; a shut gate (dead
//!    token) passes the stream through.
//!
//! **Backward.** [`engram_gate_bwd`] gives the stream, key/value and gate-weight gradients of stage 4; stage 3 is the
//! ordinary linear backward; the table gradient touches only the looked-up rows: `RowLookup::plan`'s transpose
//! (`DeviceTaps::table_grad_step`, `rows_gather_weighted_bwd`) sums each compact row's incoming gradients without
//! atomics, giving `[unique rows, head_dim]` against [`RowLookup::rows`] - a sparse update of a table that is never
//! materialised. (An fp8 table is not itself trainable; the row gradient is with respect to the decoded values, for a
//! caller that keeps trainable rows elsewhere.)
//!
//! **Batch shape.** Every device op takes `tokens` rows; the hashing takes a token sequence per call and keeps its
//! history per sequence, so a batch is a vector of histories and a concatenation of rows. A device-resident lookup can
//! replace stage 2 without changing stages 3-4.

use std::collections::HashMap;

use gpu_core::{DeviceBuffer, Gpu, Step};

use crate::postable::TapPlan;

/// The hashing constants of an n-gram memory: `max_ngram` look-backs (n-grams of 2..=max_ngram tokens), `heads`
/// prime moduli per n-gram size, per memory layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramHashLayout {
    pub max_ngram: usize,
    pub heads: usize,
    /// The compressed id that stands in for a look-back past the sequence start or across a dead position.
    pub pad_id: i64,
    /// Whether a dead position blocks its own hash as well as every look-back through it (DeepSeek-V4: yes, the
    /// position's whole row is then pad). `false`: the position itself still stands as `pad_id` at look-back 0, but the
    /// look-backs behind it are live; only look-backs that reach or cross a dead position are blocked. With the dead
    /// tokens being end-of-sequence and `pad_id` its id, that is a boundary token that is hashed like any other and
    /// never looked through (Qwen4's PLE).
    pub dead_blocks_own_hash: bool,
    pub layers: Vec<NgramHashLayer>,
}

/// One memory layer's constants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramHashLayer {
    /// `[max_ngram]` odd multipliers, one per look-back.
    pub multipliers: Vec<i64>,
    /// `[(max_ngram - 1) * heads]` prime moduli, n-gram size major.
    pub primes: Vec<i64>,
    /// `[(max_ngram - 1) * heads]` row offsets: the exclusive running sum of `primes`.
    pub offsets: Vec<i64>,
}

impl NgramHashLayer {
    /// The layer's table rows: the sum of its primes.
    pub fn table_rows(&self) -> u64 {
        self.primes.iter().map(|&p| p as u64).sum()
    }
}

impl NgramHashLayout {
    /// Build and validate a layout from per-layer multipliers and primes (`primes[layer][ngram - 2][head]`); offsets
    /// are derived. Fails on a shape mismatch or a non-positive constant.
    pub fn new(max_ngram: usize, heads: usize, pad_id: i64, multipliers: &[Vec<i64>], primes: &[Vec<Vec<i64>>]) -> Result<NgramHashLayout, String> {
        if max_ngram < 2 || heads == 0 {
            return Err(format!("ngram hash: needs max_ngram >= 2 and heads >= 1 (got {max_ngram}, {heads})"));
        }
        if multipliers.len() != primes.len() || multipliers.is_empty() {
            return Err(format!("ngram hash: {} multiplier rows for {} prime tables", multipliers.len(), primes.len()));
        }
        if pad_id < 0 {
            return Err(format!("ngram hash: pad id {pad_id} is negative"));
        }
        let mut layers = Vec::with_capacity(primes.len());
        for (l, (m, p)) in multipliers.iter().zip(primes).enumerate() {
            if m.len() != max_ngram || m.iter().any(|&v| v <= 0) {
                return Err(format!("ngram hash: layer {l} needs {max_ngram} positive multipliers (got {m:?})"));
            }
            if p.len() != max_ngram - 1 || p.iter().any(|row| row.len() != heads || row.iter().any(|&v| v <= 1)) {
                return Err(format!("ngram hash: layer {l} needs {} x {heads} moduli above 1", max_ngram - 1));
            }
            let flat: Vec<i64> = p.iter().flatten().copied().collect();
            let mut offsets = Vec::with_capacity(flat.len());
            let mut acc = 0i64;
            for &v in &flat {
                offsets.push(acc);
                acc = acc.checked_add(v).ok_or("ngram hash: the table rows overflow i64")?;
            }
            layers.push(NgramHashLayer { multipliers: m.clone(), primes: flat, offsets });
        }
        Ok(NgramHashLayout { max_ngram, heads, pad_id, dead_blocks_own_hash: true, layers })
    }

    /// The layout whose dead positions keep their own look-backs live ([`NgramHashLayout::dead_blocks_own_hash`]).
    #[must_use]
    pub fn with_live_own_hash(mut self) -> NgramHashLayout {
        self.dead_blocks_own_hash = false;
        self
    }

    /// Hash columns per layer: `(max_ngram - 1) * heads`.
    pub fn columns(&self) -> usize {
        (self.max_ngram - 1) * self.heads
    }

    /// The row ids of one position for every layer, `[layers][columns]` appended to `out`, from its look-back tokens
    /// `toks[s]` (already padded).
    fn hash_position(&self, toks: &[i64], out: &mut Vec<i64>) {
        for layer in &self.layers {
            let prods: Vec<i64> = toks.iter().zip(&layer.multipliers).map(|(&t, &m)| t.wrapping_mul(m)).collect();
            let mut rolling = prods[0];
            for (i, &prod) in prods.iter().enumerate().skip(1) {
                rolling ^= prod;
                for h in 0..self.heads {
                    let c = (i - 1) * self.heads + h;
                    out.push(rolling.rem_euclid(layer.primes[c]) + layer.offsets[c]);
                }
            }
        }
    }
}

/// The reference's bucket primes: for every layer, n-gram size and head in that order, the smallest prime above
/// `vocab - 1` not handed out before - i.e. `layers * (max_ngram - 1) * heads` consecutive primes above `vocab - 1`
/// (`EngramLayout.from_args`). `[layer][ngram - 2][head]`.
pub fn consecutive_primes(layers: usize, max_ngram: usize, heads: usize, vocab: u64) -> Vec<Vec<Vec<i64>>> {
    let mut p = vocab.saturating_sub(1);
    (0..layers)
        .map(|_| {
            (1..max_ngram)
                .map(|_| {
                    (0..heads)
                        .map(|_| {
                            p += 1;
                            while !is_prime(p) {
                                p += 1;
                            }
                            p as i64
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

/// The reference's hash multipliers of memory layer `layer_id` (`engram.py` `compute_hash_multipliers`):
/// `numpy.random.default_rng(10007 * layer_id).integers(0, bound, max_ngram, int64) * 2 + 1` with
/// `bound = (i64::MAX / compressed_vocab) / 2`, so that `cid * multiplier` never overflows. numpy's stream is
/// reproduced exactly: `SeedSequence` entropy mixing, PCG64 (128-bit LCG, XSL-RR output) and Lemire's bounded draw
/// (`random_bounded_uint64_fill`, unmasked). Checked against numpy's own values for the release's layers 1 and 14.
pub fn hash_multipliers(layer_id: u64, compressed_vocab: u64, max_ngram: usize) -> Vec<i64> {
    let bound = (i64::MAX as u64 / compressed_vocab.max(1)) / 2;
    let mut rng = NumpyPcg64::seeded(10007 * layer_id);
    (0..max_ngram).map(|_| (rng.bounded(bound) * 2 + 1) as i64).collect()
}

/// numpy's `default_rng(seed)` bit generator, for the 64-bit draws [`hash_multipliers`] needs.
struct NumpyPcg64 {
    state: u128,
    inc: u128,
}

impl NumpyPcg64 {
    const MULT: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

    /// `SeedSequence(seed).generate_state(4, uint64)` then `pcg64_set_seed`.
    fn seeded(seed: u64) -> NumpyPcg64 {
        const INIT_A: u32 = 0x43b0_d7e5;
        const MULT_A: u32 = 0x931e_8875;
        const INIT_B: u32 = 0x8b51_f9dd;
        const MULT_B: u32 = 0x58f3_8ded;
        const MIX_L: u32 = 0xca01_f9dd;
        const MIX_R: u32 = 0x4973_f715;
        let mut entropy = Vec::new();
        let mut n = seed;
        loop {
            entropy.push(n as u32);
            n >>= 32;
            if n == 0 {
                break;
            }
        }
        let mut hc = INIT_A;
        let mut hashmix = |v: u32| {
            let mut v = v ^ hc;
            hc = hc.wrapping_mul(MULT_A);
            v = v.wrapping_mul(hc);
            v ^ (v >> 16)
        };
        let mix = |x: u32, y: u32| {
            let r = MIX_L.wrapping_mul(x).wrapping_sub(MIX_R.wrapping_mul(y));
            r ^ (r >> 16)
        };
        let mut pool = [0u32; 4];
        for (i, p) in pool.iter_mut().enumerate() {
            *p = hashmix(entropy.get(i).copied().unwrap_or(0));
        }
        for src in 0..4 {
            for dst in 0..4 {
                if src != dst {
                    let h = hashmix(pool[src]);
                    pool[dst] = mix(pool[dst], h);
                }
            }
        }
        for &e in entropy.iter().skip(4) {
            for p in pool.iter_mut() {
                let h = hashmix(e);
                *p = mix(*p, h);
            }
        }
        let mut hb = INIT_B;
        let words: Vec<u32> = (0..8)
            .map(|i| {
                let mut v = pool[i % 4] ^ hb;
                hb = hb.wrapping_mul(MULT_B);
                v = v.wrapping_mul(hb);
                v ^ (v >> 16)
            })
            .collect();
        let w64: Vec<u128> = (0..4).map(|i| u128::from(words[2 * i]) | (u128::from(words[2 * i + 1]) << 32)).collect();
        let (initstate, initseq) = ((w64[0] << 64) | w64[1], (w64[2] << 64) | w64[3]);
        let mut r = NumpyPcg64 { state: 0, inc: (initseq << 1) | 1 };
        r.step();
        r.state = r.state.wrapping_add(initstate);
        r.step();
        r
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(Self::MULT).wrapping_add(self.inc);
    }

    fn next_u64(&mut self) -> u64 {
        self.step();
        (((self.state >> 64) as u64) ^ (self.state as u64)).rotate_right((self.state >> 122) as u32)
    }

    /// A draw in `0..excl` by Lemire's multiply-and-reject (`bounded_lemire_uint64`).
    fn bounded(&mut self, excl: u64) -> u64 {
        let mut m = u128::from(self.next_u64()) * u128::from(excl);
        if (m as u64) < excl {
            let threshold = excl.wrapping_neg() % excl;
            while (m as u64) < threshold {
                m = u128::from(self.next_u64()) * u128::from(excl);
            }
        }
        (m >> 64) as u64
    }
}

/// Deterministic Miller-Rabin, exact for every u64.
fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const BASES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for p in BASES {
        if n.is_multiple_of(p) {
            return n == p;
        }
    }
    let mulmod = |a: u64, b: u64| ((a as u128 * b as u128) % n as u128) as u64;
    let powmod = |mut b: u64, mut e: u64| {
        let mut r = 1u64;
        b %= n;
        while e > 0 {
            if e & 1 == 1 {
                r = mulmod(r, b);
            }
            b = mulmod(b, b);
            e >>= 1;
        }
        r
    };
    let (mut d, mut s) = (n - 1, 0u32);
    while d.is_multiple_of(2) {
        d /= 2;
        s += 1;
    }
    'witness: for a in BASES {
        let mut x = powmod(a, d);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mulmod(x, x);
            if x == n - 1 {
                continue 'witness;
            }
        }
        return false;
    }
    true
}

/// The last `max_ngram - 1` positions of one sequence (compressed id, or `None` for a dead position) and the number of
/// positions seen: what the hash of the next positions looks back at. A fresh history is an empty sequence.
#[derive(Clone, Debug, Default)]
pub struct NgramHistory {
    tail: Vec<Option<i64>>,
    seen: usize,
}

impl NgramHistory {
    pub fn new() -> NgramHistory {
        NgramHistory::default()
    }

    /// The last `max_ngram - 1` positions hashed (fewer before that many have been seen), oldest first: the state a
    /// decode step continues from.
    pub fn tail(&self) -> &[Option<i64>] {
        &self.tail
    }

    /// Positions hashed so far.
    pub fn len(&self) -> usize {
        self.seen
    }

    pub fn is_empty(&self) -> bool {
        self.seen == 0
    }

    /// Hash the next positions of the sequence (`cids[i]` the compressed id, `None` a dead position) and extend the
    /// history. Returns `[cids.len()][layers][columns]` row ids, flattened.
    pub fn hash(&mut self, layout: &NgramHashLayout, cids: &[Option<i64>]) -> Vec<i64> {
        let n = layout.max_ngram;
        let mut out = Vec::with_capacity(cids.len() * layout.layers.len() * layout.columns());
        let mut window: Vec<Option<i64>> = self.tail.clone();
        let mut toks = vec![0i64; n];
        for &c in cids {
            window.push(c);
            let len = window.len();
            let mut blocked = false;
            for (s, tok) in toks.iter_mut().enumerate() {
                // position pos - s; before the sequence start when s exceeds what has been seen
                let src = if s < len { window[len - 1 - s] } else { None };
                blocked = blocked || s >= len || (src.is_none() && (s > 0 || layout.dead_blocks_own_hash));
                *tok = match src {
                    Some(id) if !blocked => id,
                    _ => layout.pad_id,
                };
            }
            layout.hash_position(&toks, &mut out);
            if window.len() > n - 1 {
                window.drain(..window.len() - (n - 1));
            }
        }
        self.tail = window;
        self.seen += cids.len();
        out
    }
}

/// An fp8 row table as stored: `weight` `[rows, dim]` e4m3 bytes and `scale` `[rows, dim / block]` E8M0 bytes, both
/// borrowed (a memory map of the checkpoint shard, for a real table). Row `r`, element `d` is
/// `e4m3(weight[r, d]) * 2^(scale[r, d / block] - 127)`.
#[derive(Clone, Copy)]
pub struct Fp8RowTable<'a> {
    pub weight: &'a [u8],
    pub scale: &'a [u8],
    pub rows: u64,
    pub dim: usize,
    pub block: usize,
}

impl<'a> Fp8RowTable<'a> {
    /// Check the byte lengths against the declared shape.
    pub fn new(weight: &'a [u8], scale: &'a [u8], rows: u64, dim: usize, block: usize) -> Result<Fp8RowTable<'a>, String> {
        if dim == 0 || block == 0 || !dim.is_multiple_of(block) {
            return Err(format!("fp8 row table: row width {dim} is not a positive multiple of the scale block {block}"));
        }
        let want_w = (rows as u128) * dim as u128;
        let want_s = (rows as u128) * (dim / block) as u128;
        if weight.len() as u128 != want_w || scale.len() as u128 != want_s {
            return Err(format!("fp8 row table: {rows} rows x {dim} need {want_w} weight and {want_s} scale bytes, got {} and {}", weight.len(), scale.len()));
        }
        Ok(Fp8RowTable { weight, scale, rows, dim, block })
    }

    /// Decode row `row` into `out` (`dim` values). The values are exactly the reference's bf16 rows: an e4m3 value
    /// times a power of two has at most four significant bits.
    pub fn decode_row(&self, row: u64, out: &mut [f32]) -> Result<(), String> {
        if row >= self.rows {
            return Err(format!("fp8 row table: row {row} of {}", self.rows));
        }
        let (dim, nb) = (self.dim, self.dim / self.block);
        let w = &self.weight[row as usize * dim..(row as usize + 1) * dim];
        let s = &self.scale[row as usize * nb..(row as usize + 1) * nb];
        for (d, v) in out[..dim].iter_mut().enumerate() {
            let scale = checkpoint::packed::codec::decode_float_code(checkpoint::packed::encoding::FloatFormat::E8M0, s[d / self.block] as u32);
            *v = checkpoint::safetensors::e4m3fn_to_f32(w[d]) * scale;
        }
        Ok(())
    }
}

/// The rows one batch touches, decoded once each, and the plan that hands every (token, column) its row.
pub struct RowLookup {
    /// The table row of each compact row, in first-touch order.
    pub rows: Vec<u64>,
    /// `[rows.len(), dim]` decoded values.
    pub values: Vec<f32>,
    /// One tap per (token, column), `idx` into the compact rows, weight 1.
    pub plan: TapPlan,
}

impl RowLookup {
    /// Decode the rows `ids` (`[tokens * columns]` table row ids) name. Fails on a row outside the table.
    pub fn gather(table: &Fp8RowTable, ids: &[i64]) -> Result<RowLookup, String> {
        let mut slot: HashMap<u64, u32> = HashMap::new();
        let mut rows = Vec::new();
        let mut idx = Vec::with_capacity(ids.len());
        for &id in ids {
            let r = u64::try_from(id).map_err(|_| format!("engram lookup: negative row id {id}"))?;
            let next = rows.len() as u32;
            let s = *slot.entry(r).or_insert_with(|| {
                rows.push(r);
                next
            });
            idx.push(s);
        }
        let mut values = vec![0f32; rows.len() * table.dim];
        for (i, &r) in rows.iter().enumerate() {
            table.decode_row(r, &mut values[i * table.dim..(i + 1) * table.dim])?;
        }
        Ok(RowLookup { rows, values, plan: TapPlan { taps: 1, weight: vec![1.0; idx.len()], idx } })
    }
}

/// The three Engram kernels, registered under these names.
pub const ENGRAM_KERNELS: &[(&str, &str)] = &[
    ("engram_gate", kernels::ENGRAM_GATE),
    ("engram_gate_bwd_rows", kernels::ENGRAM_GATE_BWD_ROWS),
    ("engram_gate_bwd_cols", kernels::ENGRAM_GATE_BWD_COLS),
];

/// Kernel indices of [`ENGRAM_KERNELS`] on a device.
#[derive(Clone, Copy, Debug)]
pub struct EngramIds {
    pub gate: usize,
    pub bwd_rows: usize,
    pub bwd_cols: usize,
}

impl EngramIds {
    pub fn by_name(g: &Gpu) -> Result<EngramIds, String> {
        let k = |n: &str| g.kernel_index(n).ok_or_else(|| format!("engram: kernel \"{n}\" is not registered (register model::engram::ENGRAM_KERNELS)"));
        Ok(EngramIds { gate: k("engram_gate")?, bwd_rows: k("engram_gate_bwd_rows")?, bwd_cols: k("engram_gate_bwd_cols")? })
    }
}

/// The gated write's shape and constants. `scale` is `dim^-1/2` rounded to f32, `eps` the norms' epsilon (1e-20 in
/// DeepSeek-V4), `clamp` the floor under `|dot|` before the square root (1e-6).
#[derive(Clone, Copy, Debug)]
pub struct EngramGateShape {
    pub tokens: u32,
    pub copies: u32,
    pub dim: u32,
    pub eps: f32,
    pub clamp: f32,
    pub scale: f32,
}

impl EngramGateShape {
    /// `scale = dim^-1/2` evaluated in f64 and rounded once, as the reference's Python float times an f32 tensor.
    pub fn new(tokens: u32, copies: u32, dim: u32, eps: f32, clamp: f32) -> EngramGateShape {
        EngramGateShape { tokens, copies, dim, eps, clamp, scale: (dim as f64).powf(-0.5) as f32 }
    }

    fn words(&self) -> [u32; 6] {
        [self.tokens, self.copies, self.dim, gpu_core::f(self.eps), gpu_core::f(self.clamp), gpu_core::f(self.scale)]
    }
}

/// `y = x + gate * value` per stream copy (`engram_gate.wgsl`). `x`/`y` `[tokens, copies, dim]`, `kv`
/// `[tokens, (copies + 1) * dim]` (one key per copy, then the value), `w` `[copies, dim]` the gate's weight (DeepSeek-V4:
/// `q_weight * k_weight`), `mask` `[tokens]` (1 live, 0 shut), `stat` `[tokens, copies, 2]` receives (dot, gate).
#[allow(clippy::too_many_arguments)]
pub fn engram_gate_fwd(g: &Gpu, ids: &EngramIds, s: &EngramGateShape, x: &DeviceBuffer, kv: &DeviceBuffer, w: &DeviceBuffer, mask: &DeviceBuffer, y: &DeviceBuffer, stat: &DeviceBuffer) -> Step {
    g.step(ids.gate, &[x, kv, w, mask, y, stat], &s.words(), s.tokens * s.copies)
}

/// The gradients of [`engram_gate_fwd`]'s inputs from `dy`: `dx` `[tokens, copies, dim]`, `dkv` (key and value parts)
/// and `dw` `[copies, dim]`, all overwritten; `coef` is `[tokens, copies, 3]` scratch. A shut gate's token passes
/// `dy` straight to `dx` and nothing else. The `mask` carries no gradient.
#[allow(clippy::too_many_arguments)]
pub fn engram_gate_bwd(
    g: &Gpu,
    ids: &EngramIds,
    s: &EngramGateShape,
    x: &DeviceBuffer,
    kv: &DeviceBuffer,
    w: &DeviceBuffer,
    mask: &DeviceBuffer,
    dy: &DeviceBuffer,
    coef: &DeviceBuffer,
    dx: &DeviceBuffer,
    dkv: &DeviceBuffer,
    dw: &DeviceBuffer,
) -> Vec<Step> {
    vec![
        g.step(ids.bwd_rows, &[x, kv, w, mask, dy, coef, dkv], &s.words(), s.tokens),
        g.step(ids.bwd_cols, &[x, kv, w, dy, coef, dx, dkv, dw], &s.words(), s.copies * s.dim),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// numpy 2.x's values for the release (`tools/goldens/deepseek41_engram_constants.json`, compressed vocabulary
    /// 99092, four look-backs): layer 1 and layer 14.
    #[test]
    fn hash_multipliers_are_numpys() {
        assert_eq!(hash_multipliers(1, 99092, 4), vec![76632096046245, 4839876093313, 35959672319349, 73987337458391]);
        assert_eq!(hash_multipliers(14, 99092, 4), vec![67716810739261, 51510806800915, 30921347202721, 82619226485591]);
    }

    #[test]
    fn primes_are_the_consecutive_primes_above_the_vocab() {
        assert_eq!(consecutive_primes(2, 3, 2, 10), vec![vec![vec![11, 13], vec![17, 19]], vec![vec![23, 29], vec![31, 37]]]);
        // the released config's first and last (deepseek41.md section 6.1)
        let p = consecutive_primes(2, 4, 8, 16_000_000);
        assert_eq!(p[0][0][0], 16_000_057);
        assert_eq!(p[1][2][7], 16_000_889);
        assert!(is_prime(18_446_744_073_709_551_557) && !is_prime(18_446_744_073_709_551_555));
    }

    /// An independent transcription of the reference's rule (whole-history recomputation, as `own_hash` in the
    /// dumper) against the incremental history, across a split and a dead span.
    #[test]
    fn the_incremental_history_hashes_what_the_whole_sequence_does() {
        let layout = NgramHashLayout::new(4, 2, 2, &[vec![3, 5, 7, 9], vec![11, 13, 15, 17]], &consecutive_primes(2, 4, 2, 50)).unwrap();
        let cids: Vec<Option<i64>> = vec![Some(5), Some(9), None, Some(4), Some(4), Some(1), None, None, Some(8), Some(0), Some(3)];
        let whole = {
            let mut out = Vec::new();
            for pos in 0..cids.len() {
                let mut toks = Vec::new();
                let mut blocked = false;
                for s in 0..4usize {
                    let src = cids[pos.saturating_sub(s)];
                    blocked = blocked || pos < s || src.is_none();
                    toks.push(if blocked { 2 } else { src.unwrap() });
                }
                layout.hash_position(&toks, &mut out);
            }
            out
        };
        for split in [0, 1, 3, 7, cids.len()] {
            let mut h = NgramHistory::new();
            let mut got = h.hash(&layout, &cids[..split]);
            for c in &cids[split..] {
                got.extend(h.hash(&layout, std::slice::from_ref(c)));
            }
            assert_eq!(got, whole, "split at {split}");
            assert_eq!(h.len(), cids.len());
        }
    }

    /// A dead position keeps its own look-backs live when the layout says so, and nothing looks through it either way.
    #[test]
    fn a_dead_position_can_keep_its_own_lookbacks_live() {
        let layout = NgramHashLayout::new(3, 1, 7, &[vec![3, 5, 11]], &consecutive_primes(1, 3, 1, 1000)).unwrap();
        let live = layout.clone().with_live_own_hash();
        let hash = |l: &NgramHashLayout, cids: &[Option<i64>]| NgramHistory::new().hash(l, cids);
        let row = |toks: [i64; 3]| {
            let mut out = Vec::new();
            layout.hash_position(&toks, &mut out);
            out
        };
        let cids = [Some(4), Some(9), None, Some(6), Some(8)];
        let got = hash(&live, &cids);
        // positions: 0 start-padded; 1 sees 4; 2 is dead (own id = pad) yet still sees 9 and 4; 3 cannot see through 2;
        // 4 sees 6 then is blocked by 2.
        let want: Vec<i64> = [[4, 7, 7], [9, 4, 7], [7, 9, 4], [6, 7, 7], [8, 6, 7]].into_iter().flat_map(row).collect();
        assert_eq!(got, want);
        // The default layout blocks the dead position's own row completely.
        let blocked = hash(&layout, &cids);
        assert_eq!(&blocked[4..6], &row([7, 7, 7])[..], "default: the dead position is all pad");
        assert_eq!(&blocked[..4], &got[..4]);
        assert_eq!(&blocked[6..], &got[6..]);
    }

    #[test]
    fn rows_decode_e4m3_times_the_e8m0_block_scale_and_out_of_range_rows_fail() {
        // two rows of 4 values in blocks of 2: e4m3 0x38 = 1.0, 0x40 = 2.0, 0xB8 = -1.0; scales 2^0, 2^-1, 2^3, 2^1
        let weight = [0x38, 0x40, 0xB8, 0x38, 0x40, 0x40, 0x38, 0xB8];
        let scale = [127, 126, 130, 128];
        let t = Fp8RowTable::new(&weight, &scale, 2, 4, 2).unwrap();
        let lk = RowLookup::gather(&t, &[1, 0, 1]).unwrap();
        assert_eq!(lk.rows, vec![1, 0]);
        assert_eq!(lk.plan.idx, vec![0, 1, 0]);
        assert_eq!(lk.values, vec![16.0, 16.0, 2.0, -2.0, 1.0, 2.0, -0.5, 0.5]);
        assert!(RowLookup::gather(&t, &[2]).is_err());
        assert!(Fp8RowTable::new(&weight, &scale, 3, 4, 2).is_err());
    }
}
