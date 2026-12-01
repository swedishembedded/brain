// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Finite-difference check of the manifold-constrained hyper-connection backward (`model::mhc`).
//!
//! A probe of two DeepSeek V4 blocks (four sublayers: attention, FFN, attention, FFN) whose sublayers are the
//! identity, so what is differentiated is exactly the hyper-connection wiring: each sublayer's mixer (the
//! rsqrt-normalised projection, the sigmoid gains and the 20-round Sinkhorn), the collapse with the one-sublayer lag
//! (sublayer `s` is collapsed by sublayer `s - 1`'s `pre`, the first by the fixed `e₀`), the expand, and the final
//! collapse by the last mixer's `pre`. The objective is a fixed random readout of the last stream and of the final
//! collapse, `L = Σ R ⊙ X_out + Σ r ⊙ z`, so its gradient enters as `R` and `r` and a failure can only be the adjoint.
//!
//! Every parameter (`m{s}.fn`, `m{s}.base`, `m{s}.scale`) is shared by all rows, and `x` (the input stream) receives
//! gradient through three paths per sublayer, so besides the directional check the small tensors are checked per
//! entry ([`crate::elementwise_check`]).

use data::rng::Lcg;
use gpu_core::{DeviceBuffer, Gpu};
use model::mhc::{self, MhcIds, MhcShape, MixerGrads, MixerWeights, PreGains};

use crate::CheckModel;

/// Sublayers in the probe (two blocks).
pub const SUBLAYERS: usize = 4;

struct Mixer {
    fn_: DeviceBuffer,
    base: DeviceBuffer,
    scale: DeviceBuffer,
    dfn: DeviceBuffer,
    dbase: DeviceBuffer,
    dscale: DeviceBuffer,
    mixes: DeviceBuffer,
    rs: DeviceBuffer,
    maps: DeviceBuffer,
    dmaps: DeviceBuffer,
}

/// The probe: shapes, device buffers and the fixed readout.
pub struct Probe {
    g: Gpu,
    ids: MhcIds,
    sh: MhcShape,
    rows: u32,
    mixers: Vec<Mixer>,
    /// Streams `X_0 .. X_S` (`X_0` is the parameter `x`) and their gradients.
    xs: Vec<DeviceBuffer>,
    dxs: Vec<DeviceBuffer>,
    /// Collapsed sublayer inputs `u_s` (= the identity sublayers' outputs) and their gradients.
    us: Vec<DeviceBuffer>,
    dus: Vec<DeviceBuffer>,
    /// The first collapse's gains `e₀` and their (unused) gradient.
    p_in: DeviceBuffer,
    dp_in: DeviceBuffer,
    z: DeviceBuffer,
    dz_scratch: DeviceBuffer,
    readout_x: Vec<f32>,
    readout_z: Vec<f32>,
    dz_seed: DeviceBuffer,
}

impl Probe {
    fn len(&self, name: &str) -> usize {
        let (rows, width, mix) = (self.rows as usize, self.sh.width() as usize, self.sh.mix() as usize);
        match name.split_once('.').map(|(_, t)| t) {
            None => rows * width,
            Some("fn") => mix * width,
            Some("base") => mix,
            Some("scale") => 3,
            Some(t) => panic!("mhc probe: unknown parameter field {t}"),
        }
    }

    /// `(weight, gradient)` buffers of a parameter.
    fn bufs(&self, name: &str) -> (&DeviceBuffer, &DeviceBuffer) {
        if name == "x" {
            return (&self.xs[0], &self.dxs[0]);
        }
        let (m, field) = name.split_once('.').unwrap_or_else(|| panic!("mhc probe: bad parameter {name}"));
        let s: usize = m.trim_start_matches('m').parse().unwrap_or_else(|_| panic!("mhc probe: bad parameter {name}"));
        let mx = &self.mixers[s];
        match field {
            "fn" => (&mx.fn_, &mx.dfn),
            "base" => (&mx.base, &mx.dbase),
            "scale" => (&mx.scale, &mx.dscale),
            _ => panic!("mhc probe: bad parameter {name}"),
        }
    }

    fn gains(&self, s: usize) -> PreGains<'_> {
        if s == 0 {
            PreGains::plain(&self.sh, &self.p_in)
        } else {
            PreGains::maps(&self.sh, &self.mixers[s - 1].maps)
        }
    }

    fn forward(&self) {
        let (g, ids, sh, rows) = (&self.g, &self.ids, &self.sh, self.rows);
        let mut steps = Vec::new();
        for s in 0..SUBLAYERS {
            let m = &self.mixers[s];
            let w = MixerWeights { fn_: &m.fn_, base: &m.base, scale: &m.scale };
            steps.extend(mhc::mixer_steps(g, ids, sh, rows, &self.xs[s], &w, &m.mixes, &m.rs, &m.maps));
            steps.push(mhc::pre_step(g, ids, sh, rows, &self.xs[s], self.gains(s), &self.us[s]));
            steps.push(mhc::post_step(g, ids, sh, rows, &self.us[s], &self.xs[s], &m.maps, &self.xs[s + 1]));
        }
        steps.push(mhc::pre_step(g, ids, sh, rows, &self.xs[SUBLAYERS], PreGains::maps(sh, &self.mixers[SUBLAYERS - 1].maps), &self.z));
        g.submit(&[], &steps);
    }
}

impl CheckModel for Probe {
    fn param_names(&self) -> Vec<String> {
        let mut v = vec!["x".to_string()];
        for s in 0..SUBLAYERS {
            for f in ["fn", "base", "scale"] {
                v.push(format!("m{s}.{f}"));
            }
        }
        v
    }

    fn read_weight(&self, name: &str) -> Vec<f32> {
        self.g.read(self.bufs(name).0, self.len(name))
    }

    fn write_weight(&self, name: &str, data: &[f32]) {
        assert_eq!(data.len(), self.len(name), "mhc probe: {name} size");
        self.g.write_f32(self.bufs(name).0, data);
    }

    fn read_grad(&self, name: &str) -> Vec<f32> {
        self.g.read(self.bufs(name).1, self.len(name))
    }

    fn loss(&self) -> f32 {
        self.forward();
        let (rows, width, d) = (self.rows as usize, self.sh.width() as usize, self.sh.d as usize);
        let x = self.g.read(&self.xs[SUBLAYERS], rows * width);
        let z = self.g.read(&self.z, rows * d);
        // f64: the checker differences two of these
        let a: f64 = x.iter().zip(&self.readout_x).map(|(a, b)| *a as f64 * *b as f64).sum();
        let b: f64 = z.iter().zip(&self.readout_z).map(|(a, b)| *a as f64 * *b as f64).sum();
        (a + b) as f32
    }

    fn zero_grads(&self) {
        for name in self.param_names() {
            let n = self.len(&name);
            self.g.write_f32(self.bufs(&name).1, &vec![0.0; n]);
        }
    }

    fn backward(&self) {
        let (g, ids, sh, rows) = (&self.g, &self.ids, &self.sh, self.rows);
        self.g.write_f32(&self.dxs[SUBLAYERS], &self.readout_x);
        let mut steps = Vec::new();
        // final collapse: z = Σ pre_{S-1} X_S
        let last = &self.mixers[SUBLAYERS - 1];
        steps.push(mhc::pre_bwd_step(g, ids, sh, rows, &self.dz_seed, &self.xs[SUBLAYERS], PreGains::maps(sh, &last.maps), &self.dxs[SUBLAYERS], &last.dmaps, true));
        for s in (0..SUBLAYERS).rev() {
            let m = &self.mixers[s];
            steps.extend(mhc::post_bwd_steps(g, ids, sh, rows, &self.dxs[s + 1], &self.us[s], &self.xs[s], &m.maps, &self.dus[s], &self.dxs[s], &m.dmaps, false, false));
            let dpre = if s == 0 { &self.dp_in } else { &self.mixers[s - 1].dmaps };
            steps.push(mhc::pre_bwd_step(g, ids, sh, rows, &self.dus[s], &self.xs[s], self.gains(s), &self.dxs[s], dpre, true));
            let w = MixerWeights { fn_: &m.fn_, base: &m.base, scale: &m.scale };
            let grads = MixerGrads { fn_: &m.dfn, base: &m.dbase, scale: &m.dscale };
            steps.extend(mhc::mixer_bwd_steps(g, ids, sh, rows, &self.xs[s], &w, &m.mixes, &m.rs, &m.dmaps, &self.dz_scratch, &grads, &self.dxs[s], true, true));
        }
        g.submit(&[], &steps);
    }
}

/// The probe at `hc = 4`, `d = 8`, 3 rows, 20 Sinkhorn rounds, with random parameters and readout from `seed`.
pub fn probe(seed: u64) -> Probe {
    let sh = MhcShape { hc: 4, d: 8, sinkhorn_iters: 20, hc_eps: 1e-6, norm_eps: 1e-20 };
    let rows = 3u32;
    let g = gpu_core::testgpu::dev(&mhc::KERNELS);
    let ids = MhcIds::resolve(&g).expect("mhc kernels registered");
    let mut rng = Lcg::new(seed);
    let (r, width, mix, d) = (rows as usize, sh.width() as usize, sh.mix() as usize, sh.d as usize);
    let mixers = (0..SUBLAYERS)
        .map(|_| {
            let scale: Vec<f32> = (0..3).map(|_| 0.5 + rng.unit()).collect();
            Mixer {
                fn_: g.storage_init("fn", &rng.vec_scaled(mix * width, 0.5)),
                base: g.storage_init("base", &rng.vec_scaled(mix, 1.0)),
                scale: g.storage_init("scale", &scale),
                dfn: g.storage((mix * width) as u64),
                dbase: g.storage(mix as u64),
                dscale: g.storage(3),
                mixes: g.storage((r * mix) as u64),
                rs: g.storage(r as u64),
                maps: g.storage((r * mix) as u64),
                dmaps: g.storage((r * mix) as u64),
            }
        })
        .collect();
    let xs: Vec<DeviceBuffer> = (0..=SUBLAYERS).map(|s| if s == 0 { g.storage_init("x", &rng.vec_scaled(r * width, 1.0)) } else { g.storage((r * width) as u64) }).collect();
    let dxs = (0..=SUBLAYERS).map(|_| g.storage((r * width) as u64)).collect();
    let us = (0..SUBLAYERS).map(|_| g.storage((r * d) as u64)).collect();
    let dus = (0..SUBLAYERS).map(|_| g.storage((r * d) as u64)).collect();
    let p_in = g.storage_init("p_in", &mhc::host::identity_pre(&sh, r));
    let readout_x = rng.vec_scaled(r * width, 1.0);
    let readout_z = rng.vec_scaled(r * d, 1.0);
    Probe {
        dp_in: g.storage((r * sh.hc as usize) as u64),
        z: g.storage((r * d) as u64),
        dz_scratch: g.storage((r * mix) as u64),
        dz_seed: g.storage_init("dz", &readout_z),
        g,
        ids,
        sh,
        rows,
        mixers,
        xs,
        dxs,
        us,
        dus,
        p_in,
        readout_x,
        readout_z,
    }
}

/// Directional finite differences of every parameter of [`probe`].
pub fn check_mhc(seed: u64) -> crate::Report {
    crate::directional_check(&probe(seed), 1e-2, 4, seed)
}
