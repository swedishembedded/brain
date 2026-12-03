// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! The closed-form, preservation-constrained update of one linear.
//!
//! For a linear `W` (`[out, in]`), keys `K` (`[in, n]`, one column per edited
//! association), wanted output changes `R` (`[out, n]`) and the preservation
//! matrix `M = lambda (C + eps I)` (`C` the second moment of the linear's
//! inputs over text the edit must leave alone, `eps` a small ridge):
//!
//! ```text
//! min_dW ||dW K - R||^2 + tr(dW M dW^T)   =>   dW = R K^T (M + K K^T)^-1
//! ```
//!
//! Solved without forming the `in x in` inverse: with `C + eps I = L L^T`
//! factored once (per linear, reused by every edit of it and every `lambda`),
//! `X = M^-1 K` costs two triangular solves per key and the Woodbury identity
//! gives `(M + K K^T)^-1 K = X S^-1`
//! with `S = I + K^T X` (`n x n`). So `dW = B A` with `B = R` and
//! `A = S^-1 X^T`: a rank-`n` pair, the shape of a LoRA adapter at scale 1.
//! The change the update writes for the edited keys is `dW K = R S^-1 (S - I)`,
//! which tends to `R` as the keys stand out from the preserved inputs; the
//! report states how far it got.
//!
//! For one key, the share of its change written is `q / (1 + q)` with
//! `q = k^T M^-1 k`, its Mahalanobis norm against the preserved inputs over
//! `lambda`. Since that norm grows with the linear's width, a fixed `lambda`
//! means a weaker edit on a wider model; [`Preservation::lambda_for_share`]
//! picks the `lambda` that writes a chosen share for the median key instead.

use model::hostmath::linalg;

/// The largest ridge, relative to the moment's mean diagonal, a preservation matrix may need before it is refused: a
/// hundredth of the mean preserved input energy still leaves the preserved directions weighted a hundred times over
/// the unseen ones.
pub const MAX_RELATIVE_RIDGE: f64 = 1e-2;

/// `C + eps I`, factored: what every edit of one linear is solved against,
/// whatever its `lambda`.
pub struct Preservation {
    width: usize,
    /// `C + eps I` itself, which the primal solve and the calibration against held keys add Gram matrices to.
    matrix: Vec<f64>,
    factor: Vec<f64>,
    /// The ridge `eps` added to the diagonal.
    pub ridge: f64,
    /// `eps` relative to the moment's mean diagonal: the requested one, or the smallest tenfold growth of it that
    /// factored (for the report).
    pub relative_ridge: f64,
    /// [`linalg::reciprocal_condition_bound`] of the factored matrix.
    pub rcond_bound: f64,
}

impl Preservation {
    /// Factor `second_moment + eps I` (`second_moment` `[width, width]`, the
    /// mean of `k k^T` over the preserved inputs, `eps` `relative_ridge` times
    /// its mean diagonal): a ridge keeps a second moment of fewer preserved
    /// rows than `width` invertible. Such a moment is singular, and rounding
    /// can leave pivots below a tiny requested ridge: the ridge then grows
    /// tenfold until the matrix factors, up to [`MAX_RELATIVE_RIDGE`]. A ridge
    /// of zero is not grown.
    pub fn new(second_moment: &[f64], width: usize, relative_ridge: f64) -> Result<Preservation, String> {
        if second_moment.len() != width * width {
            return Err(format!("a {width}-wide second moment holds {} values, not {}", width * width, second_moment.len()));
        }
        if !(relative_ridge >= 0.0 && relative_ridge.is_finite()) {
            return Err(format!("the ridge {relative_ridge} must be finite and non-negative"));
        }
        let mean_diag = (0..width).map(|i| second_moment[i * width + i]).sum::<f64>() / width.max(1) as f64;
        let scale = mean_diag.max(f64::MIN_POSITIVE);
        let mut relative = relative_ridge;
        loop {
            match linalg::cholesky(second_moment, width, relative * scale) {
                Ok(factor) => {
                    let rcond_bound = linalg::reciprocal_condition_bound(&factor, width);
                    let ridge = relative * scale;
                    let mut matrix = second_moment.to_vec();
                    (0..width).for_each(|i| matrix[i * width + i] += ridge);
                    return Ok(Preservation { width, matrix, factor, ridge, relative_ridge: relative, rcond_bound });
                }
                Err(e) if relative == 0.0 || relative * 10.0 > MAX_RELATIVE_RIDGE => {
                    return Err(format!("the preservation matrix: {e} (relative ridge {relative:e}; give more preserved text)"));
                }
                Err(_) => relative *= 10.0,
            }
        }
    }

    pub fn width(&self) -> usize {
        self.width
    }

    /// `k^T (C + eps I)^-1 k` of every key (`[n, width]`): how far each stands
    /// out from the preserved inputs.
    pub fn mahalanobis(&self, keys: &[f32]) -> Vec<f64> {
        let k: Vec<f64> = keys.iter().map(|&v| f64::from(v)).collect();
        let mut y = k.clone();
        linalg::cholesky_solve_rows(&self.factor, self.width, &mut y);
        k.chunks(self.width).zip(y.chunks(self.width)).map(|(a, b)| a.iter().zip(b).map(|(x, z)| x * z).sum()).collect()
    }

    /// The `lambda` at which the median of `keys` has `share` of its change
    /// written (`q / (1 + q) = share`, `q` its Mahalanobis norm over `lambda`).
    pub fn lambda_for_share(&self, keys: &[f32], share: f64) -> Result<f64, String> {
        if !(share > 0.0 && share < 1.0) {
            return Err(format!("the share of a change written must be strictly between 0 and 1, got {share}"));
        }
        let mut m = self.mahalanobis(keys);
        if m.is_empty() || m.iter().any(|v| !v.is_finite()) {
            return Err("no finite key to calibrate the preservation weight on".into());
        }
        m.sort_by(f64::total_cmp);
        let median = m[m.len() / 2];
        Ok(median * (1.0 - share) / share)
    }

    /// The `lambda` at which the median of `keys` has `share` of its change written when `held` keys (`[n_h, width]`,
    /// asking for no change) are solved beside them, and the share it gets there. A held key takes room an edited key
    /// would otherwise use: with them the median key's share is `q / (1 + q)`,
    /// `q = k^T (lambda (C + eps I) + H^T H)^-1 k`, which [`Self::lambda_for_share`] (no held keys) overstates, more
    /// the more held keys there are. `q` falls as `lambda` grows; the weight is searched below the one without held
    /// keys, down to [`MIN_LAMBDA_RATIO`] of it. Where the held keys leave less than `share` even there, that smallest
    /// weight is returned with the share it reaches, which the solve's residual then shows.
    pub fn lambda_for_share_held(&self, keys: &[f32], held: &[f32], share: f64) -> Result<(f64, f64), String> {
        let top = self.lambda_for_share(keys, share)?;
        if held.is_empty() {
            return Ok((top, share));
        }
        let inn = self.width;
        if !held.len().is_multiple_of(inn) {
            return Err(format!("the held keys are not whole rows of {inn}"));
        }
        let want = share / (1.0 - share);
        let q = HeldShare::new(self, keys, held)?;
        let at = |lambda: f64| -> Result<f64, String> { q.median(lambda) };
        let q_top = at(top)?;
        if q_top >= want {
            return Ok((top, q_top / (1.0 + q_top)));
        }
        let bottom = top * MIN_LAMBDA_RATIO;
        let q_bottom = at(bottom)?;
        if q_bottom <= want {
            return Ok((bottom, q_bottom / (1.0 + q_bottom)));
        }
        // ln q against ln lambda is smooth and decreasing: the Illinois variant of regula falsi on it.
        let g = |q: f64| q.ln() - want.ln();
        let (mut a, mut ga, mut b, mut gb) = (bottom.ln(), g(q_bottom), top.ln(), g(q_top));
        let mut side = 0i8;
        let mut best = (top, q_top);
        for _ in 0..60 {
            let x = (a * gb - b * ga) / (gb - ga);
            let qx = at(x.exp())?;
            let gx = g(qx);
            best = (x.exp(), qx);
            if gx.abs() < 1e-4 {
                break;
            }
            if gx > 0.0 {
                a = x;
                ga = gx;
                if side == 1 {
                    gb *= 0.5;
                }
                side = 1;
            } else {
                b = x;
                gb = gx;
                if side == -1 {
                    ga *= 0.5;
                }
                side = -1;
            }
        }
        Ok((best.0, best.1 / (1.0 + best.1)))
    }
}

/// The smallest preservation weight the calibration against held keys tries, relative to the weight without them.
pub const MIN_LAMBDA_RATIO: f64 = 1e-8;

/// `q_j(lambda) = k_j^T (lambda P + H^T H)^-1 k_j` for edited keys `k_j` and held keys `H`, `P = C + eps I`, evaluated
/// in the smaller of the two spaces: with no more held keys than the width, through
/// `(lambda P + H^T H)^-1 = (P^-1 - P^-1 H^T (lambda I + H P^-1 H^T)^-1 H P^-1) / lambda`; with more, directly.
enum HeldShare<'a> {
    /// `a_j = k_j^T P^-1 k_j`, `b_j = H P^-1 k_j` (`[n_e, n_h]`) and `T = H P^-1 H^T`.
    Dual { a: Vec<f64>, b: Vec<f64>, t: Vec<f64>, nh: usize },
    /// `P`, `H^T H` and the keys.
    Primal { pres: &'a Preservation, gram: Vec<f64>, keys: Vec<f64> },
}

impl<'a> HeldShare<'a> {
    fn new(pres: &'a Preservation, keys: &[f32], held: &[f32]) -> Result<HeldShare<'a>, String> {
        let inn = pres.width;
        let (ne, nh) = (keys.len() / inn, held.len() / inn);
        let k: Vec<f64> = keys.iter().map(|&v| f64::from(v)).collect();
        let h: Vec<f64> = held.iter().map(|&v| f64::from(v)).collect();
        if nh > inn {
            return Ok(HeldShare::Primal { pres, gram: gram_of_rows(&h, nh, inn), keys: k });
        }
        let mut y = k.clone();
        linalg::cholesky_solve_rows(&pres.factor, inn, &mut y);
        let mut z = h.clone();
        linalg::cholesky_solve_rows(&pres.factor, inn, &mut z);
        let a: Vec<f64> = (0..ne).map(|j| dot(&k[j * inn..(j + 1) * inn], &y[j * inn..(j + 1) * inn])).collect();
        let mut b = vec![0.0f64; ne * nh];
        par_rows(&mut b, nh, nh * inn, |j, row| row.iter_mut().enumerate().for_each(|(i, v)| *v = dot(&h[i * inn..(i + 1) * inn], &y[j * inn..(j + 1) * inn])));
        let mut t = vec![0.0f64; nh * nh];
        par_rows(&mut t, nh, nh * inn, |i, row| row.iter_mut().enumerate().for_each(|(j, v)| *v = dot(&h[i * inn..(i + 1) * inn], &z[j * inn..(j + 1) * inn])));
        symmetrize(&mut t, nh);
        Ok(HeldShare::Dual { a, b, t, nh })
    }

    fn median(&self, lambda: f64) -> Result<f64, String> {
        let mut q = match self {
            HeldShare::Dual { a, b, t, nh } => {
                let l = linalg::cholesky(t, *nh, lambda).map_err(|e| format!("the held keys' system: {e}"))?;
                let mut x = b.clone();
                linalg::cholesky_solve_rows(&l, *nh, &mut x);
                a.iter().enumerate().map(|(j, aj)| (aj - dot(&b[j * nh..(j + 1) * nh], &x[j * nh..(j + 1) * nh])) / lambda).collect::<Vec<f64>>()
            }
            HeldShare::Primal { pres, gram, keys } => {
                let inn = pres.width;
                let g: Vec<f64> = pres.matrix.iter().zip(gram).map(|(p, h)| lambda * p + h).collect();
                let l = linalg::cholesky(&g, inn, 0.0).map_err(|e| format!("the held keys' system: {e}"))?;
                let mut x = keys.clone();
                linalg::cholesky_solve_rows(&l, inn, &mut x);
                keys.chunks(inn).zip(x.chunks(inn)).map(|(k, x)| dot(k, x)).collect()
            }
        };
        if q.is_empty() || q.iter().any(|v| !v.is_finite()) {
            return Err("no finite key to calibrate the preservation weight on".into());
        }
        q.sort_by(f64::total_cmp);
        Ok(q[q.len() / 2])
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn symmetrize(s: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..i {
            let m = 0.5 * (s[i * n + j] + s[j * n + i]);
            s[i * n + j] = m;
            s[j * n + i] = m;
        }
    }
}

/// `R^T R` (`[width, width]`) of `rows` (`[n, width]`), by columns in parallel.
fn gram_of_rows(rows: &[f64], n: usize, width: usize) -> Vec<f64> {
    let cols: Vec<f64> = (0..width).flat_map(|c| (0..n).map(move |r| rows[r * width + c])).collect();
    let mut g = vec![0.0f64; width * width];
    par_rows(&mut g, width, width * n, |i, row| row.iter_mut().enumerate().for_each(|(j, v)| *v = dot(&cols[i * n..(i + 1) * n], &cols[j * n..(j + 1) * n])));
    g
}

/// A solved update `dW = B A` and how well it does what was asked.
#[derive(Clone, Debug)]
pub struct Update {
    /// `[rank, in]`, row-major.
    pub a: Vec<f32>,
    /// `[out, rank]`, row-major.
    pub b: Vec<f32>,
    pub rank: usize,
    pub diagnostics: Diagnostics,
}

/// What a report says about one solve.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct Diagnostics {
    /// Keys solved for (the update's rank).
    pub keys: usize,
    /// The preservation weight `lambda` the update was solved at.
    pub lambda: f64,
    /// The share of its change the median edited key gets at `lambda` beside the held keys, as calibrated; the asked
    /// share unless the held keys leave less room than that. `None` for a weight given rather than calibrated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibrated_share: Option<f64>,
    /// `||dW K - R|| / ||R||` over the keys that asked for a change; `None` when none did.
    pub residual_fraction: Option<f64>,
    /// `||dW K_p||` over the keys that asked for no change (earlier edits kept in place), relative to `||R||`.
    pub preserved_drift: Option<f64>,
    /// `||dW||_F / ||W||_F`.
    pub relative_norm: f64,
    /// [`linalg::reciprocal_condition_bound`] of the preservation matrix, and of `S`.
    pub preservation_rcond_bound: f64,
    /// The preservation matrix's ridge relative to its mean diagonal, as factored.
    pub preservation_relative_ridge: f64,
    pub keys_rcond_bound: f64,
}

/// Run `f(i, row)` over consecutive `row_len`-wide rows of `buf`, in parallel where the host has threads to spare.
fn par_rows(buf: &mut [f64], row_len: usize, work_per_row: usize, f: impl Fn(usize, &mut [f64]) + Sync) {
    #[cfg(not(target_arch = "wasm32"))]
    backend_cpu::par::items_mut(buf, row_len, work_per_row, f);
    #[cfg(target_arch = "wasm32")]
    {
        let _ = work_per_row;
        buf.chunks_mut(row_len).enumerate().for_each(|(i, row)| f(i, row));
    }
}

fn norm(v: impl Iterator<Item = f64>) -> f64 {
    v.map(|x| x * x).sum::<f64>().sqrt()
}

/// Solve the update of `w` (`[out, in]`) for `keys` (`[n, in]`, one key per
/// row) and `changes` (`[n, out]`, the output change each key asks for; a zero
/// row keeps that key's output where it is), preserving at weight `lambda`.
pub fn solve(w: &[f32], out: usize, keys: &[f32], changes: &[f32], pres: &Preservation, lambda: f64) -> Result<Update, String> {
    let inn = pres.width();
    if !(lambda > 0.0 && lambda.is_finite()) {
        return Err(format!("the preservation weight must be finite and positive, got {lambda}"));
    }
    if w.len() != out * inn {
        return Err(format!("the weight holds {} values, not [{out}, {inn}]", w.len()));
    }
    if keys.is_empty() || !keys.len().is_multiple_of(inn) {
        return Err(format!("the keys are not whole rows of {inn}"));
    }
    let n = keys.len() / inn;
    if changes.len() != n * out {
        return Err(format!("{n} keys ask for {} output values, not {}", changes.len(), n * out));
    }
    if keys.iter().chain(changes).any(|v| !v.is_finite()) {
        return Err("a key or a wanted change is not finite".into());
    }
    let k: Vec<f64> = keys.iter().map(|&v| f64::from(v)).collect();
    // X^T: row j is M^-1 k_j = (C + eps I)^-1 k_j / lambda.
    let mut xt = k.clone();
    linalg::cholesky_solve_rows(&pres.factor, inn, &mut xt);
    xt.iter_mut().for_each(|v| *v /= lambda);
    // S = I + K^T X, symmetric positive definite (rows in parallel).
    let mut s = vec![0.0f64; n * n];
    par_rows(&mut s, n, n * inn, |i, row| {
        let ki = &k[i * inn..(i + 1) * inn];
        for (j, v) in row.iter_mut().enumerate() {
            *v = ki.iter().zip(&xt[j * inn..(j + 1) * inn]).map(|(a, b)| a * b).sum::<f64>() + if i == j { 1.0 } else { 0.0 };
        }
    });
    // Symmetrize against rounding before factoring.
    symmetrize(&mut s, n);
    let ls = linalg::cholesky(&s, n, 0.0).map_err(|e| format!("the keys' system: {e}"))?;
    // A = S^-1 X^T: solve S a_col = x_col for every column of X^T, i.e. rows of (X^T)^T.
    let mut cols: Vec<f64> = (0..inn).flat_map(|c| (0..n).map(move |r| (r, c))).map(|(r, c)| xt[r * inn + c]).collect();
    linalg::cholesky_solve_rows(&ls, n, &mut cols);
    let a: Vec<f32> = (0..n).flat_map(|r| (0..inn).map(move |c| (r, c))).map(|(r, c)| cols[c * n + r] as f32).collect();
    // B = R: [out, n] from the changes' rows.
    let b: Vec<f32> = (0..out).flat_map(|o| (0..n).map(move |j| (o, j))).map(|(o, j)| changes[j * out + o]).collect();

    // Diagnostics. X^T K = S - I, so A K = S^-1 X^T K = I - S^-1 and dW k_j - r_j = B A k_j - r_j = -(B S^-1)_j: the
    // miss of an edited key and the drift of a kept one (which asked for zero) are both the column of M = B S^-1,
    // read through the factor without a product over the key width.
    let mut m: Vec<f64> = b.iter().map(|&v| f64::from(v)).collect();
    linalg::cholesky_solve_rows(&ls, n, &mut m);
    let asked: Vec<bool> = (0..n).map(|j| changes[j * out..(j + 1) * out].iter().any(|&v| v != 0.0)).collect();
    let (mut miss, mut want, mut drift) = (0.0f64, 0.0f64, 0.0f64);
    for o in 0..out {
        for j in 0..n {
            let e = m[o * n + j] * m[o * n + j];
            if asked[j] {
                miss += e;
                want += f64::from(changes[j * out + o]).powi(2);
            } else {
                drift += e;
            }
        }
    }
    let dw_norm = {
        // ||B A||_F^2 = tr(A A^T B^T B), both Grams built row by row in parallel.
        let a64: Vec<f64> = a.iter().map(|&v| f64::from(v)).collect();
        let mut aat = vec![0.0f64; n * n];
        par_rows(&mut aat, n, n * inn, |i, row| {
            let ai = &a64[i * inn..(i + 1) * inn];
            row.iter_mut().enumerate().for_each(|(j, v)| *v = ai.iter().zip(&a64[j * inn..(j + 1) * inn]).map(|(x, y)| x * y).sum());
        });
        let bt: Vec<f64> = (0..n).flat_map(|j| (0..out).map(move |o| (o, j))).map(|(o, j)| f64::from(b[o * n + j])).collect();
        let mut btb = vec![0.0f64; n * n];
        par_rows(&mut btb, n, n * out, |i, row| {
            let bi = &bt[i * out..(i + 1) * out];
            row.iter_mut().enumerate().for_each(|(j, v)| *v = bi.iter().zip(&bt[j * out..(j + 1) * out]).map(|(x, y)| x * y).sum());
        });
        aat.iter().zip(&btb).map(|(x, y)| x * y).sum::<f64>().max(0.0).sqrt()
    };
    let w_norm = norm(w.iter().map(|&v| f64::from(v)));
    let any_asked = asked.iter().any(|&f| f);
    let diagnostics = Diagnostics {
        keys: n,
        lambda,
        calibrated_share: None,
        residual_fraction: any_asked.then(|| miss.sqrt() / want.sqrt().max(f64::MIN_POSITIVE)),
        preserved_drift: (any_asked && asked.iter().any(|&f| !f)).then(|| drift.sqrt() / want.sqrt().max(f64::MIN_POSITIVE)),
        relative_norm: dw_norm / w_norm.max(f64::MIN_POSITIVE),
        preservation_rcond_bound: pres.rcond_bound,
        preservation_relative_ridge: pres.relative_ridge,
        keys_rcond_bound: linalg::reciprocal_condition_bound(&ls, n),
    };
    Ok(Update { a, b, rank: n, diagnostics })
}

/// [`solve`] for `keys` (`[n, in]`) asking for `changes`, beside `held` keys (`[n_h, in]`) asking for no change; the
/// update returned is the edited keys' own, of rank `n` (a held key's column of `B` is zero). With no more keys in all
/// than the width this is [`solve`]'s `n + n_h` system; with more, the same closed form in its primal form,
/// `A = (G^-1 K)^T`, `G = lambda (C + eps I) + K K^T + H^T H` (`in x in`), which costs `in^3` rather than `(n + n_h)^3`.
pub fn solve_held(w: &[f32], out: usize, keys: &[f32], changes: &[f32], held: &[f32], pres: &Preservation, lambda: f64) -> Result<Update, String> {
    let inn = pres.width();
    if keys.is_empty() || !keys.len().is_multiple_of(inn) || !held.len().is_multiple_of(inn) {
        return Err(format!("the keys are not whole rows of {inn}"));
    }
    let (n, nh) = (keys.len() / inn, held.len() / inn);
    if n + nh <= inn {
        let all: Vec<f32> = keys.iter().chain(held).copied().collect();
        let asked: Vec<f32> = changes.iter().copied().chain(std::iter::repeat_n(0.0, nh * out)).collect();
        let mut u = solve(w, out, &all, &asked, pres, lambda)?;
        let rank = u.rank;
        u.a.truncate(n * inn);
        u.b = (0..out).flat_map(|o| u.b[o * rank..o * rank + n].to_vec()).collect();
        u.rank = n;
        return Ok(u);
    }
    if !(lambda > 0.0 && lambda.is_finite()) {
        return Err(format!("the preservation weight must be finite and positive, got {lambda}"));
    }
    if w.len() != out * inn || changes.len() != n * out {
        return Err(format!("the weight is not [{out}, {inn}] or the {n} keys do not ask for {out} values each"));
    }
    if keys.iter().chain(held).chain(changes).any(|v| !v.is_finite()) {
        return Err("a key or a wanted change is not finite".into());
    }
    let all: Vec<f64> = keys.iter().chain(held).map(|&v| f64::from(v)).collect();
    let total = n + nh;
    let gram = gram_of_rows(&all, total, inn);
    let g: Vec<f64> = pres.matrix.iter().zip(&gram).map(|(p, k)| lambda * p + k).collect();
    let l = linalg::cholesky(&g, inn, 0.0).map_err(|e| format!("the keys' system: {e}"))?;
    let mut a64 = all[..n * inn].to_vec();
    linalg::cholesky_solve_rows(&l, inn, &mut a64);
    let a: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
    let b: Vec<f32> = (0..out).flat_map(|o| (0..n).map(move |j| (o, j))).map(|(o, j)| changes[j * out + o]).collect();

    // Diagnostics: P = A K_all^T (`[n, total]`), and dW k_r = B P[:, r] for every key r, against what it asked.
    let a_used: Vec<f64> = a.iter().map(|&v| f64::from(v)).collect();
    let mut p = vec![0.0f64; n * total];
    par_rows(&mut p, total, total * inn, |j, row| row.iter_mut().enumerate().for_each(|(r, v)| *v = dot(&a_used[j * inn..(j + 1) * inn], &all[r * inn..(r + 1) * inn])));
    let mut err = vec![0.0f64; total];
    par_rows(&mut err, 1, out * n, |r, e| {
        e[0] = (0..out)
            .map(|o| {
                let got: f64 = (0..n).map(|j| f64::from(b[o * n + j]) * p[j * total + r]).sum();
                let want = if r < n { f64::from(changes[r * out + o]) } else { 0.0 };
                (got - want).powi(2)
            })
            .sum();
    });
    let miss: f64 = err[..n].iter().sum();
    let drift: f64 = err[n..].iter().sum();
    let want: f64 = changes.iter().map(|&v| f64::from(v).powi(2)).sum();
    let mut aat = vec![0.0f64; n * n];
    par_rows(&mut aat, n, n * inn, |i, row| row.iter_mut().enumerate().for_each(|(j, v)| *v = dot(&a_used[i * inn..(i + 1) * inn], &a_used[j * inn..(j + 1) * inn])));
    let bt: Vec<f64> = (0..n).flat_map(|j| (0..out).map(move |o| (o, j))).map(|(o, j)| f64::from(b[o * n + j])).collect();
    let btb: Vec<f64> = (0..n * n).map(|ij| dot(&bt[(ij / n) * out..(ij / n + 1) * out], &bt[(ij % n) * out..(ij % n + 1) * out])).collect();
    let dw_norm = aat.iter().zip(&btb).map(|(x, y)| x * y).sum::<f64>().max(0.0).sqrt();
    let w_norm = norm(w.iter().map(|&v| f64::from(v)));
    let diagnostics = Diagnostics {
        keys: total,
        lambda,
        calibrated_share: None,
        residual_fraction: (want > 0.0).then(|| miss.sqrt() / want.sqrt()),
        preserved_drift: (want > 0.0 && nh > 0).then(|| drift.sqrt() / want.sqrt()),
        relative_norm: dw_norm / w_norm.max(f64::MIN_POSITIVE),
        preservation_rcond_bound: pres.rcond_bound,
        preservation_relative_ridge: pres.relative_ridge,
        keys_rcond_bound: linalg::reciprocal_condition_bound(&l, inn),
    };
    Ok(Update { a, b, rank: n, diagnostics })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(n: usize) -> Vec<f64> {
        (0..n * n).map(|i| if i % (n + 1) == 0 { 1.0 } else { 0.0 }).collect()
    }

    fn apply(u: &Update, inn: usize, out: usize, key: &[f32]) -> Vec<f32> {
        let ak: Vec<f32> = (0..u.rank).map(|r| u.a[r * inn..(r + 1) * inn].iter().zip(key).map(|(x, y)| x * y).sum()).collect();
        (0..out).map(|o| (0..u.rank).map(|r| u.b[o * u.rank + r] * ak[r]).sum()).collect()
    }

    /// With no preservation weight the edited keys get exactly what they asked
    /// for (the minimum-norm solution), whatever their number up to the width.
    #[test]
    fn an_unconstrained_solve_meets_every_target() {
        let (inn, out, n) = (12, 5, 4);
        let w = model::hostmath::randn(out * inn, 1);
        let keys = model::hostmath::randn(n * inn, 2);
        let changes = model::hostmath::randn(n * out, 3);
        let pres = Preservation::new(&identity(inn), inn, 0.0).unwrap();
        let u = solve(&w, out, &keys, &changes, &pres, 1e-9).unwrap();
        assert_eq!(u.rank, n);
        for j in 0..n {
            let got = apply(&u, inn, out, &keys[j * inn..(j + 1) * inn]);
            for (g, r) in got.iter().zip(&changes[j * out..(j + 1) * out]) {
                assert!((g - r).abs() < 1e-4, "key {j}: {g} vs {r}");
            }
        }
        assert!(u.diagnostics.residual_fraction.unwrap() < 1e-5);
    }

    /// The update is exactly the closed form `R K^T (M + K K^T)^-1`, computed
    /// here the long way.
    #[test]
    fn the_factors_are_the_closed_form() {
        let (inn, out, n) = (6, 3, 2);
        let w = model::hostmath::randn(out * inn, 4);
        let keys = model::hostmath::randn(n * inn, 5);
        let changes = model::hostmath::randn(n * out, 6);
        // A second moment of a few random inputs, full rank.
        let samples = model::hostmath::randn(20 * inn, 7);
        let mut c = vec![0.0f64; inn * inn];
        for s in samples.chunks(inn) {
            for i in 0..inn {
                for j in 0..inn {
                    c[i * inn + j] += f64::from(s[i]) * f64::from(s[j]) / 20.0;
                }
            }
        }
        let (lambda, relative_ridge) = (3.0, 0.1);
        let pres = Preservation::new(&c, inn, relative_ridge).unwrap();
        let mu = lambda * pres.ridge;
        let u = solve(&w, out, &keys, &changes, &pres, lambda).unwrap();
        // G = M + K K^T; dW = R K^T G^-1, by solving G Y = K (Y = G^-1 K) with the shared factorization.
        let mut g: Vec<f64> = c.iter().map(|v| v * lambda).collect();
        for i in 0..inn {
            g[i * inn + i] += mu;
            for j in 0..inn {
                g[i * inn + j] += (0..n).map(|r| f64::from(keys[r * inn + i]) * f64::from(keys[r * inn + j])).sum::<f64>();
            }
        }
        let lg = model::hostmath::linalg::cholesky(&g, inn, 0.0).unwrap();
        let mut y: Vec<f64> = keys.iter().map(|&v| f64::from(v)).collect();
        model::hostmath::linalg::cholesky_solve_rows(&lg, inn, &mut y);
        for o in 0..out {
            for i in 0..inn {
                let want: f64 = (0..n).map(|r| f64::from(changes[r * out + o]) * y[r * inn + i]).sum();
                let got: f64 = (0..n).map(|r| f64::from(u.b[o * n + r]) * f64::from(u.a[r * inn + i])).sum();
                assert!((got - want).abs() < 1e-5 * (1.0 + want.abs()), "dW[{o}, {i}]: {got} vs {want}");
            }
        }
    }

    /// A key that asks for no change stays put to the extent the solve allows,
    /// and a direction the preserved inputs occupy heavily is barely moved.
    #[test]
    fn preserved_keys_and_directions_are_protected() {
        let (inn, out) = (8, 4);
        let w = model::hostmath::randn(out * inn, 8);
        let edit = model::hostmath::randn(inn, 9);
        let kept = model::hostmath::randn(inn, 10);
        let keys: Vec<f32> = edit.iter().chain(&kept).copied().collect();
        let mut changes = model::hostmath::randn(out, 11);
        changes.extend(vec![0.0; out]);
        let pres = Preservation::new(&identity(inn), inn, 0.0).unwrap();
        let u = solve(&w, out, &keys, &changes, &pres, 1e-3).unwrap();
        let moved = apply(&u, inn, out, &kept);
        assert!(moved.iter().all(|v| v.abs() < 1e-3), "the kept key moved by {moved:?}");
        assert!(u.diagnostics.preserved_drift.unwrap() < 1e-3);

        // Heavy preservation along e_0 against an edit key that is e_0 plus a little e_1: the update mostly uses e_1.
        let mut c = vec![0.0f64; inn * inn];
        c[0] = 1e6;
        for i in 1..inn {
            c[i * inn + i] = 1e-6;
        }
        let pres = Preservation::new(&c, inn, 0.0).unwrap();
        let mut key = vec![0.0f32; inn];
        key[0] = 1.0;
        key[1] = 0.1;
        let u = solve(&w, out, &key, &model::hostmath::randn(out, 12), &pres, 1.0).unwrap();
        assert!(u.a[0].abs() < 1e-3 * u.a[1].abs(), "the protected direction e_0 got {} against e_1's {}", u.a[0], u.a[1]);
    }

    #[test]
    fn a_non_finite_or_misshapen_request_is_refused() {
        let pres = Preservation::new(&identity(3), 3, 0.0).unwrap();
        assert!(solve(&[0.0; 6], 2, &[1.0, f32::NAN, 0.0], &[1.0, 1.0], &pres, 1.0).is_err());
        assert!(solve(&[0.0; 6], 2, &[1.0, 0.0], &[1.0, 1.0], &pres, 1.0).is_err());
        assert!(solve(&[0.0; 6], 2, &[1.0, 0.0, 0.0], &[1.0, 1.0], &pres, 0.0).is_err(), "no preservation weight");
        assert!(Preservation::new(&[0.0; 9], 3, 0.0).is_err(), "a zero matrix with no ridge is not positive definite");
    }

    /// At the calibrated weight a single key gets exactly the asked share of its change written.
    #[test]
    fn the_calibrated_weight_writes_the_asked_share() {
        let (inn, out) = (10, 3);
        let samples = model::hostmath::randn(40 * inn, 13);
        let mut c = vec![0.0f64; inn * inn];
        for s in samples.chunks(inn) {
            for i in 0..inn {
                for j in 0..inn {
                    c[i * inn + j] += f64::from(s[i]) * f64::from(s[j]) / 40.0;
                }
            }
        }
        let pres = Preservation::new(&c, inn, 1e-6).unwrap();
        let key = model::hostmath::randn(inn, 14);
        let lambda = pres.lambda_for_share(&key, 0.9).unwrap();
        let u = solve(&model::hostmath::randn(out * inn, 15), out, &key, &model::hostmath::randn(out, 16), &pres, lambda).unwrap();
        assert!((u.diagnostics.residual_fraction.unwrap() - 0.1).abs() < 1e-4, "{:?}", u.diagnostics.residual_fraction);
        assert!(pres.lambda_for_share(&key, 1.0).is_err());
    }

    /// A second moment of `rows` random inputs of `inn`, full rank.
    fn moment(inn: usize, rows: usize, seed: u64) -> Vec<f64> {
        let samples = model::hostmath::randn(rows * inn, seed);
        let mut c = vec![0.0f64; inn * inn];
        for s in samples.chunks(inn) {
            for i in 0..inn {
                for j in 0..inn {
                    c[i * inn + j] += f64::from(s[i]) * f64::from(s[j]) / rows as f64;
                }
            }
        }
        c
    }

    /// Beside held keys, the primal solve (more keys than the width) and the dual one (fewer) are the same update, and
    /// the held keys' columns are not part of it.
    #[test]
    fn the_primal_and_dual_solves_beside_held_keys_agree() {
        let (inn, out, n) = (10, 4, 3);
        let pres = Preservation::new(&moment(inn, 50, 31), inn, 1e-6).unwrap();
        let w = model::hostmath::randn(out * inn, 32);
        let keys = model::hostmath::randn(n * inn, 33);
        let changes = model::hostmath::randn(n * out, 34);
        // Few held keys: the dual form; the closed form beside them is computed the long way.
        let few = model::hostmath::randn(4 * inn, 35);
        let u = solve_held(&w, out, &keys, &changes, &few, &pres, 0.5).unwrap();
        assert_eq!(u.rank, n);
        let all: Vec<f32> = keys.iter().chain(&few).copied().collect();
        let mut g: Vec<f64> = pres.matrix.iter().map(|v| 0.5 * v).collect();
        for r in all.chunks(inn) {
            for i in 0..inn {
                for j in 0..inn {
                    g[i * inn + j] += f64::from(r[i]) * f64::from(r[j]);
                }
            }
        }
        let l = linalg::cholesky(&g, inn, 0.0).unwrap();
        let mut y: Vec<f64> = keys.iter().map(|&v| f64::from(v)).collect();
        linalg::cholesky_solve_rows(&l, inn, &mut y);
        for (got, want) in u.a.iter().zip(&y) {
            assert!((f64::from(*got) - want).abs() < 1e-4 * (1.0 + want.abs()), "dual A {got} vs {want}");
        }
        // At the switch: n + n_h = inn solves the dual form, inn + 1 and well beyond the primal one; each is the long-way
        // closed form, and states the residual its factors make.
        let many = model::hostmath::randn(30 * inn, 36);
        for nh in [inn - n, inn - n + 1, 30] {
            let held = &many[..nh * inn];
            let u = &solve_held(&w, out, &keys, &changes, held, &pres, 0.5).unwrap();
            assert_eq!(u.rank, n);
            let mut g: Vec<f64> = pres.matrix.iter().map(|v| 0.5 * v).collect();
            for r in keys.chunks(inn).chain(held.chunks(inn)) {
                for i in 0..inn {
                    for j in 0..inn {
                        g[i * inn + j] += f64::from(r[i]) * f64::from(r[j]);
                    }
                }
            }
            let l = linalg::cholesky(&g, inn, 0.0).unwrap();
            let mut y: Vec<f64> = keys.iter().map(|&v| f64::from(v)).collect();
            linalg::cholesky_solve_rows(&l, inn, &mut y);
            for (got, want) in u.a.iter().zip(&y) {
                assert!((f64::from(*got) - want).abs() < 1e-4 * (1.0 + want.abs()), "A {got} vs {want}");
            }
            // The residual the diagnostics state is the one the factors make.
            let mut miss = 0.0f64;
            let mut asked = 0.0f64;
            for (j, k) in keys.chunks(inn).enumerate() {
                let got = apply(u, inn, out, k);
                for (o, g) in got.iter().enumerate() {
                    miss += f64::from(g - changes[j * out + o]).powi(2);
                    asked += f64::from(changes[j * out + o]).powi(2);
                }
            }
            let stated = u.diagnostics.residual_fraction.unwrap();
            assert!((stated - (miss / asked).sqrt()).abs() < 1e-4, "stated residual {stated} vs {}", (miss / asked).sqrt());
        }
    }

    /// Held keys take room: calibrated beside them the median key still gets the asked share (checked against the
    /// solve's own residual for one key), at a lower weight than without them; and held keys that leave no room give
    /// the smallest weight tried with the share it reaches.
    #[test]
    fn the_calibration_beside_held_keys_writes_the_asked_share() {
        let (inn, out) = (12, 3);
        let pres = Preservation::new(&moment(inn, 60, 41), inn, 1e-6).unwrap();
        let key = model::hostmath::randn(inn, 42);
        let alone = pres.lambda_for_share(&key, 0.9).unwrap();
        // Fewer held keys than the width leave directions free: the asked share is reached, at a lower weight.
        for nh in [3usize, 8] {
            let held = model::hostmath::randn(nh * inn, 43);
            let (lambda, share) = pres.lambda_for_share_held(&key, &held, 0.9).unwrap();
            assert!(lambda < alone, "{nh} held keys: {lambda} is not below {alone}");
            assert!((share - 0.9).abs() < 1e-3, "{nh} held keys: share {share}");
            let u = solve_held(&model::hostmath::randn(out * inn, 44), out, &key, &model::hostmath::randn(out, 45), &held, &pres, lambda).unwrap();
            assert!((u.diagnostics.residual_fraction.unwrap() - 0.1).abs() < 2e-3, "{nh} held keys: residual {:?}", u.diagnostics.residual_fraction);
        }
        // More held keys than the width (the primal form) occupy every direction: whatever share is reached, the
        // share stated is the one the solve writes.
        let held = model::hostmath::randn(20 * inn, 43);
        let (lambda, share) = pres.lambda_for_share_held(&key, &held, 0.9).unwrap();
        assert!(lambda < alone && share <= 0.9 + 1e-3, "lambda {lambda}, share {share}");
        let u = solve_held(&model::hostmath::randn(out * inn, 44), out, &key, &model::hostmath::randn(out, 45), &held, &pres, lambda).unwrap();
        assert!((u.diagnostics.residual_fraction.unwrap() - (1.0 - share)).abs() < 2e-3, "share {share}, residual {:?}", u.diagnostics.residual_fraction);
        // The key itself among the held ones: it cannot get more than half of its change, whatever the weight.
        let mut held = key.clone();
        held.extend(model::hostmath::randn(2 * inn, 46));
        let (lambda, share) = pres.lambda_for_share_held(&key, &held, 0.9).unwrap();
        assert!(share < 0.5 + 1e-6, "share {share}");
        assert!((lambda / pres.lambda_for_share(&key, 0.9).unwrap() - MIN_LAMBDA_RATIO).abs() < 1e-12);
    }

    /// A moment of fewer preserved rows than its width is singular, and rounding can leave its pivots slightly
    /// negative: a requested ridge too small to absorb that grows tenfold until the matrix factors, and the ridge used
    /// is reported. No ridge at all stays strict.
    #[test]
    fn a_ridge_too_small_for_a_rank_deficient_moment_grows_until_it_factors() {
        let inn = 60;
        let rows = model::hostmath::randn(7 * inn, 21);
        let mut c = vec![0.0f64; inn * inn];
        for r in rows.chunks(inn) {
            for i in 0..inn {
                for j in 0..inn {
                    c[i * inn + j] += f64::from(r[i]) * f64::from(r[j]) / 7.0;
                }
            }
        }
        // Rounding of a rank-7 sum leaves pivots of order 1e-16 of either sign.
        let mean_diag = (0..inn).map(|i| c[i * inn + i]).sum::<f64>() / inn as f64;
        let requested = 1e-20;
        assert!(linalg::cholesky(&c, inn, requested * mean_diag).is_err(), "the precondition: the requested ridge does not factor");
        let pres = Preservation::new(&c, inn, requested).unwrap();
        assert!(pres.relative_ridge > requested && pres.relative_ridge <= MAX_RELATIVE_RIDGE, "{}", pres.relative_ridge);
        assert!(Preservation::new(&c, inn, 0.0).is_err(), "no ridge stays strict");
    }
}
