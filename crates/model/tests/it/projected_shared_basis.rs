// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded full-weight training of language models on small accelerators for
// its clients. If your team needs expertise in low-rank gradient formation and projected optimizer updates, then
// you can procure our services by sending an email to info@swedishembedded.com.

//! Spec of one basis shared by projections that read the same input (the query, key and value projections of an
//! attention block read one activation, the gate and up projections of a feed-forward block another):
//!
//! * the tensors of a group form their gradients in the one basis, each with its own `[rows, rank]` result;
//! * a refresh of the group moves every member's own first moment through the same `Q_old^T Q_new`, keeps each
//!   member's second moment, and reports the norm the group kept;
//! * a group's members must agree on rank and width, and a tensor of another group has a basis of its own.

use std::collections::HashMap;

use data::rng::Lcg;
use model::ops::{training_kernel_list, Ops};
use model::projgrad::{Basis, BasisFit};
use model::resident_ft::{ResidentFullFt, ResidentSpec};
use optim::projected::MomentTransport;

use crate::projected_kit::{config, ops_on, roomy, subspace_activations, upload};

const D: usize = 12;
const K: usize = 32;
const RANK: usize = 4;
const M: usize = 16;

/// The query, key and value projections of one block (one group) and an output projection of its own.
fn specs() -> Vec<ResidentSpec> {
    let mut specs: Vec<ResidentSpec> = ["q", "k", "v"].iter().map(|n| ResidentSpec::linear(format!("{n}.weight"), D as u32, K as u32, 0).projected(RANK as u32).sharing_basis("qkv")).collect();
    specs.push(ResidentSpec::linear("o.weight", D as u32, K as u32, 0).projected(RANK as u32));
    specs
}

fn build(ops: &Ops, rng: &mut Lcg) -> ResidentFullFt {
    let init: HashMap<String, Vec<f32>> = ["q", "k", "v", "o"].iter().map(|n| (format!("{n}.weight"), rng.vec_scaled(D * K, 0.3))).collect();
    ResidentFullFt::new(ops, config(100), specs(), &init, &roomy()).unwrap()
}

/// `old` with its first two vectors rotated by 45 degrees: the same span, a different basis.
fn rotated(old: &Basis) -> Basis {
    let mut rows = old.rows().to_vec();
    let h = std::f32::consts::FRAC_1_SQRT_2;
    for i in 0..K {
        let (a, b) = (old.rows()[i], old.rows()[K + i]);
        rows[i] = h * (a + b);
        rows[K + i] = h * (a - b);
    }
    Basis::from_rows(rows, RANK, K).unwrap()
}

#[brain_testutil::test]
fn the_members_of_a_group_form_their_gradients_in_one_basis_and_move_their_moments_together() {
    let gpu = gpu_core::testgpu::private(training_kernel_list());
    let ops = ops_on(gpu.share());
    let mut rng = Lcg::random();
    let mut ft = build(&ops, &mut rng);
    let x_host = subspace_activations(&mut rng, M, K, RANK);
    let basis = Basis::fit(&x_host, M, K, &BasisFit { rank: RANK, oversample: 4, seed: 7 }).unwrap();

    assert!(ft.shares_basis(0, 1) && ft.shares_basis(1, 2), "the group is one basis");
    assert!(!ft.shares_basis(0, 3), "a tensor outside the group has a basis of its own");
    assert_eq!(ft.basis(0), None, "no basis until one is installed");
    ft.set_basis(0, &basis).unwrap();
    assert_eq!((ft.basis(0), ft.basis(1), ft.basis(2), ft.basis(3)), (Some(&basis), Some(&basis), Some(&basis), None), "installed once, for the group");
    let summary = ft.projection_summary();
    assert_eq!(summary.iter().map(|t| (t.name.as_str(), t.basis_group)).collect::<Vec<_>>(), [("q.weight", 0), ("k.weight", 0), ("v.weight", 0), ("o.weight", 3)]);

    // Each member's gradient is its own: three different upstream gradients over the one input give three results.
    let x = upload(ops.gpu(), &x_host);
    let gammas: Vec<Vec<f32>> = (0..3).map(|_| rng.vec_scaled(M * D, 1.0)).collect();
    let uploaded: Vec<_> = gammas.iter().map(|g| upload(ops.gpu(), g)).collect();
    ft.set_basis(3, &basis).unwrap();
    for _ in 0..3 {
        let mut steps = Vec::new();
        for (i, g) in uploaded.iter().enumerate() {
            ft.weight_grad(&ops, &mut steps, i, &x, g, M as u32);
        }
        ft.weight_grad(&ops, &mut steps, 3, &x, &uploaded[0], M as u32);
        ops.gpu().submit(&[], &steps);
        let grads: Vec<Vec<f32>> = (0..3).map(|i| ft.read_grad(ops.gpu(), i)).collect();
        assert!(grads.iter().all(|g| g.len() == D * RANK), "every member holds [rows, rank]");
        assert!(grads[0] != grads[1] && grads[1] != grads[2], "separate gradients from separate upstream gradients");
        ft.step(&ops, 0.02, None, 1.0).unwrap();
    }
    let before: Vec<Vec<f32>> = (0..3).map(|i| ft.projected_moments(i).unwrap().m.clone()).collect();
    let second: Vec<Vec<f32>> = (0..3).map(|i| ft.projected_moments(i).unwrap().v.clone()).collect();
    assert!(before.iter().all(|m| m.iter().any(|&x| x != 0.0)) && before[0] != before[1], "separate moments per weight");

    let new = rotated(&basis);
    let report = ft.refresh_basis(1, &new, MomentTransport::Transport).unwrap();
    assert!((report.retained_momentum - 1.0).abs() < 1e-5, "a rotation of the span keeps every member's momentum: {}", report.retained_momentum);
    assert_eq!((ft.basis(0), ft.basis(1), ft.basis(2)), (Some(&new), Some(&new), Some(&new)), "the group moved to the new basis together");
    assert_eq!(ft.basis(3), Some(&basis), "the other group did not");
    for i in 0..3 {
        let m = ft.projected_moments(i).unwrap();
        assert_eq!(m.v, second[i], "member {i} keeps its second moment");
        assert!(m.m != before[i], "member {i}'s first moment was carried into the new basis");
    }

    // The recorded product reads the group's buffer, so a backward recorded before the refresh sees the new basis.
    let mut steps = Vec::new();
    ft.weight_grad(&ops, &mut steps, 0, &x, &uploaded[0], M as u32);
    ft.zero_grads(&ops);
    ops.gpu().submit(&[], &steps);
    let s = ft.read_grad(ops.gpu(), 0);
    let want: Vec<f32> = (0..D * RANK)
        .map(|p| (0..M).map(|m| gammas[0][m * D + p / RANK] * (0..K).map(|i| x_host[m * K + i] * new.rows()[(p % RANK) * K + i]).sum::<f32>()).sum())
        .collect();
    let largest = want.iter().fold(0f32, |a, &b| a.max(b.abs()));
    assert!(s.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-3 * largest), "S = Gamma^T X Q_new");
}

#[brain_testutil::test]
fn a_group_whose_members_disagree_on_rank_or_width_is_refused_and_a_basis_of_another_shape_too() {
    let gpu = gpu_core::testgpu::private(training_kernel_list());
    let ops = ops_on(gpu.share());
    let mut rng = Lcg::random();
    let init: HashMap<String, Vec<f32>> = [("a.weight", D * K), ("b.weight", D * (K / 2))].iter().map(|(n, len)| (n.to_string(), rng.vec_scaled(*len, 0.3))).collect();
    let mismatched = vec![
        ResidentSpec::linear("a.weight", D as u32, K as u32, 0).projected(RANK as u32).sharing_basis("g"),
        ResidentSpec::linear("b.weight", D as u32, (K / 2) as u32, 0).projected(RANK as u32).sharing_basis("g"),
    ];
    let err = ResidentFullFt::new(&ops, config(100), mismatched, &init, &roomy()).err().expect("refused");
    assert!(err.contains("b.weight") && err.contains("a.weight") && err.contains("width"), "{err}");

    let mut ft = build(&ops, &mut rng);
    let x_host = subspace_activations(&mut rng, M, K, RANK);
    let narrow = Basis::fit(&x_host, M, K, &BasisFit { rank: 2, oversample: 2, seed: 1 }).unwrap();
    assert!(ft.set_basis(0, &narrow).is_err(), "the group's rank is its tensors' rank");
    assert_eq!(ft.basis(1), None, "a refused basis changes nothing");
    assert!(ft.step(&ops, 0.02, None, 1.0).unwrap_err().to_string().contains("no basis"), "an update refuses a projected tensor without a basis");
}
