// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of segmentation models for its clients. If your
// team needs expertise in changing how a model dispatches its kernels without moving its numbers then you can procure
// our services by sending an email to info@swedishembedded.com.

//! SAM 2's numbers and dispatches, pinned at the tests' small model ([`super::tiny`]) on the device the binary's
//! `--device` names (the CPU by default): a prompted frame and a tracked frame of the video path (trunk, neck,
//! prompt encoder, mask decoder, memory encoder and memory attention), one mask-decoder training step's loss and
//! every gradient, and the per-kernel census of what each dispatched (kernel name, calls, and the work its
//! parameters describe). Not a parity test (that is `parity.rs`, `video_parity.rs` and the finite-difference
//! gradcheck): a characterization, so a change to how the model dispatches has to leave both where they were
//! (`brain_testutil::pinned`; `-- --param pins=exact` also requires every bit, on the host the digests were recorded
//! on).

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, lcg_fill, text_digest, PerBackend, Pins};
use sam2::{Prompt, Sam2, Scope, Tracker, PIPELINES};

use super::tiny::{config, trainer, weights};

/// Within this fraction of a tensor's pinned norm in its backend's own table: a backend reorders no reduction
/// between runs, so this only absorbs another host's math library.
const REL: f64 = 1e-6;

/// One line per dispatched kernel: its name, calls and the work its parameters describe.
fn census(report: gpu_core::cost::CostReport) -> Vec<String> {
    let covered = report.by_kernel.iter().map(|(name, k)| format!("{name} calls={} flops={} int_ops={} bytes={}", k.calls, k.cost.flops, k.cost.int_ops, k.cost.bytes));
    let uncovered = report.uncovered.iter().map(|(name, calls)| format!("{name} calls={calls} (no cost formula)"));
    covered.chain(uncovered).collect()
}

/// A point-prompted first frame and a tracked second one: the image embedding, the prompted frame's masks and IoU
/// predictions, and the tracked frame's memory-conditioned feature and best mask.
#[brain_testutil::test]
fn the_video_forward_stays_pinned() {
    // The video path copies object pointers out by bound row, which needs a 64-float-aligned model width, and its
    // memory attention reads the sine encoding as `d_model` channels.
    let cfg = sam2::Sam2Config { d_model: 128, pos_sine_num_pos_feats: 128, ..config() };
    let weights = weights(&cfg, Scope::Video);
    let m = Sam2::new_video(gpu_core::testgpu::dev(&PIPELINES), cfg.clone(), &weights);
    let pixels = 3 * (cfg.image_size * cfg.image_size) as usize;
    let recording = gpu_core::cost::Recording::live();
    // seed: frozen - the pins below were measured on these frames
    let frame0 = m.encode_image(&lcg_fill(pixels, 0x5a2));
    // seed: frozen - the pins below were measured on these frames
    let frame1 = m.encode_image(&lcg_fill(pixels, 0x5a3));
    let mut tracker = Tracker::new(&m, 2, 1);
    let side = cfg.image_size as f32;
    let prompt = Prompt { coords: vec![(0.3 * side, 0.6 * side)], labels: vec![1.0], mask_lowres: None, multimask_output: true };
    let prompted = tracker.prompt(&frame0, 0, &prompt);
    let tracked = tracker.track(&frame1, 1);
    m.gpu.poll_wait();
    let lines = census(recording.take());

    let grid = cfg.image_embedding_size() as usize;
    let embed = cfg.d_model as usize * grid * grid;
    let nmt = cfg.num_mask_tokens() as usize;
    let rd = |b: &gpu_core::DeviceBuffer, n: usize| m.gpu.read(b, n);
    let outs = vec![
        ("image_embed".to_string(), rd(&frame0.image_embed, embed)),
        ("prompted.masks_all".to_string(), rd(&prompted.decoded.masks_all, nmt * 16 * grid * grid)),
        ("prompted.iou_all".to_string(), rd(&prompted.decoded.iou_all, nmt)),
        ("prompted.object_score".to_string(), vec![prompted.object_score]),
        ("tracked.pix_feat_with_mem".to_string(), rd(&tracked.pix_feat_with_mem, embed)),
        ("tracked.low_res_mask".to_string(), rd(&tracked.low_res_mask, 16 * grid * grid)),
        ("tracked.object_score".to_string(), vec![tracked.object_score]),
    ];
    println!("sam2 video forward: census {:#018x}", text_digest(&lines));
    assert_device_pinned("sam2 video forward", &outs, VIDEO, REL);
    assert_device_text_pinned("sam2 video forward census", &lines, VIDEO_CENSUS);
}

/// The loss and every trained parameter's gradient of one mask-decoder training step.
#[brain_testutil::test]
fn the_training_step_stays_pinned() {
    let t = trainer(gpu_core::testgpu::dev(&PIPELINES));
    let recording = gpu_core::cost::Recording::live();
    t.zero_grads();
    let loss = t.loss();
    t.backward();
    t.sam.gpu.poll_wait();
    let lines = census(recording.take());
    let mut outs = vec![("loss".to_string(), vec![loss])];
    let mut names = t.param_names();
    names.sort();
    outs.extend(names.into_iter().map(|name| {
        let g = t.read_grad(&name);
        (name, g)
    }));
    println!("sam2 training step: census {:#018x}", text_digest(&lines));
    assert_device_pinned("sam2 training step", &outs, TRAIN_STEP, REL);
    assert_device_text_pinned("sam2 training step census", &lines, TRAIN_STEP_CENSUS);
}

/// The model builds a `model::ops::Ops` on its `Gpu`, which needs the whole façade set.
#[brain_testutil::test]
fn the_pipeline_list_holds_the_facade_set() {
    model::ops::assert_kernel_list_complete(&PIPELINES);
}

const VIDEO: &PerBackend = &[
("cpu", Pins {
    bits: 0xc1f0fbce95bdbf0c,
    tensors: &[
        ("image_embed", 2.1205504037898703e2, 5.266815106421709e2),
        ("prompted.masks_all", 5.207593863589902e2, -2.917865015864372e2),
        ("prompted.iou_all", 1.0562065602726187e0, 9.732663631439209e-3),
        ("prompted.object_score", 1.4362226724624634e0, 1.4362226724624634e0),
        ("tracked.pix_feat_with_mem", 4.597015072631516e1, -5.8360717464238405e0),
        ("tracked.low_res_mask", 2.100299157891687e2, -1.7996895736455917e2),
        ("tracked.object_score", 6.08207106590271e-1, 6.08207106590271e-1),
    ],
}),
];
const VIDEO_CENSUS: &PerBackend<u64> = &[("cpu", 0xeed7f18085b0847b)];
const TRAIN_STEP: &PerBackend = &[
("cpu", Pins {
    bits: 0xe5cb20eedc0a8f4e,
    tensors: &[
        ("loss", 1.2046969413757324e1, 1.2046969413757324e1),
        ("sam_mask_decoder.iou_prediction_head.layers.0.bias", 9.981887417356611e-3, -6.169567815959454e-3),
        ("sam_mask_decoder.iou_prediction_head.layers.0.weight", 5.669388215243274e-2, 5.464821444184054e-2),
        ("sam_mask_decoder.iou_prediction_head.layers.1.bias", 1.70898823973887e-2, -3.120333654806018e-3),
        ("sam_mask_decoder.iou_prediction_head.layers.1.weight", 7.075589367066709e-2, 5.879508507496212e-2),
        ("sam_mask_decoder.iou_prediction_head.layers.2.bias", 5.9626961424072526e-2, -1.0469341650605202e-2),
        ("sam_mask_decoder.iou_prediction_head.layers.2.weight", 9.094815218746401e-2, 7.9084666329436e-2),
        ("sam_mask_decoder.iou_token.weight", 3.63003849789461e-1, 1.0363928508013487e-2),
        ("sam_mask_decoder.mask_tokens.weight", 7.772487415685199e-1, 2.300269486149773e-1),
        ("sam_mask_decoder.obj_score_token.weight", 3.88629093533255e-1, 8.594357990659773e-3),
        ("sam_mask_decoder.output_hypernetworks_mlps.0.layers.0.bias", 6.544770890895482e-1, 1.0666915532201529e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.0.layers.0.weight", 3.7164344438149457e0, -2.7120958152227104e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.0.layers.1.bias", 7.237054492559941e-1, -6.735719246789813e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.0.layers.1.weight", 4.254985076275386e0, 4.771354985947255e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.0.layers.2.bias", 1.0134200195372964e0, 1.1685557514429092e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.0.layers.2.weight", 2.667581696015743e0, -1.7151588387787342e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.1.layers.0.bias", 1.968608899331254e-1, 9.658578247763216e-2),
        ("sam_mask_decoder.output_hypernetworks_mlps.1.layers.0.weight", 1.1184767748648663e0, -4.094880498450948e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.1.layers.1.bias", 2.9021185286015305e-1, 5.750880241394043e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.1.layers.1.weight", 1.551254282019836e0, -3.043648368329741e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.1.layers.2.bias", 4.800832122160341e-1, 3.409695327281952e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.1.layers.2.weight", 1.747360276724209e0, -1.742291095200926e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.2.layers.0.bias", 9.757146770661138e-1, 3.7304234504699707e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.2.layers.0.weight", 5.53727844765854e0, 5.431930692575406e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.2.layers.1.bias", 1.3138026905205138e0, -1.0019381865859032e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.2.layers.1.weight", 6.2306924084815964e0, 4.840463706757873e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.2.layers.2.bias", 1.3989175457469365e0, 6.492525339126587e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.2.layers.2.weight", 6.0706368668330315e0, 7.553471933118999e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.3.layers.0.bias", 5.181107612876931e-1, 7.932699602097273e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.3.layers.0.weight", 2.942184665456673e0, -4.287554446731519e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.3.layers.1.bias", 9.759501759535915e-1, 1.799114452674985e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.3.layers.1.weight", 4.1034490011597615e0, -8.98466494044078e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.3.layers.2.bias", 1.3593493572838464e0, 7.911544032394886e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.3.layers.2.weight", 4.036247258504986e0, 3.646795813634526e0),
        ("sam_mask_decoder.output_upscaling.0.bias", 2.3326128020248757e-1, -7.062533125281334e-2),
        ("sam_mask_decoder.output_upscaling.0.weight", 8.5038682161696e-1, -2.1011015972180758e-1),
        ("sam_mask_decoder.output_upscaling.1.bias", 5.137249785456264e-1, -3.002380970865488e-1),
        ("sam_mask_decoder.output_upscaling.1.weight", 6.966777781344302e-1, -5.501429522410035e-1),
        ("sam_mask_decoder.output_upscaling.3.bias", 2.9189536142365746e0, 3.353744328022003e0),
        ("sam_mask_decoder.output_upscaling.3.weight", 1.567296808667359e0, 1.1996164603042416e0),
        ("sam_mask_decoder.pred_obj_score_head.layers.0.bias", 2.5094624882312844e-1, -9.528799448162317e-2),
        ("sam_mask_decoder.pred_obj_score_head.layers.0.weight", 1.4250368375746072e0, 1.4458086844533682e0),
        ("sam_mask_decoder.pred_obj_score_head.layers.1.bias", 3.463778955331012e-1, -2.767208161531016e-1),
        ("sam_mask_decoder.pred_obj_score_head.layers.1.weight", 1.5929445443457926e0, -1.5509014171511808e0),
        ("sam_mask_decoder.pred_obj_score_head.layers.2.bias", 5.521193742752075e-1, -5.521193742752075e-1),
        ("sam_mask_decoder.pred_obj_score_head.layers.2.weight", 1.4936694925369196e0, -3.382089078426361e0),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.k_proj.bias", 4.314487055832544e-8, 7.872768037486821e-8),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.k_proj.weight", 2.783402727063993e-1, 6.495601638489461e-1),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.out_proj.bias", 1.2771128335814506e0, 3.1134493183344603e0),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.out_proj.weight", 3.688713570026934e0, 5.598023500642739e0),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.q_proj.bias", 6.208034137388875e-2, 2.120313933119178e-3),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.q_proj.weight", 3.5932940589871104e-1, -3.199689943721751e-1),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.v_proj.bias", 8.545430981617073e-1, 7.125468598678708e-2),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.v_proj.weight", 4.34164971097857e0, 4.004144065489527e0),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.k_proj.bias", 1.4040343598499083e-8, 1.987791620194912e-8),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.k_proj.weight", 3.066418533131271e-2, 4.5050800510807676e-2),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.out_proj.bias", 1.4218641463851536e0, -1.7738114641979337e0),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.out_proj.weight", 5.064492540922223e0, -1.9696832446352346e0),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.q_proj.bias", 6.670708788679774e-3, 8.61395540778176e-3),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.q_proj.weight", 1.3333197881298362e-2, -9.704260246053309e-3),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.v_proj.bias", 9.456477083200233e-1, -3.6573576182127e-1),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.v_proj.weight", 5.236877711021627e0, -1.3491499820302124e0),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.k_proj.bias", 8.414581280543999e-9, 2.0954757928848267e-9),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.k_proj.weight", 3.077281327719616e-1, -2.523643706153962e-1),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.out_proj.bias", 1.0206992153537013e0, 1.3406652193516493e0),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.out_proj.weight", 1.1078641524238184e0, -2.089642048929818e0),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.q_proj.bias", 8.454897738942685e-2, -1.1589969380293041e-1),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.q_proj.weight", 5.120105119198894e-1, -2.5035184025546187e-1),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.v_proj.bias", 4.9841570186928963e-1, 3.99373238789849e-1),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.v_proj.weight", 7.73967738746505e-1, 3.9883915460814023e-1),
        ("sam_mask_decoder.transformer.layers.0.mlp.layers.0.bias", 6.810547287727498e-1, 7.309213727712631e-1),
        ("sam_mask_decoder.transformer.layers.0.mlp.layers.0.weight", 4.042479688441944e0, -1.8649564310908318e-1),
        ("sam_mask_decoder.transformer.layers.0.mlp.layers.1.bias", 1.0263656832030537e0, 1.7500938698649406e0),
        ("sam_mask_decoder.transformer.layers.0.mlp.layers.1.weight", 4.002003195319759e0, 3.0200684733572416e0),
        ("sam_mask_decoder.transformer.layers.0.norm1.bias", 1.0110320906496273e0, 1.2448791321367025e0),
        ("sam_mask_decoder.transformer.layers.0.norm1.weight", 1.0504429897728058e0, 1.671463716775179e-2),
        ("sam_mask_decoder.transformer.layers.0.norm2.bias", 1.2017748082942332e0, 1.6063498659059405e0),
        ("sam_mask_decoder.transformer.layers.0.norm2.weight", 1.1896188365459828e0, 8.966162888100371e-2),
        ("sam_mask_decoder.transformer.layers.0.norm3.bias", 1.4163431496344983e0, 2.1628852824214846e0),
        ("sam_mask_decoder.transformer.layers.0.norm3.weight", 1.550583984867772e0, 8.578766136197373e-1),
        ("sam_mask_decoder.transformer.layers.0.norm4.bias", 1.2051260132699648e0, -1.325888704508543e0),
        ("sam_mask_decoder.transformer.layers.0.norm4.weight", 7.859331171974182e-1, 3.533556191250682e-1),
        ("sam_mask_decoder.transformer.layers.0.self_attn.k_proj.bias", 5.979190547621162e-9, -5.093170329928398e-9),
        ("sam_mask_decoder.transformer.layers.0.self_attn.k_proj.weight", 1.442259427657718e-1, -1.868560726325086e-2),
        ("sam_mask_decoder.transformer.layers.0.self_attn.out_proj.bias", 3.877573796725307e0, 4.47650571167469e0),
        ("sam_mask_decoder.transformer.layers.0.self_attn.out_proj.weight", 4.138468383726059e0, 1.3508850524958689e0),
        ("sam_mask_decoder.transformer.layers.0.self_attn.q_proj.bias", 1.2900947620500763e-1, -1.313525649602525e-1),
        ("sam_mask_decoder.transformer.layers.0.self_attn.q_proj.weight", 1.0060495395392137e-1, 1.9801866244506527e-2),
        ("sam_mask_decoder.transformer.layers.0.self_attn.v_proj.bias", 3.6732346620573204e0, 8.141617327928543e-1),
        ("sam_mask_decoder.transformer.layers.0.self_attn.v_proj.weight", 2.2926593928199988e0, -2.854609407368116e0),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.k_proj.bias", 1.4551835192612997e-8, 1.8873834051191807e-8),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.k_proj.weight", 4.4918230241313604e-2, 5.427677000625408e-3),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.out_proj.bias", 1.0332623728970691e0, -1.4365273816511035e0),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.out_proj.weight", 3.1932988577342987e0, 2.2993952627293766e0),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.q_proj.bias", 6.728619559356257e-3, -7.4681444730231306e-3),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.q_proj.weight", 3.146554711217958e-2, 3.144326361984895e-2),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.v_proj.bias", 5.9078196302503e-1, 9.88787350943312e-1),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.v_proj.weight", 3.221787552069962e0, 3.3679837969102664e0),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.k_proj.bias", 3.704039597085286e-8, 7.011112757027149e-8),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.k_proj.weight", 6.27118954931386e-1, 1.548350371303968e-1),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.out_proj.bias", 1.1561956635266055e0, 8.747921828180552e-1),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.out_proj.weight", 3.5893186851920946e0, -3.193925565239624e0),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.q_proj.bias", 9.016012925938638e-2, 1.193179115653038e-1),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.q_proj.weight", 5.319943480406516e-1, -7.608982356032357e-2),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.v_proj.bias", 6.674673852619097e-1, -6.993807815015316e-1),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.v_proj.weight", 2.970832131029628e0, 4.396400277270004e0),
        ("sam_mask_decoder.transformer.layers.1.mlp.layers.0.bias", 7.991567456913514e-1, -1.433269064873457e0),
        ("sam_mask_decoder.transformer.layers.1.mlp.layers.0.weight", 4.597078158868361e0, -6.0314577864483e-1),
        ("sam_mask_decoder.transformer.layers.1.mlp.layers.1.bias", 1.2655169363592365e0, 1.5777306649833918e0),
        ("sam_mask_decoder.transformer.layers.1.mlp.layers.1.weight", 3.3220436282101002e0, -5.319093233556487e0),
        ("sam_mask_decoder.transformer.layers.1.norm1.bias", 1.1803564290488726e0, 1.048008857294917e0),
        ("sam_mask_decoder.transformer.layers.1.norm1.weight", 1.2950428278995594e0, -6.993688712827861e-1),
        ("sam_mask_decoder.transformer.layers.1.norm2.bias", 1.3045267139988292e0, 9.912875145673752e-1),
        ("sam_mask_decoder.transformer.layers.1.norm2.weight", 1.5931998906884797e0, -6.486290781758726e-1),
        ("sam_mask_decoder.transformer.layers.1.norm3.bias", 1.390024309215276e0, 1.7499539628624916e0),
        ("sam_mask_decoder.transformer.layers.1.norm3.weight", 1.4553665516461625e0, 5.179930776357651e-1),
        ("sam_mask_decoder.transformer.layers.1.norm4.bias", 1.1451464813244505e0, -1.60251344460994e0),
        ("sam_mask_decoder.transformer.layers.1.norm4.weight", 7.719687365545065e-1, 1.434138048440218e0),
        ("sam_mask_decoder.transformer.layers.1.self_attn.k_proj.bias", 1.7165614779063366e-8, -2.4076143745332956e-8),
        ("sam_mask_decoder.transformer.layers.1.self_attn.k_proj.weight", 2.3644782722200042e-2, -4.8027729236309824e-2),
        ("sam_mask_decoder.transformer.layers.1.self_attn.out_proj.bias", 8.125664767286217e-1, 8.545354180969298e-1),
        ("sam_mask_decoder.transformer.layers.1.self_attn.out_proj.weight", 4.947974412885872e0, -6.254542094917269e0),
        ("sam_mask_decoder.transformer.layers.1.self_attn.q_proj.bias", 3.96583548008346e-3, 6.934202638149145e-3),
        ("sam_mask_decoder.transformer.layers.1.self_attn.q_proj.weight", 2.21733869244498e-2, 1.3453906687345807e-2),
        ("sam_mask_decoder.transformer.layers.1.self_attn.v_proj.bias", 7.046590613568736e-1, 4.376614838838577e-2),
        ("sam_mask_decoder.transformer.layers.1.self_attn.v_proj.weight", 3.9024532705562014e0, 2.9234669027919153e0),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.k_proj.bias", 2.121340195481253e-8, -2.5777808332350105e-8),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.k_proj.weight", 1.7838392241428004e-2, -1.3049881074493896e-2),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.out_proj.bias", 6.214999318860276e-1, 2.3154207796324044e-1),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.out_proj.weight", 2.9224911807707916e0, -2.5853533888584934e0),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.q_proj.bias", 2.984697017676919e-3, -2.437720237139729e-3),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.q_proj.weight", 1.461018931376113e-2, 1.8674707252671396e-2),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.v_proj.bias", 3.1445991558934505e-1, -6.901944172568619e-2),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.v_proj.weight", 1.7836486997725935e0, -1.8931058835951262e0),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.k_proj.bias", 3.317591578126843e-8, 9.19681042432785e-9),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.k_proj.weight", 5.493852077881793e-1, -1.72821163025219e-1),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.out_proj.bias", 1.073530354606351e0, 2.4527227226644754e0),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.out_proj.weight", 3.3136365392971943e0, 4.764455537617323e0),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.q_proj.bias", 1.1346391420182542e-1, 1.2441672384738922e-1),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.q_proj.weight", 6.520468823791383e-1, 6.388078349846182e-1),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.v_proj.bias", 8.511514157783288e-1, -2.637611757963896e-1),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.v_proj.weight", 4.022073634482584e0, 1.3750643515377305e0),
        ("sam_mask_decoder.transformer.layers.2.mlp.layers.0.bias", 7.39971318130842e-1, -7.179951872676611e-1),
        ("sam_mask_decoder.transformer.layers.2.mlp.layers.0.weight", 4.326294200594892e0, -1.8171620230132248e0),
        ("sam_mask_decoder.transformer.layers.2.mlp.layers.1.bias", 1.3019066628493459e0, 3.2524710232391953e0),
        ("sam_mask_decoder.transformer.layers.2.mlp.layers.1.weight", 2.821527899100911e0, -2.3109001418051776e0),
        ("sam_mask_decoder.transformer.layers.2.norm1.bias", 1.0808321343563678e0, 2.6719348514452577e0),
        ("sam_mask_decoder.transformer.layers.2.norm1.weight", 1.195839310935022e0, -8.638218138366938e-2),
        ("sam_mask_decoder.transformer.layers.2.norm2.bias", 1.3993015866610086e0, 3.236914310604334e0),
        ("sam_mask_decoder.transformer.layers.2.norm2.weight", 1.2191144137936154e0, -1.305013722856529e0),
        ("sam_mask_decoder.transformer.layers.2.norm3.bias", 1.3632274629963919e0, 3.3653547763824463e0),
        ("sam_mask_decoder.transformer.layers.2.norm3.weight", 1.1865146673689264e0, -7.304894816188607e-1),
        ("sam_mask_decoder.transformer.layers.2.norm4.bias", 7.412712132285676e-1, 1.9719603098928928e-1),
        ("sam_mask_decoder.transformer.layers.2.norm4.weight", 7.269290167172272e-1, 1.8401687815785408e0),
        ("sam_mask_decoder.transformer.layers.2.self_attn.k_proj.bias", 2.1446509864123335e-8, 3.467448550509289e-11),
        ("sam_mask_decoder.transformer.layers.2.self_attn.k_proj.weight", 2.8289028577035642e-2, -6.406732833283968e-3),
        ("sam_mask_decoder.transformer.layers.2.self_attn.out_proj.bias", 8.991097987932555e-1, 2.0884745586663485e0),
        ("sam_mask_decoder.transformer.layers.2.self_attn.out_proj.weight", 4.164358878187551e0, -8.325564035912976e-1),
        ("sam_mask_decoder.transformer.layers.2.self_attn.q_proj.bias", 4.795811090959497e-3, 3.4868170296249446e-3),
        ("sam_mask_decoder.transformer.layers.2.self_attn.q_proj.weight", 2.600360628250301e-2, 1.5119276943437399e-2),
        ("sam_mask_decoder.transformer.layers.2.self_attn.v_proj.bias", 8.171077779876127e-1, -1.2435041479766369e0),
        ("sam_mask_decoder.transformer.layers.2.self_attn.v_proj.weight", 4.4576137913244915e0, 5.9945479290618096e0),
        ("sam_mask_decoder.transformer.norm_final_attn.bias", 1.5405756889643263e0, 2.901384385302663e0),
        ("sam_mask_decoder.transformer.norm_final_attn.weight", 1.8565814945489214e0, -1.185791965574026e0),
        ("sam_prompt_encoder.no_mask_embed.weight", 1.4420645873801525e0, -1.891989786643535e0),
    ],
}),
];
const TRAIN_STEP_CENSUS: &PerBackend<u64> = &[("cpu", 0x4b74c3f1e320cb8a)];

