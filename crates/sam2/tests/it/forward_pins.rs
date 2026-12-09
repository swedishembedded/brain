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
("software", Pins {
    bits: 0xacdd8b4d3c8a8470,
    tensors: &[
        ("image_embed", 2.1205505666381094e2, 5.266816103234887e2),
        ("prompted.masks_all", 5.207593104890078e2, -2.9178618558868766e2),
        ("prompted.iou_all", 1.0562065281770852e0, 9.732723236083984e-3),
        ("prompted.object_score", 1.4362257719039917e0, 1.4362257719039917e0),
        ("tracked.pix_feat_with_mem", 4.5970144897555585e1, -5.835764534771442e0),
        ("tracked.low_res_mask", 2.1003130672841365e2, -1.799679170101881e2),
        ("tracked.object_score", 6.081273555755615e-1, 6.081273555755615e-1),
    ],
}),
];
const VIDEO_CENSUS: &PerBackend<u64> = &[("cpu", 0xeed7f18085b0847b), ("software", 0xc43bb3621b235291)];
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
("software", Pins {
    bits: 0x68c87addca92df88,
    tensors: &[
        ("loss", 1.2046969413757324e1, 1.2046969413757324e1),
        ("sam_mask_decoder.iou_prediction_head.layers.0.bias", 9.981887639325431e-3, -6.169567815959454e-3),
        ("sam_mask_decoder.iou_prediction_head.layers.0.weight", 5.6693881580696236e-2, 5.4648213321343064e-2),
        ("sam_mask_decoder.iou_prediction_head.layers.1.bias", 1.7089882764525156e-2, -3.120333538390696e-3),
        ("sam_mask_decoder.iou_prediction_head.layers.1.weight", 7.075589938427532e-2, 5.879509171063546e-2),
        ("sam_mask_decoder.iou_prediction_head.layers.2.bias", 5.962696077451331e-2, -1.0469336993992329e-2),
        ("sam_mask_decoder.iou_prediction_head.layers.2.weight", 9.094814862278128e-2, 7.908468850655481e-2),
        ("sam_mask_decoder.iou_token.weight", 3.630037955850649e-1, 1.0363378096371889e-2),
        ("sam_mask_decoder.mask_tokens.weight", 7.772486635554456e-1, 2.3002700065262616e-1),
        ("sam_mask_decoder.obj_score_token.weight", 3.8862905252162255e-1, 8.593823062255979e-3),
        ("sam_mask_decoder.output_hypernetworks_mlps.0.layers.0.bias", 6.544769248276184e-1, 1.0666913092136383e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.0.layers.0.weight", 3.7164334071836405e0, -2.712093642447144e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.0.layers.1.bias", 7.237052843445139e-1, -6.73571820370853e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.0.layers.1.weight", 4.254983939759464e0, 4.771353068645112e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.0.layers.2.bias", 1.0134198404232122e0, 1.168555535376072e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.0.layers.2.weight", 2.6675813222152858e0, -1.7151601240038872e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.1.layers.0.bias", 1.9686083790240355e-1, 9.658577130176127e-2),
        ("sam_mask_decoder.output_hypernetworks_mlps.1.layers.0.weight", 1.118476668306533e0, -4.09487673699914e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.1.layers.1.bias", 2.9021178098408307e-1, 5.750879179686308e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.1.layers.1.weight", 1.5512541924006082e0, -3.0436477909679525e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.1.layers.2.bias", 4.800831137523614e-1, 3.409695476293564e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.1.layers.2.weight", 1.7473600988765208e0, -1.7422910439199768e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.2.layers.0.bias", 9.757147923569129e-1, 3.7304217740893364e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.2.layers.0.weight", 5.537279406449881e0, 5.431931453495054e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.2.layers.1.bias", 1.313802788156717e0, -1.0019386932253838e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.2.layers.1.weight", 6.23069297161718e0, 4.840464084169071e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.2.layers.2.bias", 1.398917617806598e0, 6.492524147033691e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.2.layers.2.weight", 6.070636828892522e0, 7.553472228348255e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.3.layers.0.bias", 5.18110800771824e-1, 7.932700216770172e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.3.layers.0.weight", 2.942184811373479e0, -4.287554225629719e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.3.layers.1.bias", 9.759502957110417e-1, 1.799114522524178e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.3.layers.1.weight", 4.103449767861433e0, -8.984667271426588e0),
        ("sam_mask_decoder.output_hypernetworks_mlps.3.layers.2.bias", 1.3593494537095137e0, 7.911542877554893e-1),
        ("sam_mask_decoder.output_hypernetworks_mlps.3.layers.2.weight", 4.036248016999702e0, 3.6467953039100394e0),
        ("sam_mask_decoder.output_upscaling.0.bias", 2.3326131835382233e-1, -7.062543742358685e-2),
        ("sam_mask_decoder.output_upscaling.0.weight", 8.503869596947464e-1, -2.101100220825174e-1),
        ("sam_mask_decoder.output_upscaling.1.bias", 5.137250932546576e-1, -3.002382628619671e-1),
        ("sam_mask_decoder.output_upscaling.1.weight", 6.966777113635935e-1, -5.501430025324225e-1),
        ("sam_mask_decoder.output_upscaling.3.bias", 2.9189535081830638e0, 3.3537437319755554e0),
        ("sam_mask_decoder.output_upscaling.3.weight", 1.5672969172437088e0, 1.1996160047710873e0),
        ("sam_mask_decoder.pred_obj_score_head.layers.0.bias", 2.5094624882312844e-1, -9.528799448162317e-2),
        ("sam_mask_decoder.pred_obj_score_head.layers.0.weight", 1.4250369512909447e0, 1.4458083880017512e0),
        ("sam_mask_decoder.pred_obj_score_head.layers.1.bias", 3.463778955331012e-1, -2.767208161531016e-1),
        ("sam_mask_decoder.pred_obj_score_head.layers.1.weight", 1.5929447664445353e0, -1.5509016800042446e0),
        ("sam_mask_decoder.pred_obj_score_head.layers.2.bias", 5.521193742752075e-1, -5.521193742752075e-1),
        ("sam_mask_decoder.pred_obj_score_head.layers.2.weight", 1.493669587466422e0, -3.382089300081134e0),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.k_proj.bias", 3.5204175468939993e-8, -8.037568477448076e-8),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.k_proj.weight", 2.783403798009719e-1, 6.495607998185733e-1),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.out_proj.bias", 1.2771129361262261e0, 3.1134492941200733e0),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.out_proj.weight", 3.6887138528078363e0, 5.598023688071407e0),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.q_proj.bias", 6.2080372782561274e-2, 2.1202198695391417e-3),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.q_proj.weight", 3.5932964043994464e-1, -3.1996913045441033e-1),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.v_proj.bias", 8.545432782236825e-1, 7.125484314747155e-2),
        ("sam_mask_decoder.transformer.final_attn_token_to_image.v_proj.weight", 4.341650692235038e0, 4.0041435986349825e0),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.k_proj.bias", 1.4409315350167028e-8, 7.210473995655775e-9),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.k_proj.weight", 3.0664191141823546e-2, 4.5050990068602914e-2),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.out_proj.bias", 1.421864198602983e0, -1.7738112714141607e0),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.out_proj.weight", 5.064492860610453e0, -1.969685067597311e0),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.q_proj.bias", 6.670699163718707e-3, 8.613918671471765e-3),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.q_proj.weight", 1.3333207803997287e-2, -9.704278449135018e-3),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.v_proj.bias", 9.456477804990597e-1, -3.6573615903034806e-1),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_image_to_token.v_proj.weight", 5.236878360530322e0, -1.3491502365395718e0),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.k_proj.bias", 9.245540759634464e-9, 1.3998942449688911e-8),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.k_proj.weight", 3.077281767446695e-1, -2.5236430106451735e-1),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.out_proj.bias", 1.0206991872843922e0, 1.3406650014221668e0),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.out_proj.weight", 1.1078641695887186e0, -2.0896418582997285e0),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.q_proj.bias", 8.454900960462745e-2, -1.1589974240632728e-1),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.q_proj.weight", 5.120107428121226e-1, -2.503520051650412e-1),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.v_proj.bias", 4.984157061359703e-1, 3.9937343657948077e-1),
        ("sam_mask_decoder.transformer.layers.0.cross_attn_token_to_image.v_proj.weight", 7.739676852928576e-1, 3.988388168509118e-1),
        ("sam_mask_decoder.transformer.layers.0.mlp.layers.0.bias", 6.810547751574034e-1, 7.309210784733295e-1),
        ("sam_mask_decoder.transformer.layers.0.mlp.layers.0.weight", 4.042479719738076e0, -1.8649517744779587e-1),
        ("sam_mask_decoder.transformer.layers.0.mlp.layers.1.bias", 1.0263657291397315e0, 1.7500938633456826e0),
        ("sam_mask_decoder.transformer.layers.0.mlp.layers.1.weight", 4.002003108833453e0, 3.0200676227686927e0),
        ("sam_mask_decoder.transformer.layers.0.norm1.bias", 1.0110320800183292e0, 1.244878837838769e0),
        ("sam_mask_decoder.transformer.layers.0.norm1.weight", 1.0504429121723784e0, 1.6714434081222862e-2),
        ("sam_mask_decoder.transformer.layers.0.norm2.bias", 1.201774928324904e0, 1.6063501741737127e0),
        ("sam_mask_decoder.transformer.layers.0.norm2.weight", 1.1896186329824046e0, 8.966155361849815e-2),
        ("sam_mask_decoder.transformer.layers.0.norm3.bias", 1.4163430779105888e0, 2.1628853124566376e0),
        ("sam_mask_decoder.transformer.layers.0.norm3.weight", 1.5505838183139249e0, 8.578766316641122e-1),
        ("sam_mask_decoder.transformer.layers.0.norm4.bias", 1.2051261013918682e0, -1.3258881829679012e0),
        ("sam_mask_decoder.transformer.layers.0.norm4.weight", 7.859331214886137e-1, 3.5335566982394084e-1),
        ("sam_mask_decoder.transformer.layers.0.self_attn.k_proj.bias", 5.89056064261055e-9, 2.35741026699543e-9),
        ("sam_mask_decoder.transformer.layers.0.self_attn.k_proj.weight", 1.4422592887253463e-1, -1.8685643932258245e-2),
        ("sam_mask_decoder.transformer.layers.0.self_attn.out_proj.bias", 3.8775738478930877e0, 4.476504892110825e0),
        ("sam_mask_decoder.transformer.layers.0.self_attn.out_proj.weight", 4.138468427538002e0, 1.3508881590387318e0),
        ("sam_mask_decoder.transformer.layers.0.self_attn.q_proj.bias", 1.2900946422219228e-1, -1.3135255663655698e-1),
        ("sam_mask_decoder.transformer.layers.0.self_attn.q_proj.weight", 1.0060494660189148e-1, 1.980186673472417e-2),
        ("sam_mask_decoder.transformer.layers.0.self_attn.v_proj.bias", 3.673234403378727e0, 8.141605332493782e-1),
        ("sam_mask_decoder.transformer.layers.0.self_attn.v_proj.weight", 2.2926592772879872e0, -2.8546076848870143e0),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.k_proj.bias", 2.0266424701695776e-8, -4.260800778865814e-8),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.k_proj.weight", 4.4918268891960676e-2, 5.427925198546291e-3),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.out_proj.bias", 1.0332624250890148e0, -1.4365271255373955e0),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.out_proj.weight", 3.193299252352302e0, 2.299393411289202e0),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.q_proj.bias", 6.728622930883586e-3, -7.4681694713945035e-3),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.q_proj.weight", 3.14655628313087e-2, 3.144328518919792e-2),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.v_proj.bias", 5.907819675387788e-1, 9.887871858663857e-1),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_image_to_token.v_proj.weight", 3.221787572370708e0, 3.3679830836772453e0),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.k_proj.bias", 2.118109118553068e-8, -2.342858351767063e-8),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.k_proj.weight", 6.271190437816594e-1, 1.548353739490267e-1),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.out_proj.bias", 1.1561957924032245e0, 8.747919499874115e-1),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.out_proj.weight", 3.5893193278121074e0, -3.1939265623368556e0),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.q_proj.bias", 9.016013816935167e-2, 1.1931793601252139e-1),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.q_proj.weight", 5.319943711230851e-1, -7.608960795914754e-2),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.v_proj.bias", 6.674675127753691e-1, -6.993811298161745e-1),
        ("sam_mask_decoder.transformer.layers.1.cross_attn_token_to_image.v_proj.weight", 2.9708326553174387e0, 4.39640320953913e0),
        ("sam_mask_decoder.transformer.layers.1.mlp.layers.0.bias", 7.99156948342229e-1, -1.4332694709300995e0),
        ("sam_mask_decoder.transformer.layers.1.mlp.layers.0.weight", 4.597079336738905e0, -6.031469001900405e-1),
        ("sam_mask_decoder.transformer.layers.1.mlp.layers.1.bias", 1.2655170137406624e0, 1.5777307134121656e0),
        ("sam_mask_decoder.transformer.layers.1.mlp.layers.1.weight", 3.3220438192990542e0, -5.319092990364879e0),
        ("sam_mask_decoder.transformer.layers.1.norm1.bias", 1.1803565683980193e0, 1.0480086877942085e0),
        ("sam_mask_decoder.transformer.layers.1.norm1.weight", 1.2950429935535372e0, -6.99369044858031e-1),
        ("sam_mask_decoder.transformer.layers.1.norm2.bias", 1.3045268361268598e0, 9.912875182926655e-1),
        ("sam_mask_decoder.transformer.layers.1.norm2.weight", 1.5932001545749446e0, -6.486293571069837e-1),
        ("sam_mask_decoder.transformer.layers.1.norm3.bias", 1.3900244174066356e0, 1.7499541118741035e0),
        ("sam_mask_decoder.transformer.layers.1.norm3.weight", 1.4553666289402656e0, 5.179926799610257e-1),
        ("sam_mask_decoder.transformer.layers.1.norm4.bias", 1.14514655098914e0, -1.6025131195783615e0),
        ("sam_mask_decoder.transformer.layers.1.norm4.weight", 7.719687391674116e-1, 1.4341385532170534e0),
        ("sam_mask_decoder.transformer.layers.1.self_attn.k_proj.bias", 1.4303917035649716e-8, 1.3546014088205993e-8),
        ("sam_mask_decoder.transformer.layers.1.self_attn.k_proj.weight", 2.36448444264521e-2, -4.802788427059568e-2),
        ("sam_mask_decoder.transformer.layers.1.self_attn.out_proj.bias", 8.125665634897918e-1, 8.545353366062045e-1),
        ("sam_mask_decoder.transformer.layers.1.self_attn.out_proj.weight", 4.947974937131005e0, -6.2545419845264405e0),
        ("sam_mask_decoder.transformer.layers.1.self_attn.q_proj.bias", 3.96582932726676e-3, 6.934158040166949e-3),
        ("sam_mask_decoder.transformer.layers.1.self_attn.q_proj.weight", 2.217335022321865e-2, 1.3453780332383758e-2),
        ("sam_mask_decoder.transformer.layers.1.self_attn.v_proj.bias", 7.046591965270087e-1, 4.3765692273154855e-2),
        ("sam_mask_decoder.transformer.layers.1.self_attn.v_proj.weight", 3.9024539988548557e0, 2.9234666414558887e0),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.k_proj.bias", 7.86287921011273e-9, 8.521055860910565e-9),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.k_proj.weight", 1.7838437312568556e-2, -1.305004383857522e-2),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.out_proj.bias", 6.21500174083399e-1, 2.3154202639125288e-1),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.out_proj.weight", 2.9224922642859372e0, -2.585354208626086e0),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.q_proj.bias", 2.9847056931271345e-3, -2.437743631162448e-3),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.q_proj.weight", 1.4610234429924391e-2, 1.8674768838081945e-2),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.v_proj.bias", 3.1445997659280195e-1, -6.901950133033097e-2),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_image_to_token.v_proj.weight", 1.7836489682999273e0, -1.8931080673792167e0),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.k_proj.bias", 2.2292546249495302e-8, 5.238689482212067e-9),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.k_proj.weight", 5.493852500876079e-1, -1.7282116395654157e-1),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.out_proj.bias", 1.0735303229268247e0, 2.4527224586345255e0),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.out_proj.weight", 3.313636745028297e0, 4.764454352713074e0),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.q_proj.bias", 1.1346397039291754e-1, 1.2441680347546935e-1),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.q_proj.weight", 6.520472462826419e-1, 6.388078776071779e-1),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.v_proj.bias", 8.511513344852552e-1, -2.637612670660019e-1),
        ("sam_mask_decoder.transformer.layers.2.cross_attn_token_to_image.v_proj.weight", 4.022073435604113e0, 1.3750622202060185e0),
        ("sam_mask_decoder.transformer.layers.2.mlp.layers.0.bias", 7.399712634593774e-1, -7.179952170699835e-1),
        ("sam_mask_decoder.transformer.layers.2.mlp.layers.0.weight", 4.326294000121813e0, -1.8171623539092252e0),
        ("sam_mask_decoder.transformer.layers.2.mlp.layers.1.bias", 1.3019066674187312e0, 3.2524710157886147e0),
        ("sam_mask_decoder.transformer.layers.2.mlp.layers.1.weight", 2.8215281472548104e0, -2.310899331845576e0),
        ("sam_mask_decoder.transformer.layers.2.norm1.bias", 1.0808321237038363e0, 2.6719346875324845e0),
        ("sam_mask_decoder.transformer.layers.2.norm1.weight", 1.195839354889465e0, -8.638316602446139e-2),
        ("sam_mask_decoder.transformer.layers.2.norm2.bias", 1.3993016623736734e0, 3.2369144367985427e0),
        ("sam_mask_decoder.transformer.layers.2.norm2.weight", 1.2191146043834429e0, -1.3050144291482866e0),
        ("sam_mask_decoder.transformer.layers.2.norm3.bias", 1.3632274896398415e0, 3.365354505367577e0),
        ("sam_mask_decoder.transformer.layers.2.norm3.weight", 1.1865146658970391e0, -7.304896835994441e-1),
        ("sam_mask_decoder.transformer.layers.2.norm4.bias", 7.412714754451832e-1, 1.9719617906957865e-1),
        ("sam_mask_decoder.transformer.layers.2.norm4.weight", 7.269294062047814e-1, 1.8401696812361479e0),
        ("sam_mask_decoder.transformer.layers.2.self_attn.k_proj.bias", 3.735707071393159e-8, -2.878493887692457e-8),
        ("sam_mask_decoder.transformer.layers.2.self_attn.k_proj.weight", 2.8289066523197418e-2, -6.406764522921549e-3),
        ("sam_mask_decoder.transformer.layers.2.self_attn.out_proj.bias", 8.991098475245805e-1, 2.0884747970849276e0),
        ("sam_mask_decoder.transformer.layers.2.self_attn.out_proj.weight", 4.164359113607078e0, -8.325558906071819e-1),
        ("sam_mask_decoder.transformer.layers.2.self_attn.q_proj.bias", 4.795805930105465e-3, 3.4867550566559657e-3),
        ("sam_mask_decoder.transformer.layers.2.self_attn.q_proj.weight", 2.6003573527047696e-2, 1.5119246964331978e-2),
        ("sam_mask_decoder.transformer.layers.2.self_attn.v_proj.bias", 8.171077994138611e-1, -1.2435040664859116e0),
        ("sam_mask_decoder.transformer.layers.2.self_attn.v_proj.weight", 4.457614146922438e0, 5.994548894414038e0),
        ("sam_mask_decoder.transformer.norm_final_attn.bias", 1.540575793750183e0, 2.901384610682726e0),
        ("sam_mask_decoder.transformer.norm_final_attn.weight", 1.8565815372976788e0, -1.185792371397838e0),
        ("sam_prompt_encoder.no_mask_embed.weight", 1.4420646790038911e0, -1.8919896183069795e0),
    ],
}),
];
const TRAIN_STEP_CENSUS: &PerBackend<u64> = &[("cpu", 0x4b74c3f1e320cb8a), ("software", 0x6c8dabb5690851e6)];

