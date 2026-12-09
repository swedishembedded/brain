// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of vision encoders for its clients. If your team
// needs expertise in changing how a model dispatches its kernels without moving its numbers then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The SAM-1 tower's numbers and dispatches, pinned at the tiny HD-branch tower on the device the binary's `--device`
//! names (the CPU by default): one training step's objective, output and every parameter gradient, an inference
//! build's output, and the per-kernel census of what each dispatched (kernel name, calls, and the work its parameters
//! describe). Not a parity test (that is `parity.rs` and the finite-difference gradcheck): a characterization, so a
//! change to how the tower dispatches has to leave both where they were (`brain_testutil::pinned`;
//! `-- --param pins=exact` also requires every bit, on the host the digests were recorded on).

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, text_digest, PerBackend, Pins};
use sam1::{init_dense, SamEncoder, SamViTConfig, PIPELINES};

/// Within this fraction of a tensor's pinned norm in its backend's own table: a backend reorders no reduction
/// between runs, so this only absorbs another host's math library.
const REL: f64 = 1e-6;

/// seed: frozen - the pins below were measured at this init
const SEED: u64 = 0x5a1;

/// One line per dispatched kernel: its name, calls and the work its parameters describe.
fn census(report: gpu_core::cost::CostReport) -> Vec<String> {
    let covered = report.by_kernel.iter().map(|(name, k)| format!("{name} calls={} flops={} int_ops={} bytes={}", k.calls, k.cost.flops, k.cost.int_ops, k.cost.bytes));
    let uncovered = report.uncovered.iter().map(|(name, calls)| format!("{name} calls={calls} (no cost formula)"));
    covered.chain(uncovered).collect()
}

/// The objective, the output and every parameter's gradient of one forward and backward of a trainable tower.
#[brain_testutil::test]
fn the_training_step_stays_pinned() {
    let cfg = SamViTConfig::tiny_hd();
    let t = SamEncoder::with_dense_init(gpu_core::testgpu::dev(&PIPELINES), cfg, SEED);
    let recording = gpu_core::cost::Recording::live();
    t.zero_grads();
    let objective = t.objective();
    t.backward();
    t.gpu.poll_wait();
    let lines = census(recording.take());
    let mut outs = vec![("objective".to_string(), vec![objective]), ("output".to_string(), t.gpu.read(t.output(), t.out_len()))];
    let mut names = t.param_names();
    names.sort();
    outs.extend(names.into_iter().map(|name| {
        let g = t.read_grad(&name);
        (name, g)
    }));
    println!("sam1 training step: census {:#018x}", text_digest(&lines));
    assert_device_pinned("sam1 training step", &outs, TRAIN_STEP, REL);
    assert_device_text_pinned("sam1 training step census", &lines, TRAIN_STEP_CENSUS);
}

/// The output of an inference build (frozen weights, no backward scratch), which takes the fused attention where the
/// device runs it.
#[brain_testutil::test]
fn the_inference_forward_stays_pinned() {
    let cfg = SamViTConfig::tiny_hd();
    let init = init_dense(&cfg, SEED);
    let t = SamEncoder::new_inference(gpu_core::testgpu::dev(&PIPELINES), cfg, &init, SEED);
    let recording = gpu_core::cost::Recording::live();
    t.run();
    t.gpu.poll_wait();
    let lines = census(recording.take());
    let outs = vec![("output".to_string(), t.gpu.read(t.output(), t.out_len()))];
    println!("sam1 inference forward: census {:#018x}", text_digest(&lines));
    assert_device_pinned("sam1 inference forward", &outs, INFERENCE, REL);
    assert_device_text_pinned("sam1 inference forward census", &lines, INFERENCE_CENSUS);
}

/// The tower builds a `model::ops::Ops` on its `Gpu`, which needs the whole façade set.
#[brain_testutil::test]
fn the_pipeline_list_holds_the_facade_set() {
    model::ops::assert_kernel_list_complete(&PIPELINES);
}

const TRAIN_STEP: &PerBackend = &[
("cpu", Pins {
    bits: 0x8f4f718a6a19436b,
    tensors: &[
        ("objective", 7.656496047973633e0, -7.656496047973633e0),
        ("output", 1.6417499531368207e1, -4.244924813508987e0),
        ("vision.sam.blocks.0.attn.proj.bias", 1.6051688282481766e1, 1.2408543542027473e1),
        ("vision.sam.blocks.0.attn.proj.weight", 2.4029532348683084e1, -4.7936620730906725e0),
        ("vision.sam.blocks.0.attn.qkv.bias", 1.2251986569024465e1, 5.735881442541995e0),
        ("vision.sam.blocks.0.attn.qkv.weight", 2.39665849295192e1, 1.3549914105562493e1),
        ("vision.sam.blocks.0.attn.rel_pos_h", 3.277554336485509e0, -2.437056388705969e0),
        ("vision.sam.blocks.0.attn.rel_pos_w", 2.1566106520172292e0, -2.030794797465205e0),
        ("vision.sam.blocks.0.mlp.fc1.bias", 4.198208506468454e0, -1.9589279517531395e0),
        ("vision.sam.blocks.0.mlp.fc1.weight", 1.471703375672327e1, 1.628803284652531e1),
        ("vision.sam.blocks.0.mlp.fc2.bias", 1.4363995013699045e1, 1.2762724801898003e1),
        ("vision.sam.blocks.0.mlp.fc2.weight", 2.3140314839125452e1, 2.8978496838826686e1),
        ("vision.sam.blocks.0.norm1.bias", 9.456473113528288e0, -2.861384242773056e0),
        ("vision.sam.blocks.0.norm1.weight", 3.751899242690544e0, 1.706781379878521e0),
        ("vision.sam.blocks.0.norm2.bias", 3.5436856130751218e0, 1.399101734161377e0),
        ("vision.sam.blocks.0.norm2.weight", 2.975229499023384e0, -5.498486161231995e0),
        ("vision.sam.blocks.1.attn.proj.bias", 1.0107938465414493e1, 1.209177453815937e1),
        ("vision.sam.blocks.1.attn.proj.weight", 2.242887746583271e1, -2.505238755699247e1),
        ("vision.sam.blocks.1.attn.qkv.bias", 6.168734167863918e0, -6.711872299783863e0),
        ("vision.sam.blocks.1.attn.qkv.weight", 1.8563684880679595e1, -5.466920854058117e0),
        ("vision.sam.blocks.1.attn.rel_pos_h", 1.0057723769309739e0, -6.225989060476422e-1),
        ("vision.sam.blocks.1.attn.rel_pos_w", 1.9750636187023367e0, -1.4129324576351792e0),
        ("vision.sam.blocks.1.mlp.fc1.bias", 4.3146891757914885e0, -4.9182784743607044e-1),
        ("vision.sam.blocks.1.mlp.fc1.weight", 1.4133101404602712e1, -2.989798247057479e0),
        ("vision.sam.blocks.1.mlp.fc2.bias", 9.132007739740876e0, 1.7158441342413425e1),
        ("vision.sam.blocks.1.mlp.fc2.weight", 1.7153441002536734e1, -1.2633943099528551e1),
        ("vision.sam.blocks.1.norm1.bias", 5.381796096877205e0, -2.0738925337791443e0),
        ("vision.sam.blocks.1.norm1.weight", 3.6128040911237718e0, -1.2380868792533875e0),
        ("vision.sam.blocks.1.norm2.bias", 2.77597624484862e0, -2.316788248717785e0),
        ("vision.sam.blocks.1.norm2.weight", 2.613822777746667e0, -2.609648520126939e0),
        ("vision.sam.blocks.2.attn.proj.bias", 3.3313416679455607e0, 6.910087667405605e0),
        ("vision.sam.blocks.2.attn.proj.weight", 1.2988262200910807e1, -9.708406284451485e0),
        ("vision.sam.blocks.2.attn.qkv.bias", 3.197687311866696e0, 1.3699089273936806e0),
        ("vision.sam.blocks.2.attn.qkv.weight", 1.146429778173578e1, -1.63820196375018e1),
        ("vision.sam.blocks.2.attn.rel_pos_h", 5.808835450058479e-1, -1.6142524196766317e-1),
        ("vision.sam.blocks.2.attn.rel_pos_w", 6.351246036360064e-1, -8.789016492664814e-2),
        ("vision.sam.blocks.2.mlp.fc1.bias", 1.7247458007592216e0, -2.3713842034339905e-1),
        ("vision.sam.blocks.2.mlp.fc1.weight", 6.101646252954312e0, 5.359535016410518e0),
        ("vision.sam.blocks.2.mlp.fc2.bias", 2.1373912030756705e0, 4.035301588475704e0),
        ("vision.sam.blocks.2.mlp.fc2.weight", 3.6086385571484407e0, -2.9053456112742424e0),
        ("vision.sam.blocks.2.norm1.bias", 2.802437289999688e0, 4.418644942343235e0),
        ("vision.sam.blocks.2.norm1.weight", 2.1119883653701246e0, -1.9673095056787133e0),
        ("vision.sam.blocks.2.norm2.bias", 1.4679973500459922e0, 1.3195140343159437e0),
        ("vision.sam.blocks.2.norm2.weight", 1.5836313841845577e0, -1.9351476775482297e0),
        ("vision.sam.compress.conv1.weight", 1.3488970281929674e1, 1.4806426588445902e1),
        ("vision.sam.compress.conv2.weight", 2.269914889731523e1, 2.8589713156223297e1),
        ("vision.sam.hd_alpha", 6.549902439117432e0, -6.549902439117432e0),
        ("vision.sam.neck.conv1.weight", 1.0385535614576684e1, 2.219077728688717e0),
        ("vision.sam.neck.conv2.weight", 1.7114350988104e1, 5.177847053855658e0),
        ("vision.sam.neck.norm1.bias", 2.8457428462098315e0, -2.5913715958595276e0),
        ("vision.sam.neck.norm1.weight", 1.7115643009640669e0, -1.9572618678212166e0),
        ("vision.sam.neck.norm2.bias", 1.4699530252633919e0, 1.2374633252620697e0),
        ("vision.sam.neck.norm2.weight", 1.9874384103072666e0, 2.592713065445423e0),
        ("vision.sam.neck_hd.conv1.weight", 1.7751131888959353e1, -1.1763108974322677e1),
        ("vision.sam.neck_hd.conv2.weight", 1.0494998261080172e1, 5.705715012736619e-1),
        ("vision.sam.neck_hd.norm1.bias", 1.6948216969314707e0, 2.609817050397396e0),
        ("vision.sam.neck_hd.norm1.weight", 2.0074224075035647e0, -3.259388133883476e-1),
        ("vision.sam.neck_hd.norm2.bias", 1.1283601319516792e0, 9.498971179127693e-1),
        ("vision.sam.neck_hd.norm2.weight", 2.8594497219389563e0, -4.264684695750475e0),
        ("vision.sam.patch_embed.bias", 3.9953606983927486e1, -4.81748628616333e0),
        ("vision.sam.patch_embed.weight", 1.4890777114211152e1, -4.874175296165049e0),
        ("vision.sam.pos_embed", 1.5028244113589082e1, 1.703185890149325e1),
    ],
}),
("software", Pins {
    bits: 0xc293e965262f324b,
    tensors: &[
        ("objective", 7.656498908996582e0, -7.656498908996582e0),
        ("output", 1.6417500053797244e1, -4.244925692677498e0),
        ("vision.sam.blocks.0.attn.proj.bias", 1.605169227720831e1, 1.2408529549837112e1),
        ("vision.sam.blocks.0.attn.proj.weight", 2.4029533085498173e1, -4.793672445695847e0),
        ("vision.sam.blocks.0.attn.qkv.bias", 1.2251986522226844e1, 5.735885849685474e0),
        ("vision.sam.blocks.0.attn.qkv.weight", 2.396658881987054e1, 1.354990614525741e1),
        ("vision.sam.blocks.0.attn.rel_pos_h", 3.2775541925278384e0, -2.4370573833584785e0),
        ("vision.sam.blocks.0.attn.rel_pos_w", 2.1566112080511455e0, -2.030795469880104e0),
        ("vision.sam.blocks.0.mlp.fc1.bias", 4.198208482838209e0, -1.9589266665279865e0),
        ("vision.sam.blocks.0.mlp.fc1.weight", 1.4717035397368738e1, 1.628805139940232e1),
        ("vision.sam.blocks.0.mlp.fc2.bias", 1.4363991839074629e1, 1.2762704983353615e1),
        ("vision.sam.blocks.0.mlp.fc2.weight", 2.314031812959558e1, 2.8978498007170856e1),
        ("vision.sam.blocks.0.norm1.bias", 9.4564741038088e0, -2.861384391784668e0),
        ("vision.sam.blocks.0.norm1.weight", 3.7518993780835905e0, 1.7067755304742604e0),
        ("vision.sam.blocks.0.norm2.bias", 3.543685458621291e0, 1.3991003781557083e0),
        ("vision.sam.blocks.0.norm2.weight", 2.9752312311037827e0, -5.498494014143944e0),
        ("vision.sam.blocks.1.attn.proj.bias", 1.0107938978006175e1, 1.2091756507754326e1),
        ("vision.sam.blocks.1.attn.proj.weight", 2.242888249112845e1, -2.5052411381620914e1),
        ("vision.sam.blocks.1.attn.qkv.bias", 6.1687346965360605e0, -6.7118668627226725e0),
        ("vision.sam.blocks.1.attn.qkv.weight", 1.8563685894429838e1, -5.4668951843632385e0),
        ("vision.sam.blocks.1.attn.rel_pos_h", 1.005772432816909e0, -6.226009395904839e-1),
        ("vision.sam.blocks.1.attn.rel_pos_w", 1.975064758294285e0, -1.412935177097097e0),
        ("vision.sam.blocks.1.mlp.fc1.bias", 4.314687801786769e0, -4.9183448124676943e-1),
        ("vision.sam.blocks.1.mlp.fc1.weight", 1.4133099086701074e1, -2.9897812698909547e0),
        ("vision.sam.blocks.1.mlp.fc2.bias", 9.132009541402422e0, 1.7158428333699703e1),
        ("vision.sam.blocks.1.mlp.fc2.weight", 1.7153443909664432e1, -1.2633952519856393e1),
        ("vision.sam.blocks.1.norm1.bias", 5.381797705371303e0, -2.073888123035431e0),
        ("vision.sam.blocks.1.norm1.weight", 3.6128049004538165e0, -1.2380929589271545e0),
        ("vision.sam.blocks.1.norm2.bias", 2.7759757673042817e0, -2.316788896918297e0),
        ("vision.sam.blocks.1.norm2.weight", 2.613822097743999e0, -2.609652397222817e0),
        ("vision.sam.blocks.2.attn.proj.bias", 3.331339450120521e0, 6.910084195435047e0),
        ("vision.sam.blocks.2.attn.proj.weight", 1.2988257499507522e1, -9.708395177964121e0),
        ("vision.sam.blocks.2.attn.qkv.bias", 3.1976857737631077e0, 1.3699082453993014e0),
        ("vision.sam.blocks.2.attn.qkv.weight", 1.1464291505659455e1, -1.6382008964988927e1),
        ("vision.sam.blocks.2.attn.rel_pos_h", 5.808836933318531e-1, -1.6142398188821971e-1),
        ("vision.sam.blocks.2.attn.rel_pos_w", 6.351242171995491e-1, -8.789066039025784e-2),
        ("vision.sam.blocks.2.mlp.fc1.bias", 1.7247453056556545e0, -2.371370494365692e-1),
        ("vision.sam.blocks.2.mlp.fc1.weight", 6.101645365696169e0, 5.359535663679708e0),
        ("vision.sam.blocks.2.mlp.fc2.bias", 2.1373897454663817e0, 4.035299651324749e0),
        ("vision.sam.blocks.2.mlp.fc2.weight", 3.608638465988547e0, -2.9053465612232685e0),
        ("vision.sam.blocks.2.norm1.bias", 2.8024351171809605e0, 4.418642668053508e0),
        ("vision.sam.blocks.2.norm1.weight", 2.111987096705809e0, -1.9673103475943208e0),
        ("vision.sam.blocks.2.norm2.bias", 1.4679972589338182e0, 1.3195134717971087e0),
        ("vision.sam.blocks.2.norm2.weight", 1.5836307554767326e0, -1.9351471392437816e0),
        ("vision.sam.compress.conv1.weight", 1.3488969922117976e1, 1.480642170086503e1),
        ("vision.sam.compress.conv2.weight", 2.2699149292927782e1, 2.8589713100343943e1),
        ("vision.sam.hd_alpha", 6.549905776977539e0, -6.549905776977539e0),
        ("vision.sam.neck.conv1.weight", 1.0385534783509398e1, 2.2190732932649553e0),
        ("vision.sam.neck.conv2.weight", 1.7114348502873266e1, 5.177853833884001e0),
        ("vision.sam.neck.norm1.bias", 2.845742531614813e0, -2.5913707613945007e0),
        ("vision.sam.neck.norm1.weight", 1.7115633780609711e0, -1.9572583734989166e0),
        ("vision.sam.neck.norm2.bias", 1.4699530252633919e0, 1.2374633252620697e0),
        ("vision.sam.neck.norm2.weight", 1.9874387320159368e0, 2.592712387442589e0),
        ("vision.sam.neck_hd.conv1.weight", 1.7751147856376146e1, -1.1763096268288791e1),
        ("vision.sam.neck_hd.conv2.weight", 1.0494999308345527e1, 5.705651375465095e-1),
        ("vision.sam.neck_hd.norm1.bias", 1.6948228658514972e0, 2.6098161786794662e0),
        ("vision.sam.neck_hd.norm1.weight", 2.0074215566142875e0, -3.2593274861574173e-1),
        ("vision.sam.neck_hd.norm2.bias", 1.1283601319516792e0, 9.498971179127693e-1),
        ("vision.sam.neck_hd.norm2.weight", 2.8594512696539045e0, -4.264687407761812e0),
        ("vision.sam.patch_embed.bias", 3.995361380276962e1, -4.817509233951569e0),
        ("vision.sam.patch_embed.weight", 1.489078015413572e1, -4.874210117384791e0),
        ("vision.sam.pos_embed", 1.5028248526626305e1, 1.703188726864755e1),
    ],
}),
];
const TRAIN_STEP_CENSUS: &PerBackend<u64> = &[("cpu", 0xf7e04b22fb278e8e), ("software", 0xba929418f4d2078e)];
const INFERENCE: &PerBackend = &[
("cpu", Pins {
    bits: 0x3d7f7b71ec8bc87a,
    tensors: &[
        ("output", 1.6417499531368207e1, -4.244924813508987e0),
    ],
}),
("software", Pins { bits: 0xdf09fa33cdce99db, tensors: &[("output", 1.6417500053797244e1, -4.244925692677498e0)] }),
];
const INFERENCE_CENSUS: &PerBackend<u64> = &[("cpu", 0x249ce684f07719e7), ("software", 0x93b68bea94065717)];
