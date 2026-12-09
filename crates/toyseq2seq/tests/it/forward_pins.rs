// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of encoder-decoder models for its clients. If
// your team needs expertise in changing how a model dispatches its kernels without moving its numbers then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The encoder-decoder's numbers and dispatches, pinned at a fixed small model on the device the binary's `--device`
//! names (the CPU by default): one training step's loss and every parameter gradient, and the per-kernel census of
//! what the step dispatched (kernel name, calls, and the work its parameters describe). Not a parity test (that is
//! the finite-difference `gradcheck::check_seq2seq`): a characterization, so a change to how the model dispatches has
//! to leave both where they were (`brain_testutil::pinned`; `-- --param pins=exact` also requires every bit, on the
//! host the digests were recorded on).

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, text_digest, PerBackend, Pins};
use toyseq2seq::{Seq2Seq, Seq2SeqConfig, IGNORE};

/// Within this fraction of a tensor's pinned norm in its backend's own table: a backend reorders no reduction
/// between runs, so this only absorbs another host's math library.
const REL: f64 = 1e-6;

const B: u32 = 2;
const T: u32 = 6;

/// Encoder and decoder lengths that differ, so the cross-attention is not square.
fn cfg() -> Seq2SeqConfig {
    Seq2SeqConfig { vocab: 23, block_size: T, src_block_size: 5, n_enc: 2, n_dec: 2, d_model: 32, n_heads: 2, d_ff: 64 }
}

/// One line per dispatched kernel: its name, calls and the work its parameters describe.
fn census(report: gpu_core::cost::CostReport) -> Vec<String> {
    let covered = report.by_kernel.iter().map(|(name, k)| format!("{name} calls={} flops={} int_ops={} bytes={}", k.calls, k.cost.flops, k.cost.int_ops, k.cost.bytes));
    let uncovered = report.uncovered.iter().map(|(name, calls)| format!("{name} calls={calls} (no cost formula)"));
    covered.chain(uncovered).collect()
}

/// The loss and every parameter's gradient of one forward and backward, a few decoder positions unsupervised.
#[brain_testutil::test]
fn the_training_step_stays_pinned() {
    let cfg = cfg();
    // seed: frozen - the pins below were measured at this init
    let init = toyseq2seq::init_weights(&cfg, 0x5e2);
    let m = Seq2Seq::new_on(gpu_core::testgpu::dev(&toyseq2seq::model::PIPELINES), cfg.clone(), B, T, &init);
    let src: Vec<u32> = (0..B * 5).map(|i| (i * 7 + 1) % cfg.vocab).collect();
    let tgt: Vec<u32> = (0..B * T).map(|i| (i * 5 + 2) % cfg.vocab).collect();
    let labels: Vec<u32> = (0..B * T).map(|i| if i % 4 == 0 { IGNORE } else { (i * 3 + 4) % cfg.vocab }).collect();
    m.set_batch(&src, &tgt, &labels);
    let recording = gpu_core::cost::Recording::live();
    m.zero_grads();
    let loss = m.forward();
    m.backward();
    m.poll_wait();
    let lines = census(recording.take());
    let mut outs = vec![("loss".to_string(), vec![loss])];
    outs.extend(cfg.param_list().into_iter().map(|(name, _)| {
        let g = m.read_grad(&name);
        (name, g)
    }));
    println!("toyseq2seq training step: census {:#018x}", text_digest(&lines));
    assert_device_pinned("toyseq2seq training step", &outs, TRAIN_STEP, REL);
    assert_device_text_pinned("toyseq2seq training step census", &lines, TRAIN_STEP_CENSUS);
}

/// The model builds a `model::ops::Ops` on its `Gpu`, which needs the whole façade set.
#[brain_testutil::test]
fn the_pipeline_list_holds_the_facade_set() {
    model::ops::assert_kernel_list_complete(&toyseq2seq::model::PIPELINES);
}

const TRAIN_STEP: &PerBackend = &[
("cpu", Pins {
    bits: 0x58a48f8dbcdd4539,
    tensors: &[
        ("loss", 3.190356731414795e0, 3.190356731414795e0),
        ("tok.weight", 1.272386061199602e0, 3.970544904888129e-2),
        ("enc_pos.weight", 2.3993699201850125e-3, -1.7977834086195799e-3),
        ("dec_pos.weight", 1.182119015683966e0, 1.0391542688012123e-1),
        ("enc.blocks.0.ln1.weight", 1.3304234403072444e-5, -1.1928373169212136e-6),
        ("enc.blocks.0.ln1.bias", 1.982766741315104e-5, 5.771263886344968e-6),
        ("enc.blocks.0.attn.qkv.weight", 5.907774480015487e-4, 2.3369276984622211e-4),
        ("enc.blocks.0.attn.qkv.bias", 1.735290612234956e-4, -3.491879453015878e-4),
        ("enc.blocks.0.attn.out.weight", 1.8628593768200536e-3, -5.170930554641018e-4),
        ("enc.blocks.0.attn.out.bias", 5.268366227989079e-3, -1.455542995245196e-3),
        ("enc.blocks.0.ln2.weight", 8.088744284634922e-6, -9.469728681210654e-6),
        ("enc.blocks.0.ln2.bias", 1.4489265258798489e-5, 5.883496250191911e-6),
        ("enc.blocks.0.mlp.fc.weight", 5.147731806266557e-4, -4.95047936958315e-4),
        ("enc.blocks.0.mlp.fc.bias", 1.5601083983041823e-4, 1.302604276531838e-5),
        ("enc.blocks.0.mlp.proj.weight", 1.6540463230073647e-3, 9.601182093064153e-4),
        ("enc.blocks.0.mlp.proj.bias", 5.169498441089182e-3, -1.5714287328592036e-3),
        ("enc.blocks.1.ln1.weight", 1.3180291884282583e-5, 8.397679252425405e-6),
        ("enc.blocks.1.ln1.bias", 2.5748844209008548e-5, -1.1576696010706655e-5),
        ("enc.blocks.1.attn.qkv.weight", 7.348994435256878e-4, 1.075418145778162e-3),
        ("enc.blocks.1.attn.qkv.bias", 2.304009875843011e-4, -4.055339051323159e-5),
        ("enc.blocks.1.attn.out.weight", 1.790781334819638e-3, -9.992506131055734e-4),
        ("enc.blocks.1.attn.out.bias", 4.880097204902031e-3, -1.0035540399258025e-3),
        ("enc.blocks.1.ln2.weight", 9.84416170412152e-6, 8.133259242981694e-6),
        ("enc.blocks.1.ln2.bias", 1.8738295912897253e-5, -1.9440537059267626e-5),
        ("enc.blocks.1.mlp.fc.weight", 4.5690661052364816e-4, -3.125749572561176e-4),
        ("enc.blocks.1.mlp.fc.bias", 1.4285294793068494e-4, 2.557416775061938e-4),
        ("enc.blocks.1.mlp.proj.weight", 1.3249672293005584e-3, 6.054449767667336e-4),
        ("enc.blocks.1.mlp.proj.bias", 4.756021387997224e-3, -5.54308237042278e-4),
        ("dec.blocks.0.ln1.weight", 2.604484899328846e-3, -3.3132803764601704e-4),
        ("dec.blocks.0.ln1.bias", 3.042620429031929e-3, 3.8022148328309413e-3),
        ("dec.blocks.0.attn.qkv.weight", 1.5756531834935197e-1, -2.2308229173231098e-1),
        ("dec.blocks.0.attn.qkv.bias", 2.7539017072188254e-2, -2.89477342375124e-2),
        ("dec.blocks.0.attn.out.weight", 3.9955646817279894e-1, -1.0944396365084685e-1),
        ("dec.blocks.0.attn.out.bias", 8.573822659874386e-1, 2.4087601341307163e-1),
        ("dec.blocks.0.ln2.weight", 2.6749049816427797e-8, -2.8673892094044362e-8),
        ("dec.blocks.0.ln2.bias", 1.6053186264166995e-8, 2.6542716830002533e-8),
        ("dec.blocks.0.cross.q.weight", 1.5480704114388816e-6, 4.6291313549051694e-7),
        ("dec.blocks.0.cross.q.bias", 1.338347787795495e-7, -9.377210524741386e-8),
        ("dec.blocks.0.cross.kv.weight", 3.278101511037645e-3, -1.3648738531523152e-3),
        ("dec.blocks.0.cross.kv.bias", 3.687461845409145e-2, -4.930849420014738e-2),
        ("dec.blocks.0.cross.out.weight", 8.108963270123311e-3, 1.6102996556128346e-2),
        ("dec.blocks.0.cross.out.bias", 8.573823187504203e-1, 2.4087506532669067e-1),
        ("dec.blocks.0.ln3.weight", 3.868269922907928e-3, -1.318378377618501e-3),
        ("dec.blocks.0.ln3.bias", 2.240191744876339e-3, -8.733740905881859e-4),
        ("dec.blocks.0.mlp.fc.weight", 2.0016618965867677e-1, 4.111924463541072e-2),
        ("dec.blocks.0.mlp.fc.bias", 2.0671270882263896e-2, -5.800502527563367e-2),
        ("dec.blocks.0.mlp.proj.weight", 5.501821742706847e-1, 1.87933024521044e-1),
        ("dec.blocks.0.mlp.proj.bias", 8.600094665780246e-1, 2.8220711648464203e-1),
        ("dec.blocks.1.ln1.weight", 2.4767563186595125e-3, -3.960513640777208e-3),
        ("dec.blocks.1.ln1.bias", 4.702017629356133e-3, -7.538450765423477e-3),
        ("dec.blocks.1.attn.qkv.weight", 1.429039550521442e-1, -1.5343926624871074e-1),
        ("dec.blocks.1.attn.qkv.bias", 3.265062731925005e-2, -3.579146027192337e-2),
        ("dec.blocks.1.attn.out.weight", 3.8730970620579486e-1, 1.0669871400750708e-1),
        ("dec.blocks.1.attn.out.bias", 8.694966204907891e-1, 5.180089361965656e-1),
        ("dec.blocks.1.ln2.weight", 2.159841428742947e-8, -3.864053285673741e-8),
        ("dec.blocks.1.ln2.bias", 1.9980395658337718e-8, 4.5314819258068795e-9),
        ("dec.blocks.1.cross.q.weight", 1.160187565139009e-6, -8.178344307330221e-8),
        ("dec.blocks.1.cross.q.bias", 1.6430938610377743e-7, -5.403949243643069e-8),
        ("dec.blocks.1.cross.kv.weight", 2.9541482442542017e-3, -4.698661089338987e-3),
        ("dec.blocks.1.cross.kv.bias", 2.7090642189341572e-2, -1.0336070858940616e-3),
        ("dec.blocks.1.cross.out.weight", 8.280740132539927e-3, -7.407617330954963e-3),
        ("dec.blocks.1.cross.out.bias", 8.694966162713189e-1, 5.18008928745985e-1),
        ("dec.blocks.1.ln3.weight", 4.1045748211002145e-3, -2.882094275264535e-3),
        ("dec.blocks.1.ln3.bias", 3.160349914035128e-3, -2.7126206186949275e-3),
        ("dec.blocks.1.mlp.fc.weight", 1.9167191580695989e-1, 9.251949586541741e-2),
        ("dec.blocks.1.mlp.fc.bias", 2.2764204485026963e-2, -1.6419729217886925e-2),
        ("dec.blocks.1.mlp.proj.weight", 5.568000471801846e-1, -2.727927986525174e-1),
        ("dec.blocks.1.mlp.proj.bias", 8.720702178832433e-1, 5.890202671289444e-1),
        ("ln.weight", 3.346873903044253e-2, -1.4968811301514506e-3),
        ("ln.bias", 2.6454870773637694e-2, 1.90879141446203e-2),
        ("lm_head.weight", 1.8281537951690576e0, -1.5723445995827205e0),
    ],
}),
("software", Pins {
    bits: 0x52cd100ab78454d5,
    tensors: &[
        ("loss", 3.190356731414795e0, 3.190356731414795e0),
        ("tok.weight", 1.2723859589824935e0, 3.970526004937369e-2),
        ("enc_pos.weight", 2.399370445705286e-3, -1.7977847910515266e-3),
        ("dec_pos.weight", 1.1821188777051266e0, 1.0391547251492739e-1),
        ("enc.blocks.0.ln1.weight", 1.3304236496671234e-5, -1.1928391430160445e-6),
        ("enc.blocks.0.ln1.bias", 1.9827671751185657e-5, 5.771266117449159e-6),
        ("enc.blocks.0.attn.qkv.weight", 5.907775204213282e-4, 2.3369289458294307e-4),
        ("enc.blocks.0.attn.qkv.bias", 1.735290783529552e-4, -3.4918782705462004e-4),
        ("enc.blocks.0.attn.out.weight", 1.8628596930411398e-3, -5.170938865717289e-4),
        ("enc.blocks.0.attn.out.bias", 5.268367135898321e-3, -1.4555458474205807e-3),
        ("enc.blocks.0.ln2.weight", 8.08874647949262e-6, -9.469730436251211e-6),
        ("enc.blocks.0.ln2.bias", 1.4489266275325389e-5, 5.8834854144151905e-6),
        ("enc.blocks.0.mlp.fc.weight", 5.14773292132498e-4, -4.950482467407369e-4),
        ("enc.blocks.0.mlp.fc.bias", 1.5601087245538888e-4, 1.3026138901750528e-5),
        ("enc.blocks.0.mlp.proj.weight", 1.6540466391563135e-3, 9.601183937490987e-4),
        ("enc.blocks.0.mlp.proj.bias", 5.1694993306130605e-3, -1.571430704643717e-3),
        ("enc.blocks.1.ln1.weight", 1.3180293609715165e-5, 8.397682371708015e-6),
        ("enc.blocks.1.ln1.bias", 2.5748848445535747e-5, -1.157668083351382e-5),
        ("enc.blocks.1.attn.qkv.weight", 7.348995855870525e-4, 1.0754181237720983e-3),
        ("enc.blocks.1.attn.qkv.bias", 2.3040105226883903e-4, -4.055348243192647e-5),
        ("enc.blocks.1.attn.out.weight", 1.7907816759181296e-3, -9.992518242398774e-4),
        ("enc.blocks.1.attn.out.bias", 4.88009809190894e-3, -1.0035575542133301e-3),
        ("enc.blocks.1.ln2.weight", 9.844164464736644e-6, 8.133260045894986e-6),
        ("enc.blocks.1.ln2.bias", 1.8738298106010718e-5, -1.9440547958993193e-5),
        ("enc.blocks.1.mlp.fc.weight", 4.569067107165412e-4, -3.125750667223315e-4),
        ("enc.blocks.1.mlp.fc.bias", 1.4285298306868782e-4, 2.557416819399805e-4),
        ("enc.blocks.1.mlp.proj.weight", 1.3249674364727276e-3, 6.054462841511565e-4),
        ("enc.blocks.1.mlp.proj.bias", 4.756022172339058e-3, -5.543110783037264e-4),
        ("dec.blocks.0.ln1.weight", 2.604485553605011e-3, -3.3132815588032827e-4),
        ("dec.blocks.0.ln1.bias", 3.042620590229548e-3, 3.8022151275072247e-3),
        ("dec.blocks.0.attn.qkv.weight", 1.5756532202186752e-1, -2.2308223928439475e-1),
        ("dec.blocks.0.attn.qkv.bias", 2.753901803108321e-2, -2.8947699041595e-2),
        ("dec.blocks.0.attn.out.weight", 3.995564791060943e-1, -1.0944403865141794e-1),
        ("dec.blocks.0.attn.out.bias", 8.57382303268193e-1, 2.4087639339268208e-1),
        ("dec.blocks.0.ln2.weight", 2.6749045880792658e-8, -2.8673897978226393e-8),
        ("dec.blocks.0.ln2.bias", 1.6053190973684823e-8, 2.6542725350964247e-8),
        ("dec.blocks.0.cross.q.weight", 1.5480702814826916e-6, 4.629134667533119e-7),
        ("dec.blocks.0.cross.q.bias", 1.3383481066538113e-7, -9.37722603455704e-8),
        ("dec.blocks.0.cross.kv.weight", 3.2781012706565283e-3, -1.3648732404274444e-3),
        ("dec.blocks.0.cross.kv.bias", 3.687461675261851e-2, -4.93084440818059e-2),
        ("dec.blocks.0.cross.out.weight", 8.108963107908401e-3, 1.6102991715115422e-2),
        ("dec.blocks.0.cross.out.bias", 8.573823457255266e-1, 2.4087538197636604e-1),
        ("dec.blocks.0.ln3.weight", 3.8682688366037123e-3, -1.3183772225602297e-3),
        ("dec.blocks.0.ln3.bias", 2.2401918480188443e-3, -8.7337291915901e-4),
        ("dec.blocks.0.mlp.fc.weight", 2.001661683936554e-1, 4.111913518499932e-2),
        ("dec.blocks.0.mlp.fc.bias", 2.0671271152312813e-2, -5.800502638157923e-2),
        ("dec.blocks.0.mlp.proj.weight", 5.501821073147551e-1, 1.8793291835027048e-1),
        ("dec.blocks.0.mlp.proj.bias", 8.600094955686642e-1, 2.822075365111232e-1),
        ("dec.blocks.1.ln1.weight", 2.4767564380042263e-3, -3.9605115744052455e-3),
        ("dec.blocks.1.ln1.bias", 4.702017800116494e-3, -7.538452820881503e-3),
        ("dec.blocks.1.attn.qkv.weight", 1.4290395318458843e-1, -1.5343935948305898e-1),
        ("dec.blocks.1.attn.qkv.bias", 3.265062638327293e-2, -3.579146959198454e-2),
        ("dec.blocks.1.attn.out.weight", 3.873097106292066e-1, 1.0669889832934132e-1),
        ("dec.blocks.1.attn.out.bias", 8.694966664723671e-1, 5.180093422532082e-1),
        ("dec.blocks.1.ln2.weight", 2.159841859954516e-8, -3.864054551327989e-8),
        ("dec.blocks.1.ln2.bias", 1.9980395850508338e-8, 4.531483646652568e-9),
        ("dec.blocks.1.cross.q.weight", 1.1601875489696764e-6, -8.178291782678926e-8),
        ("dec.blocks.1.cross.q.bias", 1.6430937595513807e-7, -5.40395062031962e-8),
        ("dec.blocks.1.cross.kv.weight", 2.954148199441959e-3, -4.698658637675587e-3),
        ("dec.blocks.1.cross.kv.bias", 2.7090645624271527e-2, -1.0335934053387064e-3),
        ("dec.blocks.1.cross.out.weight", 8.280740196340853e-3, -7.407618102831748e-3),
        ("dec.blocks.1.cross.out.bias", 8.69496631994448e-1, 5.180092789232731e-1),
        ("dec.blocks.1.ln3.weight", 4.104574318537508e-3, -2.88209474820178e-3),
        ("dec.blocks.1.ln3.bias", 3.160350303409458e-3, -2.7126211643917486e-3),
        ("dec.blocks.1.mlp.fc.weight", 1.9167188843410274e-1, 9.251953201237484e-2),
        ("dec.blocks.1.mlp.fc.bias", 2.276420596569407e-2, -1.641972380457446e-2),
        ("dec.blocks.1.mlp.proj.weight", 5.567999362781516e-1, -2.7279297081622644e-1),
        ("dec.blocks.1.mlp.proj.bias", 8.720702705625145e-1, 5.890206573531032e-1),
        ("ln.weight", 3.346873449382691e-2, -1.496880198828876e-3),
        ("ln.bias", 2.6454871813742713e-2, 1.908791356254369e-2),
        ("lm_head.weight", 1.828153639737134e0, -1.5723446162301116e0),
    ],
}),
];
const TRAIN_STEP_CENSUS: &PerBackend<u64> = &[("cpu", 0x0a43e93ca1e813d0), ("software", 0x4c3990c37f24388a)];
