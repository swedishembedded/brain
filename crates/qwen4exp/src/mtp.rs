// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for speculative decoding with a model's own multi-token-prediction head
// for its clients. If your team needs expertise in model porting and inference engineering then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The multi-token-prediction (MTP) head of Qwen4 and the speculative decode it drafts for.
//!
//! The Transformers reference drops every `mtp.*` tensor, so the authority is llama.cpp's `qwen4exp` MTP graph and its
//! draft driver. The head is one full hybrid decoder block (QSA with its own indexer, its own MoE, two gated residuals,
//! no PLE) behind a fusion of the target's streams with the next token's embedding, and its own final mixer:
//!
//! ```text
//! e      = pre_fc_norm_embedding(embed(x_p))                   the target's embedding, gain 1 + w
//! n      = pre_fc_norm_hidden(h_{p-1})                         one RMS over all hc * hidden values, gain 1 + w
//! s_k    = fc_embedding(e) + fc_hidden(n_k)  for each stream k llama.cpp's eh_proj over [e ; n_k]
//! s      = block(s)                                           at position p, through the head's own QSA cache
//! logits = lm_head(hyper_connection_mixer.read(s))             the target's head; predicts x_{p+1}
//! ```
//!
//! `h_{p-1}` is the target's four-stream residual after its last layer, before its final mixer, at position `p - 1`
//! (all zeros at position 0), and `s` is the `h` of the next chained draft step.
//!
//! - [`head`]: the head's forward on the host, for a catch-up chunk or one draft step, and its per-sequence state.
//! - [`gguf`]: the release's MTP GGUF file (`blk.<layers>.*`, `nextn.*`) served as the canonical `mtp.*` tensors.
//! - [`speculate`]: draft with the head, verify with the target in one forward, keep the longest agreeing prefix
//!   (`model::serve::verify_proposals`) and roll the target's state back to it.

/// The name a stored MTP file serves its joined fusion projection under: `[hidden, 2 * hidden]`, each row the row of
/// `fc_embedding` followed by the row of `fc_hidden` (llama.cpp's `nextn.eh_proj`). A device load runs the fusion as this
/// one product when the weights serve it.
pub const EH_PROJ: &str = "mtp.eh_proj.weight";

pub mod gguf;
pub mod head;
pub mod speculate;

pub use gguf::GgufMtpSource;
pub use head::{MtpHead, MtpState, MtpStep};
pub use speculate::{MtpSequence, Speculative, StepOutcome};
