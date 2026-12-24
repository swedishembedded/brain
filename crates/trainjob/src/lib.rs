// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training services that run fine-tuning inside
// a serving process, scheduled with the models it serves, for its clients. If
// your team needs expertise in moving training off the application's process
// and onto shared accelerators, you can procure our services by sending an
// email to info@swedishembedded.com.

//! Training as a served job.
//!
//! `brain/train` is a model of the serving process whose action `train`
//! fine-tunes a chat model's LoRA adapter: supervised on `generic-messages-v2`
//! records or on raw-text `{"text"}` records (continued pretraining of the adapter), by the clipped policy gradient on rollout records that carry an
//! advantage or a teacher context (self-distillation), or by direct preference
//! optimization on chosen/rejected pairs. `full_train` trains every weight and
//! `merge` folds an adapter into its base; both produce a checkpoint. It is reached like any
//! action: over D-Bus `Subscribe` (progress frames, `Cancel`) and over HTTP
//! `POST /v1/jobs` with `GET /v1/jobs/{id}/events`, behind the surface's key.
//!
//! * [`request`]: the action's contract and the typed, bounded request.
//! * [`store`]: the content-addressed artifact store datasets and adapters
//!   move through, by blake3 digest; a caller never names a path.
//! * [`quota`]: the storage limits (per artifact, whole store, per job, free-disk floor) and the
//!   reservations that hold the service to them.
//! * [`timeline`]: `timeline_train`, a timeline model trained and published as a checkpoint, and `timeline_synthesize`, the
//!   synthetic population with known hazards.
//! * [`install`]: `install_checkpoint`, a checkpoint published by its manifest digest installed as `local/<name>`.
//! * [`served`]: what a job installed, served by the running server at once.
//! * [`speech`]: `speech_sft`, a Qwen3-TTS checkpoint trained on recorded speech and published in its upstream layout.
//! * [`surgery`]: `speech_surgery`, a Qwen3-TTS checkpoint made physically smaller by a calibrated weight-surgery plan.
//! * [`edit`]: `edit`, associations written into a chat model's weights by a constrained solve, no training run.
//! * [`vision`]: `recognizer_train` and `detector_train` (a text recognizer or a detector trained on a vision dataset
//!   shard), `vision_eval` and `recognizer_eval` (a split read end to end, or its text lines alone).
//! * [`vision_data`]: `vision_pack`, a dataset directory (as an archive) checked and packed into the shard the vision
//!   actions read, `vision_merge`, shards merged by split with oversampling, and `vision_score`, a reading pipeline's
//!   predictions scored against a split of one.
//! * [`vision_edit`]: `recognizer_edit`, a text recognizer's classifier edited to read chosen lines as labelled while
//!   its readings of a preserved set stay as they were; the model-independent readout edit of `modelopt`.
//! * [`create`]: `init_model`, a model from nothing: vocabulary, chat template, random initialization.
//! * [`dryrun`]: `check_dataset`, a dataset checked against a base without training.
//! * [`consolidate`]: the jobs that produce a checkpoint, `full_train` and `merge`.
//! * [`pretrain`]: `pretrain`, raw-text training of every weight with held-out evaluation.
//! * [`job`]: one run, from staged inputs to the adapter and its report.
//! * [`observe`]: a run's account of its own wall time, phase by phase, published for the server's metrics.
//! * [`parallel`]: a run spread over the server's cards (`cards`) and over several servers (`job`), as ranks.
//! * [`stream`]: a policy-gradient job fed rollout groups while it runs, publishing each new adapter version to the
//!   serving bank ([`bank`]).
//! * [`runs`]: the `resume_key` contract: durable run records, exact resumption, idempotent completion.
//! * [`resident`]: the run as a workload the residency executor places,
//!   evicting idle serving instances for it and refusing when serving is busy.

pub mod bank;
pub mod consolidate;
pub mod create;
pub mod dryrun;
pub mod edit;
pub mod export;
pub mod job;
pub mod observe;
pub mod parallel;
pub mod pretrain;
pub mod probe;
pub mod quota;
pub mod request;
pub mod resident;
pub mod run_control;
pub mod runs;
pub mod score_text;
pub mod serve_adapter;
pub mod speech;
pub mod surgery;
pub mod store;
pub mod stream;
pub mod timeline;
pub mod utility;
pub mod tokenize;
pub mod install;
pub mod served;
pub mod vision;
pub mod vision_data;
pub mod vision_edit;

pub use quota::{DiskFree, FreeSpace, Quotas};
pub use request::{ACTION, MODEL};
pub use resident::{resident, TrainConfig, TrainResident};
pub use store::{ArtifactStore, Digest, StoreError};
