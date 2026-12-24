// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training services that share accelerators with
// the models being served, giving cards to a job and taking them back, for its
// clients. If your team needs expertise in scheduling fine-tuning beside
// production inference, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The training workload as a residency citizen.
//!
//! A fine-tune is not a model: it holds a card while it runs and nothing
//! after, and what it needs is known from its request before it starts. So
//! [`TrainResident`] registers as a [transient](residency::ResidentModel::transient)
//! model whose [`estimate`](residency::ResidentModel::estimate) is the run's
//! footprint ([`brain::ChatFineTune::footprint`]) and whose
//! [`check_job`](residency::ResidentModel::check_job) refuses at the door
//! what could never run, before any card is claimed. Placing it is then the
//! manager's ordinary work, and it is the policy this crate's docs state:
//!
//! * the job takes the device with the most free room that holds it; where
//!   none does, it evicts the least valuable **idle** serving instances on
//!   the best candidate card, whole replicas at a time, and rebuilds none of
//!   them itself (a replica is rebuilt by the next request for it, on a card
//!   with room);
//! * an instance a lane is running a job on is never evicted, so while
//!   serving is busy on every card that could hold the run it waits, and
//!   past the surface's admission deadline it is refused (HTTP 429, a D-Bus
//!   `error` frame) instead of queueing without bound or taking the memory
//!   serving is using - the caller retries;
//! * one run holds one device at a time (on the device's workload lane), and a
//!   run needing more than the largest card holds is refused at the door; a
//!   streamed run lends its device to serving between steps
//!   ([`capability::lease`]), so the policy it publishes is served on the same
//!   device while it waits for the records drawn from it;
//! * a `train` or `full_train` run asking for `cards` N > 1 holds N cards at once, each
//!   charged one rank's footprint, sharded as the run is ([`residency::ResidentModel::cards`]): the
//!   cards with room, else ones that evicting idle residents frees, all of
//!   them or none; a request for more cards than the server has is refused at
//!   the door;
//! * when the run ends, its instance is dropped and its reservation
//!   returned at once ([`residency::ResidentModel::transient`]).

use std::path::PathBuf;
use std::sync::Arc;

use capability::{ActionResult, Invocation, Manifest, Progress};
use residency::{Device, Instance, InstanceKey, MemCost, ResidentModel};

use crate::consolidate::{self, FullRequest, MergeRequest};
use crate::create;
use crate::pretrain;
use crate::dryrun;
use crate::speech;
use crate::surgery;
use crate::timeline;
use crate::job::{self, FootprintCache, JobEnv};
use crate::quota::{self, FreeSpace, Quotas};
use crate::request::{self, Request};
use crate::store::{ArtifactStore, StoreError};

/// Everything the operator decides about the training service.
#[derive(Clone, Debug)]
pub struct TrainConfig {
    /// The model store the bases are resolved in.
    pub models_dir: Option<PathBuf>,
    /// The artifact store datasets are fetched from and adapters are published to.
    pub store: Option<ArtifactStore>,
    /// Where each job keeps its private files.
    pub work_root: PathBuf,
    /// The memory in bytes of the largest card a run may be placed on; `None` on a host with no accelerator.
    pub largest_card_bytes: Option<u64>,
    /// How many runs may be in flight at once: one per device that can hold one.
    pub devices: usize,
    /// The storage limits a job and the artifact store are held to.
    pub quotas: Quotas,
    /// How the free disk space is read for the admission floor.
    pub free_space: Arc<dyn FreeSpace>,
    /// What lets this server take part in jobs spread over several servers.
    pub job_access: Option<crate::job::JobAccess>,
    /// The serving adapter bank a streaming job publishes to, filled once the served bases exist.
    pub bank: crate::bank::BankSlot,
    /// Where a job hands a checkpoint it installed, filled once the server's executor exists.
    pub installed: crate::served::InstalledServing,
}

/// One action's run, given the progress sink it reports to.
type Work<'a> = dyn FnMut(&mut dyn FnMut(Progress)) -> ActionResult + 'a;

/// The training workload. See the module doc.
pub struct TrainResident {
    env: JobEnv,
    devices: usize,
    footprints: FootprintCache,
    free_space: Arc<dyn FreeSpace>,
}

/// The key config prefixes: the bytes of a run that holds a card, and of one that works in host memory.
const CARD_PREFIX: &str = "train:";
const HOST_PREFIX: &str = "host:";

impl TrainResident {
    pub fn new(config: TrainConfig) -> TrainResident {
        TrainResident { env: JobEnv { store: config.store, models_dir: config.models_dir, work_root: config.work_root, quotas: config.quotas, job_access: config.job_access, largest_card_bytes: config.largest_card_bytes, bank: config.bank, installed: config.installed }, devices: config.devices.max(1), footprints: FootprintCache::default(), free_space: config.free_space }
    }

    /// Everything about `inv` that can be known without a device: the request, the base, the artifact store it
    /// needs, and what it will reserve.
    fn admit(&self, action: &str, inv: &Invocation) -> Result<Reservation, String> {
        match action {
            request::ACTION => self.admit_train(inv),
            consolidate::FULL_ACTION => self.admit_full(inv),
            consolidate::MERGE_ACTION => self.admit_merge(inv),
            create::ACTION => self.admit_init(inv),
            pretrain::ACTION => self.admit_pretrain(inv),
            crate::utility::ACTION => self.admit_utility(inv),
            crate::score_text::ACTION => self.admit_score_text(inv),
            crate::probe::ACTION => self.admit_probe(inv),
            crate::tokenize::ACTION => {
                let request = crate::tokenize::Request::from_invocation(inv)?;
                self.resumable(crate::tokenize::ACTION, request.params.resume_key.as_deref())?;
                if self.env.store.is_none() {
                    return Err(format!("{}: this server has no artifact store (--artifact-store) to publish the corpus to", crate::tokenize::ACTION));
                }
                self.check_digests(&request.digests())?;
                job::resolve_base(self.env.models_dir.as_deref(), &request.params.base)?;
                Ok(Reservation::Host(crate::tokenize::HOST_BYTES))
            }
            dryrun::ACTION => self.admit_check(inv),
            timeline::ACTION => self.admit_timeline(inv),
            // A draw holds its subjects in memory twice (the records and their text) while it publishes them.
            timeline::SYNTHESIZE => Ok(Reservation::Host(1 << 30)),
            timeline::CALIBRATE => {
                let request = timeline::CalibrationRequest::from_invocation(inv)?;
                crate::job::resolve_model(self.env.models_dir.as_deref(), "model", &request.model)?;
                if let crate::request::Source::Digest(digest) = &request.validation {
                    self.check_digests(&[*digest])?;
                }
                Ok(Reservation::Card(timeline::DEVICE_BUDGET, 1))
            }
            crate::export::ACTION => {
                let request = crate::export::Request::from_invocation(inv)?;
                if let crate::export::Checkpoint::Manifest(digest) = &request.checkpoint {
                    self.check_digests(&[*digest])?;
                }
                // Converting streams one tensor at a time through host memory: no card.
                Ok(Reservation::Host(crate::export::host_bytes(&self.env, &request)?))
            }
            crate::install::ACTION => {
                let (digest, _) = crate::install::request(inv)?;
                if self.env.store.is_none() || self.env.models_dir.is_none() {
                    return Err(format!("{}: this server has no artifact store or no model store", crate::install::ACTION));
                }
                self.check_digests(&[digest])?;
                Ok(Reservation::Host(1 << 20))
            }
            crate::vision::RECOGNIZER | crate::vision::DETECTOR => self.admit_vision(action, inv),
            crate::vision::EVAL => self.admit_vision_eval(inv),
            crate::vision::RECOGNIZER_EVAL => {
                let digests = crate::vision::recognizer_eval_digests(inv)?;
                if self.env.store.is_none() {
                    return Err(format!("{}: this server has no artifact store (--artifact-store)", crate::vision::RECOGNIZER_EVAL));
                }
                self.check_digests(&digests)?;
                Ok(Reservation::Card(2 << 30, 1))
            }
            crate::vision_data::MERGE => {
                let digests: Vec<_> = crate::vision_data::merge_sources(inv)?.iter().map(|s| s.digest).collect();
                if self.env.store.is_none() {
                    return Err(format!("{}: this server has no artifact store (--artifact-store)", crate::vision_data::MERGE));
                }
                self.check_digests(&digests)?;
                Ok(Reservation::Host(1 << 30))
            }
            crate::vision_data::SCORE => {
                let digests = crate::vision_data::score_digests(inv)?;
                if self.env.store.is_none() {
                    return Err(format!("{}: this server has no artifact store (--artifact-store)", crate::vision_data::SCORE));
                }
                self.check_digests(&digests)?;
                Ok(Reservation::Host(256 << 20))
            }
            crate::vision_data::PACK => {
                let digest = crate::vision_data::pack_digest(inv)?;
                if self.env.store.is_none() {
                    return Err(format!("{}: this server has no artifact store (--artifact-store)", crate::vision_data::PACK));
                }
                self.check_digests(&[digest])?;
                Ok(Reservation::Host(1 << 30))
            }
            crate::vision_edit::ACTION => {
                let digests = crate::vision_edit::digests(inv)?;
                if self.env.store.is_none() {
                    return Err(format!("{}: this server has no artifact store (--artifact-store)", crate::vision_edit::ACTION));
                }
                self.check_digests(&digests)?;
                Ok(Reservation::Card(2 << 30, 1))
            }
            speech::ACTION => self.admit_speech(inv),
            surgery::ACTION => self.admit_surgery(inv),
            crate::edit::ACTION => self.admit_edit(inv),
            crate::serve_adapter::ACTION => self.admit_serve(inv),
            crate::serve_adapter::WITHDRAW_ACTION => Ok(Reservation::Host(0)),
            other => Err(format!("{} has no action '{other}'", request::MODEL)),
        }
    }

    fn admit_train(&self, inv: &Invocation) -> Result<Reservation, String> {
        let request = Request::from_invocation(inv)?;
        request.spread.admit(request::ACTION, self.devices, self.env.job_access.as_ref())?;
        let weights = request.stream.as_ref().is_some_and(|s| matches!(s.publish, crate::stream::Publish::Weights(_)));
        if self.env.store.is_none() {
            if !request.digests().is_empty() {
                return Err("train: this server has no artifact store (--artifact-store), so a dataset cannot be named by digest".to_string());
            }
            if !request.params.return_adapter && !weights {
                return Err("train: this server has no artifact store (--artifact-store), so the adapter can only be returned: set return_adapter".to_string());
            }
            if request.params.keep_evaluations {
                return Err("train: keep_evaluations publishes to the artifact store, and this server has none (--artifact-store)".to_string());
            }
        }
        self.check_digests(&request.digests())?;
        if let Some(stream) = &request.stream {
            crate::stream::admit(&self.env, stream, inv)?;
        }
        let base_dir = job::resolve_base(self.env.models_dir.as_deref(), &request.params.base)?;
        if let Some(teacher) = &request.params.distill_teacher {
            job::resolve_model(self.env.models_dir.as_deref(), "distill_teacher", teacher)?;
        }
        let footprint = match weights {
            true => job::full_footprint(&request, &base_dir)?,
            false => self.footprints.of(&base_dir, &request, self.env.largest_card_bytes)?,
        };
        self.fits_a_card("train", footprint.device_bytes, &format!("{}: {}; rows of up to {} tokens", footprint.reason, footprint.breakdown, request.params.max_block), "lower max_block or hold the base narrower")?;
        // A check trains nothing: it reads the base's tokenizer and template and each dataset, host work that takes no card.
        if request.params.validate_only {
            return Ok(Reservation::Host((256u64 << 20) + self.input_bytes(&request.digests(), inv)));
        }
        Ok(Reservation::Card(footprint.device_bytes, request.spread.cards))
    }

    fn admit_full(&self, inv: &Invocation) -> Result<Reservation, String> {
        let request = FullRequest::from_invocation(inv)?;
        let p = &request.params;
        self.resumable(consolidate::FULL_ACTION, p.resume_key.as_deref())?;
        request.spread.admit(consolidate::FULL_ACTION, self.devices, self.env.job_access.as_ref())?;
        if self.env.store.is_none() && p.install_as.is_none() {
            return Err("full_train: this server has no artifact store (--artifact-store) to publish the checkpoint to: set install_as to keep it in the model store".to_string());
        }
        self.check_digests(&request.data.digests())?;
        let base_dir = job::resolve_base(self.env.models_dir.as_deref(), &p.base)?;
        // Every setting the trainer would refuse is refused here, before the run is queued: the architecture and its
        // options, the precision, the optimiser's plan (knowledge #513), the sharding and whether a rank of it fits a
        // card.
        let (_, plan) = consolidate::full_plan(&self.env, &request, &base_dir)?;
        // A check trains nothing: it reads the base's config, host work that takes no card.
        if p.validate_only {
            return Ok(Reservation::Host(64 << 20));
        }
        // Every claimed card holds one rank, sharded as planned.
        Ok(Reservation::Card(plan.footprint.device_bytes, request.spread.cards))
    }

    fn admit_merge(&self, inv: &Invocation) -> Result<Reservation, String> {
        let request = MergeRequest::from_invocation(inv)?;
        if self.env.store.is_none() && request.params.install_as.is_none() {
            return Err("merge: this server has no artifact store (--artifact-store) to publish the checkpoint to: set install_as to keep it in the model store".to_string());
        }
        if let (None, crate::request::Source::Digest(_)) = (&self.env.store, &request.adapter) {
            return Err("merge: this server has no artifact store (--artifact-store), so an adapter cannot be named by digest".to_string());
        }
        if let crate::request::Source::Digest(digest) = &request.adapter {
            self.check_digests(&[*digest])?;
        }
        let base_dir = job::resolve_base(self.env.models_dir.as_deref(), &request.params.base)?;
        // Folding is host work: the base is read and a merged copy written, so about twice the base's own size in memory.
        Ok(Reservation::Host(2 * job::tree_bytes(&base_dir)))
    }

    fn admit_pretrain(&self, inv: &Invocation) -> Result<Reservation, String> {
        let request = pretrain::Request::from_invocation(inv)?;
        let p = &request.params;
        self.resumable(pretrain::ACTION, p.resume_key.as_deref())?;
        // A run takes control input (`control`); one sent before it starts waits for it.
        if !p.validate_only {
            inv.inbox.will_read();
        }
        if self.env.store.is_none() && p.install_as.is_none() {
            return Err(format!("{}: this server has no artifact store (--artifact-store) to publish the checkpoint to: set install_as to keep it in the model store", pretrain::ACTION));
        }
        if self.env.store.is_none() && !request.digests().is_empty() {
            return Err(format!("{}: this server has no artifact store (--artifact-store), so a corpus cannot be named by digest", pretrain::ACTION));
        }
        self.check_digests(&request.digests())?;
        request.spread.admit(pretrain::ACTION, self.devices, self.env.job_access.as_ref())?;
        let base_dir = job::resolve_base(self.env.models_dir.as_deref(), &p.base)?;
        // Every setting the trainer would refuse is refused here, before the run is queued: the architecture and its
        // precision and stages, the optimiser's plan, the sharding and whether a rank of it fits a card.
        let (_, plan) = pretrain::plan(&self.env, &request, &base_dir)?;
        if p.validate_only {
            return Ok(Reservation::Host(64 << 20));
        }
        Ok(Reservation::Card(plan.footprint.device_bytes, request.spread.cards))
    }

    fn admit_utility(&self, inv: &Invocation) -> Result<Reservation, String> {
        let request = crate::utility::Request::from_invocation(inv)?;
        if self.env.store.is_none() && !request.data.digests().is_empty() {
            return Err(format!("{}: this server has no artifact store (--artifact-store), so a corpus cannot be named by digest", crate::utility::ACTION));
        }
        self.check_digests(&request.data.digests())?;
        let base_dir = job::resolve_base(self.env.models_dir.as_deref(), &request.params.base)?;
        let footprint = crate::utility::footprint(&request, &base_dir)?;
        self.fits_a_card(crate::utility::ACTION, footprint.device_bytes, &format!("{}; rows of up to {} tokens", footprint.reason, request.params.block), "lower block or rows")?;
        Ok(Reservation::Card(footprint.device_bytes, 1))
    }

    fn admit_score_text(&self, inv: &Invocation) -> Result<Reservation, String> {
        let request = crate::score_text::Request::from_invocation(inv)?;
        if self.env.store.is_none() && !request.digests().is_empty() {
            return Err(format!("{}: this server has no artifact store (--artifact-store), so the texts cannot be named by digest", crate::score_text::ACTION));
        }
        self.check_digests(&request.digests())?;
        let base_dir = job::resolve_base(self.env.models_dir.as_deref(), &request.params.base)?;
        // The architecture, its trainer and the window against the model's positions are checked here, before the job
        // is queued; scoring builds the full-parameter build at one batch of windows.
        let footprint = request.scoring(&base_dir)?.footprint().map_err(|e| format!("{}: {e}", crate::score_text::ACTION))?;
        self.fits_a_card(crate::score_text::ACTION, footprint.device_bytes, &footprint.breakdown, "lower rows or block")?;
        Ok(Reservation::Card(footprint.device_bytes, 1))
    }

    fn admit_probe(&self, inv: &Invocation) -> Result<Reservation, String> {
        let request = crate::probe::Request::from_invocation(inv)?;
        if self.env.store.is_none() && !request.digests().is_empty() {
            return Err(format!("{}: this server has no artifact store (--artifact-store), so the texts cannot be named by digest", crate::probe::ACTION));
        }
        self.check_digests(&request.digests())?;
        let base_dir = job::resolve_base(self.env.models_dir.as_deref(), &request.params.base)?;
        let reference_dir = request.params.reference.as_deref().map(|r| job::resolve_base(self.env.models_dir.as_deref(), r)).transpose()?;
        // The architecture, its trainer and the row against the model's positions are checked here, before the job is
        // queued; the pass builds the full-parameter build at one batch of rows (a reference is built after it, the
        // same size).
        let footprint = request.probing(&base_dir, reference_dir.as_deref())?.footprint().map_err(|e| format!("{}: {e}", crate::probe::ACTION))?;
        self.fits_a_card(crate::probe::ACTION, footprint.device_bytes, &footprint.breakdown, "lower rows or block")?;
        Ok(Reservation::Card(footprint.device_bytes, 1))
    }

    fn admit_init(&self, inv: &Invocation) -> Result<Reservation, String> {
        let request = create::Request::from_invocation(inv)?;
        self.resumable(create::ACTION, request.params.resume_key.as_deref())?;
        if self.env.store.is_none() && request.params.install_as.is_none() {
            return Err(format!("{}: this server has no artifact store (--artifact-store) to publish the checkpoint to: set install_as to keep it in the model store", create::ACTION));
        }
        match (&self.env.store, request.vocabulary.source()) {
            (None, crate::request::Source::Digest(_)) => return Err(format!("{}: this server has no artifact store (--artifact-store), so a corpus or tokenizer file cannot be named by digest", create::ACTION)),
            (_, crate::request::Source::Digest(digest)) => self.check_digests(&[*digest])?,
            _ => {}
        }
        // Learning the vocabulary and drawing the weights is host work.
        Ok(Reservation::Host(request.host_bytes()))
    }

    fn admit_timeline(&self, inv: &Invocation) -> Result<Reservation, String> {
        let sources = timeline::Sources::from_invocation(inv)?;
        if self.env.store.is_none() && sources.install_as.is_none() {
            return Err("timeline_train: this server has no artifact store (--artifact-store) to publish the model to: set install_as to keep it in the model store".to_string());
        }
        if self.env.store.is_none() && !sources.digests().is_empty() {
            return Err("timeline_train: this server has no artifact store (--artifact-store), so a dataset cannot be named by digest".to_string());
        }
        self.check_digests(&sources.digests())?;
        if self.env.largest_card_bytes.is_some_and(|card| timeline::DEVICE_BUDGET > card) {
            return Err(format!("timeline_train: a run is budgeted {} bytes of device memory and the largest card has less", timeline::DEVICE_BUDGET));
        }
        Ok(Reservation::Card(timeline::DEVICE_BUDGET, 1))
    }

    fn admit_vision(&self, action: &str, inv: &Invocation) -> Result<Reservation, String> {
        let kind = crate::vision::Kind::of(action).ok_or_else(|| format!("{} has no action '{action}'", request::MODEL))?;
        let sources = crate::vision::Sources::from_invocation(kind, inv)?;
        if self.env.store.is_none() {
            return Err(format!("{action}: this server has no artifact store (--artifact-store): the dataset is named by digest and the checkpoint leaves by digest"));
        }
        self.check_digests(&[sources.dataset])?;
        let budget = crate::vision::device_budget(kind, inv);
        if self.env.largest_card_bytes.is_some_and(|card| budget > card) {
            return Err(format!("{action}: a run of this batch and input is budgeted {budget} bytes of device memory and the largest card has less"));
        }
        Ok(Reservation::Card(budget, 1))
    }

    fn admit_vision_eval(&self, inv: &Invocation) -> Result<Reservation, String> {
        let mut digests = crate::vision::eval_digests(inv)?.to_vec();
        digests.extend(crate::vision::eval_calibration(inv)?);
        digests.extend(crate::vision::eval_recognizers_also(inv)?);
        if self.env.store.is_none() {
            return Err(format!("{}: this server has no artifact store (--artifact-store): every input is named by digest", crate::vision::EVAL));
        }
        self.check_digests(&digests)?;
        Ok(Reservation::Card(2 << 30, 1))
    }

    fn admit_speech(&self, inv: &Invocation) -> Result<Reservation, String> {
        let request = speech::Request::from_invocation(inv)?;
        let p = &request.params;
        self.resumable(speech::ACTION, p.resume_key.as_deref())?;
        request.spread.admit(speech::ACTION, self.devices, self.env.job_access.as_ref())?;
        if self.env.store.is_none() && p.install_as.is_none() && !p.validate_only {
            return Err(format!("{}: this server has no artifact store (--artifact-store) to publish the checkpoint to: set install_as to keep it in the model store", speech::ACTION));
        }
        if self.env.store.is_none() && !request.digests().is_empty() {
            return Err(format!("{}: this server has no artifact store (--artifact-store), so a shard cannot be named by digest", speech::ACTION));
        }
        self.check_digests(&request.digests())?;
        // The base, its languages and voices are checked here, before the run is queued.
        let base_dir = speech::resolve_base(&self.env, &request)?;
        let teacher_dir = speech::resolve_teacher(&self.env, &request)?;
        // The objective's own checks of its configuration, before the run is queued.
        speech::sft_config(&request, &base_dir, teacher_dir.as_deref(), None)?;
        if p.validate_only {
            return Ok(Reservation::Host(64 << 20));
        }
        let bytes = speech::device_bytes(&base_dir, teacher_dir.as_deref(), &request);
        self.fits_a_card(speech::ACTION, bytes, "four copies of the Talker's and the code predictor's f32 weights and a micro-batch's activations", "lower batch_utterances or max_frames")?;
        // Every claimed card holds one rank.
        Ok(Reservation::Card(bytes, request.spread.cards))
    }

    fn admit_surgery(&self, inv: &Invocation) -> Result<Reservation, String> {
        let request = surgery::Request::from_invocation(inv)?;
        let p = &request.params;
        if self.env.store.is_none() && p.install_as.is_none() && !p.profile {
            return Err(format!("{}: this server has no artifact store (--artifact-store) to publish the checkpoint to: set install_as to keep it in the model store", surgery::ACTION));
        }
        if self.env.store.is_none() && !request.digests().is_empty() {
            return Err(format!("{}: this server has no artifact store (--artifact-store), so a shard cannot be named by digest", surgery::ACTION));
        }
        self.check_digests(&request.digests())?;
        let base_dir = surgery::resolve_base(&self.env, &request)?;
        let bytes = surgery::device_bytes(&base_dir);
        self.fits_a_card(surgery::ACTION, bytes, "the calibration build's f32 weights, gradients and moments", "use a card that holds them")?;
        Ok(Reservation::Card(bytes, 1))
    }

    fn admit_edit(&self, inv: &Invocation) -> Result<Reservation, String> {
        let request = crate::edit::Request::from_invocation(inv)?;
        if self.env.store.is_none() && !request.digests().is_empty() {
            return Err(format!("{}: this server has no artifact store (--artifact-store), so an input cannot be named by digest", crate::edit::ACTION));
        }
        self.check_digests(&request.digests())?;
        let base_dir = job::resolve_base(self.env.models_dir.as_deref(), &request.params.base)?;
        let bytes = crate::edit::device_bytes(&base_dir);
        self.fits_a_card(crate::edit::ACTION, bytes, "the edit build's f32 weights", "use a card that holds them")?;
        Ok(Reservation::Card(bytes, 1))
    }

    fn admit_serve(&self, inv: &Invocation) -> Result<Reservation, String> {
        let (_, digest) = crate::serve_adapter::Params::from_invocation(inv)?;
        if self.env.store.is_none() {
            return Err(format!("{}: this server has no artifact store (--artifact-store)", crate::serve_adapter::ACTION));
        }
        self.check_digests(&[digest])?;
        Ok(Reservation::Host(0))
    }

    fn admit_check(&self, inv: &Invocation) -> Result<Reservation, String> {
        let request = dryrun::Request::from_invocation(inv)?;
        match (&self.env.store, &request.dataset) {
            (None, crate::request::Source::Digest(_)) => return Err("check_dataset: this server has no artifact store (--artifact-store), so a dataset cannot be named by digest".to_string()),
            (_, crate::request::Source::Digest(digest)) => self.check_digests(&[*digest])?,
            _ => {}
        }
        // A timeline dataset has no base; any other is read with one, so a missing or unknown base is refused here,
        // before a slot is held.
        if request.params.kind != "timeline" {
            let base = request.params.base.as_deref().ok_or("check_dataset: `base` is needed to read a chat or preference dataset")?;
            job::resolve_base(self.env.models_dir.as_deref(), base)?;
        }
        // The tokenizer and the template are read, and the dataset is held while it is measured: host memory only.
        let digests = match &request.dataset {
            crate::request::Source::Digest(d) => vec![*d],
            crate::request::Source::Blob(_) => Vec::new(),
        };
        Ok(Reservation::Host((256u64 << 20) + self.input_bytes(&digests, inv)))
    }

    /// The bytes of the inputs a host-side check holds while it reads them: the call's blobs and the artifacts `digests`
    /// names.
    fn input_bytes(&self, digests: &[crate::store::Digest], inv: &Invocation) -> u64 {
        let blobs: u64 = inv.blobs.values().map(|b| b.bytes.len() as u64).sum();
        let stored: u64 = match &self.env.store {
            Some(store) => digests.iter().map(|d| std::fs::metadata(store.root().join(d.hex())).map_or(0, |m| m.len())).sum(),
            None => 0,
        };
        blobs + stored
    }

    /// A `resume_key` keeps its run record in the artifact store: refused at the door on a server without one.
    fn resumable(&self, action: &str, key: Option<&str>) -> Result<(), String> {
        if key.is_some() && self.env.store.is_none() {
            return Err(format!("{action}: resume_key keeps the run's record in the artifact store, and this server has none (--artifact-store)"));
        }
        Ok(())
    }

    fn check_digests(&self, digests: &[crate::store::Digest]) -> Result<(), String> {
        if let Some(store) = &self.env.store {
            if let Some(missing) = digests.iter().find(|d| !store.contains(d)) {
                return Err(format!("train: {}", StoreError::Missing(*missing).client_message()));
            }
        }
        Ok(())
    }

    /// Refuses a run that needs more than the largest card holds; `remedy` says what makes it smaller.
    fn fits_a_card(&self, action: &str, bytes: u64, reason: &str, remedy: &str) -> Result<(), String> {
        let Some(card) = self.env.largest_card_bytes else { return Ok(()) };
        if bytes > card {
            let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
            return Err(format!("{action}: this run needs about {:.0} GiB ({reason}) and the largest card has {:.0} GiB; {remedy}", gib(bytes), gib(card)));
        }
        Ok(())
    }
}

/// What a run reserves: bytes on each of a number of cards, or bytes of host memory for work that takes no card.
#[derive(Clone, Copy)]
enum Reservation {
    Card(u64, u32),
    Host(u64),
}

/// The bytes and the card count of a card key: `train:<bytes>` is one card, `train:<bytes>x<cards>` several.
fn card_key(config: &str) -> Option<(u64, usize)> {
    let rest = config.strip_prefix(CARD_PREFIX)?;
    match rest.split_once('x') {
        Some((bytes, cards)) => Some((bytes.parse().ok()?, cards.parse().ok()?)),
        None => Some((rest.parse().ok()?, 1)),
    }
}

impl ResidentModel for TrainResident {
    fn manifest(&self) -> Manifest {
        Manifest::new(request::MODEL, "fine-tune a chat model on the devices serving shares: a LoRA adapter (supervised, policy gradient or preference), every weight (`full_train`), or fold an adapter into its base (`merge`); create a model from nothing (`init_model`), tokenize a corpus under it (`tokenize_corpus`), pretrain it on raw text or a token corpus (`pretrain`), score texts under it (`score_text`) and take a mechanistic probe pass over it (`probe`); write a checkpoint as a quantized GGUF (`export`); datasets and results by blob or artifact digest, scheduled with the serving residents (see the trainjob crate)", vec![request::action_spec(), consolidate::full_spec(), consolidate::merge_spec(), create::spec(), pretrain::spec(), crate::score_text::spec(), crate::probe::spec(), crate::tokenize::spec(), crate::utility::spec(), dryrun::spec(), timeline::spec(), timeline::synthesize_spec(), timeline::calibrate_spec(), crate::vision::spec(crate::vision::Kind::Recognizer), crate::vision::spec(crate::vision::Kind::Detector), crate::vision::eval_spec(), crate::vision::recognizer_eval_spec(), crate::vision_edit::spec(), crate::vision_data::pack_spec(), crate::vision_data::score_spec(), crate::vision_data::merge_spec(), speech::spec(), surgery::spec(), crate::edit::spec(), crate::serve_adapter::spec(), crate::serve_adapter::withdraw_spec(), crate::install::spec(), crate::export::spec()])
    }

    fn instance_key(&self, action: &str, inv: &Invocation) -> InstanceKey {

        // `check_job` has already refused a job this cannot size; a model that vanished since reads as no room needed
        // and the run fails by name when it starts.
        let key = match self.admit(action, inv) {
            Ok(Reservation::Card(bytes, 1)) => format!("{CARD_PREFIX}{bytes}"),
            Ok(Reservation::Card(bytes, cards)) => format!("{CARD_PREFIX}{bytes}x{cards}"),
            Ok(Reservation::Host(bytes)) => format!("{HOST_PREFIX}{bytes}"),
            Err(_) => format!("{CARD_PREFIX}0"),
        };
        InstanceKey::new(request::MODEL, key)
    }

    fn estimate(&self, key: &InstanceKey) -> MemCost {
        let config = &key.base().config;
        let host = config.strip_prefix(HOST_PREFIX).and_then(|b| b.parse().ok());
        match (card_key(config), host) {
            // Host-side work: placed on the host whatever accelerators `--device` names.
            (_, Some(host)) => MemCost::host_work(host),
            // The footprint is one rank's whole run, its activations included: no fallback is charged beside it, and
            // a run on several cards is charged it on each.
            (Some((card, _)), None) => MemCost::new(card, 0).with_activation(0),
            (None, None) => MemCost::new(0, 0),
        }
    }

    fn cards(&self, key: &InstanceKey) -> usize {
        card_key(&key.base().config).map_or(1, |(_, cards)| cards)
    }

    fn replicas(&self) -> usize {
        self.devices
    }

    fn check_job(&self, action: &str, inv: &Invocation) -> Result<(), String> {
        // Work that would write to a disk that is nearly full is refused before it is queued.
        let mut written_to = vec![self.env.work_root.as_path()];
        written_to.extend(self.env.store.as_ref().map(|store| store.root()));
        quota::admit_free_space(self.free_space.as_ref(), &self.env.quotas, &written_to)?;
        self.admit(action, inv).map(drop)
    }

    fn transient(&self) -> bool {
        true
    }

    fn activate(&self, _key: &InstanceKey, device: Device) -> Result<Box<dyn Instance>, String> {
        Ok(Box::new(TrainInstance { env: self.env.clone(), devices: vec![device] }))
    }

    fn activate_cards(&self, _key: &InstanceKey, devices: &[Device]) -> Result<Box<dyn Instance>, String> {
        Ok(Box::new(TrainInstance { env: self.env.clone(), devices: devices.to_vec() }))
    }
}

/// A run's claim on its devices. It holds no memory itself: the trainer builds its model inside [`Instance::run`], on
/// the devices the manager placed it on (one rank per card when there are several), and frees it before the run
/// returns.
struct TrainInstance {
    env: JobEnv,
    devices: Vec<Device>,
}

impl Instance for TrainInstance {
    fn run(&mut self, action: &str, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        let env = &self.env;
        let work: &mut Work<'_> = match action {
            request::ACTION => &mut |progress| job::run(env, inv, &self.devices, progress),
            consolidate::FULL_ACTION => &mut |progress| consolidate::run_full(env, inv, &self.devices, progress),
            consolidate::MERGE_ACTION => &mut |progress| consolidate::run_merge(env, inv, progress),
            create::ACTION => &mut |progress| create::run(env, inv, progress),
            pretrain::ACTION => &mut |progress| pretrain::run(env, inv, &self.devices, progress),
            crate::utility::ACTION => &mut |progress| crate::utility::run(env, inv, progress),
            crate::score_text::ACTION => &mut |progress| crate::score_text::run(env, inv, progress),
            crate::probe::ACTION => &mut |progress| crate::probe::run(env, inv, progress),
            crate::tokenize::ACTION => &mut |progress| crate::tokenize::run(env, inv, progress),
            dryrun::ACTION => &mut |progress| dryrun::run(env, inv, progress),
            timeline::ACTION => &mut |progress| timeline::run(env, inv, progress),
            timeline::SYNTHESIZE => &mut |_| timeline::synthesize(env, inv),
            timeline::CALIBRATE => &mut |progress| timeline::calibrate(env, inv, progress),
            crate::vision::RECOGNIZER => &mut |progress| crate::vision::run(crate::vision::Kind::Recognizer, env, inv, progress),
            crate::vision::DETECTOR => &mut |progress| crate::vision::run(crate::vision::Kind::Detector, env, inv, progress),
            crate::vision::EVAL => &mut |progress| crate::vision::run_eval(env, inv, progress),
            crate::vision::RECOGNIZER_EVAL => &mut |_| crate::vision::run_recognizer_eval(env, inv),
            crate::vision_data::PACK => &mut |_| crate::vision_data::run_pack(env, inv),
            crate::vision_data::SCORE => &mut |_| crate::vision_data::run_score(env, inv),
            crate::vision_data::MERGE => &mut |_| crate::vision_data::run_merge(env, inv),
            crate::vision_edit::ACTION => &mut |progress| crate::vision_edit::run(env, inv, progress),
            speech::ACTION => &mut |progress| speech::run(env, inv, &self.devices, progress),
            surgery::ACTION => &mut |progress| surgery::run(env, inv, progress),
            crate::edit::ACTION => &mut |progress| crate::edit::run(env, inv, progress),
            crate::serve_adapter::ACTION => &mut |progress| crate::serve_adapter::run(env, inv, progress),
            crate::serve_adapter::WITHDRAW_ACTION => &mut |_| crate::serve_adapter::withdraw(env, inv),
            crate::install::ACTION => &mut |_| crate::install::run(env, inv),
            crate::export::ACTION => &mut |progress| crate::export::run(env, inv, progress),
            other => return Err(format!("{} has no action '{other}'", request::MODEL)),
        };
        // A request that only checks its settings (`validate_only`) trains nothing: host work, never refused for a CPU
        // placement.
        let checks_only = inv.params.get("validate_only").and_then(serde_json::Value::as_bool).unwrap_or(false);
        let trains = matches!(action, request::ACTION | consolidate::FULL_ACTION | pretrain::ACTION | crate::score_text::ACTION | crate::probe::ACTION | crate::utility::ACTION | speech::ACTION | surgery::ACTION | crate::edit::ACTION | crate::vision::RECOGNIZER | crate::vision::DETECTOR) && !checks_only;
        let allow_cpu = inv.params.get("allow_cpu").and_then(serde_json::Value::as_bool).unwrap_or(false);
        // The trainer reports a device failure (an allocation the card cannot hold) as a panic. One run's failure is
        // that run's error, not the server's.
        let devices = self.devices.iter().map(|&d| residency::observe::device_name(d)).collect();
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // A run on several cards scopes each rank to its own card; the first card is where it is checked.
            residency::on_device(self.devices[0], || {
                if trains {
                    cpu_admission(action, allow_cpu, residency::build_target())?;
                }
                // The run's account of its wall time goes to the server's metrics as it goes (`crate::observe`).
                crate::observe::observed(&inv.report, action, devices, progress, |progress| work(progress))
            })
        }));
        match run {
            Ok(placed) => placed?,
            Err(panic) => {
                let why = panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_string())).unwrap_or_default();
                eprintln!("brain train: the run panicked: {why}");
                Err("train: the device failed during the run (see the server log)".to_string())
            }
        }
    }
}

/// Whether a training run may build where `target` says it would: a device always; the CPU backend when the server
/// was started on it (said aloud, since the run is slow) or, as a fallback (no card, none with room), only when the
/// request allows it. A training run never lands on the CPU silently.
fn cpu_admission(action: &str, allow_cpu: bool, target: residency::BuildTarget) -> Result<(), String> {
    match target {
        residency::BuildTarget::Device(_) => Ok(()),
        residency::BuildTarget::CpuAsked => {
            eprintln!("brain train: {action} runs on the CPU backend, as the server was started (a card trains orders of magnitude faster)");
            Ok(())
        }
        residency::BuildTarget::CpuFallback(why) if allow_cpu => {
            eprintln!("brain train: {action} runs on the CPU backend ({why}), as the request allows (allow_cpu)");
            Ok(())
        }
        residency::BuildTarget::CpuFallback(why) => Err(format!(
            "{action}: the run would execute on the CPU backend ({why}), orders of magnitude slower than on a card, so it is refused; retry when a card has room, or pass allow_cpu: true to train on the CPU"
        )),
    }
}

/// The service for `config`, as the executor registers it.
pub fn resident(config: TrainConfig) -> Arc<dyn ResidentModel> {
    Arc::new(TrainResident::new(config))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A training run builds on a card, on a CPU the server was started on, or on a fallback CPU only when the
    /// request allows it; the refusal says why and how to opt in.
    #[test]
    fn a_training_run_lands_on_a_fallback_cpu_only_when_the_request_allows_it() {
        use residency::BuildTarget;
        assert!(cpu_admission("pretrain", false, BuildTarget::Device("cuda")).is_ok());
        assert!(cpu_admission("pretrain", false, BuildTarget::CpuAsked).is_ok());
        let e = cpu_admission("pretrain", false, BuildTarget::CpuFallback("no card has room for it right now")).unwrap_err();
        assert!(e.contains("CPU backend") && e.contains("no card has room") && e.contains("allow_cpu"), "{e}");
        assert!(cpu_admission("pretrain", true, BuildTarget::CpuFallback("no card has room for it right now")).is_ok());
    }

    #[derive(Debug)]
    struct Free(u64);
    impl FreeSpace for Free {
        fn available(&self, _: &std::path::Path) -> std::io::Result<u64> {
            Ok(self.0)
        }
    }

    fn service(free: u64) -> TrainResident {
        let quotas = Quotas { min_free_bytes: 1000, ..Quotas::default() };
        TrainResident::new(TrainConfig { models_dir: None, store: None, work_root: PathBuf::from("/nonexistent/work"), largest_card_bytes: None, devices: 1, quotas, free_space: Arc::new(Free(free)), job_access: None, bank: Default::default(), installed: Default::default() })
    }

    #[test]
    fn new_work_is_refused_at_admission_while_the_disk_is_under_the_floor() {
        let refusal = service(999).check_job(request::ACTION, &Invocation::new()).unwrap_err();
        assert!(refusal.contains("low on disk"), "{refusal}");
        // With room, the same call gets as far as validating the request itself.
        let past_the_floor = service(1000).check_job(request::ACTION, &Invocation::new()).unwrap_err();
        assert!(!past_the_floor.contains("low on disk"), "{past_the_floor}");
    }
}
