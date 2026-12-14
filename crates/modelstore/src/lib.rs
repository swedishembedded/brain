// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The on-disk model store.
//!
//! Layout, keyed by `<vendor>/<base-repo>` (quant suffix stripped -- a quant
//! shares its base repo's tokenizer and config, so it lives in the same
//! directory):
//!
//! ```text
//! <models-dir>/Qwen/Qwen3-0.6B/
//!     config.json  tokenizer.json  tokenizer_config.json   # this repo's own tokenizer
//!     model.safetensors                                    # upstream, as downloaded
//!     brain.manifest.json                                   # what to serve: the roles and their files
//!     model.brain.safetensors                               # a brain-format conversion, when one was made
//!     Q8_0.gguf                                             # downloaded OR locally produced
//! ```
//!
//! A base reference resolves to the manifest when there is one, then to
//! `model.brain.safetensors`, then to a checkpoint directory: a pull serves the
//! download as it is, through the manifest it writes.
//!
//! This crate has three responsibilities, each in its own module (and
//! [`adapter_manifest`], the file a release step publishes for a server to
//! follow):
//! [`Store`] (here) finds what already exists on disk; [`hub`] talks to a
//! remote model host; [`plan`] is the pure resolution ladder that decides
//! what to do when nothing is on disk yet. It deliberately depends on nothing
//! above `checkpoint`/`modelref` -- no `capability`, no `residency`, no model
//! crates -- so it can be used by `crates/cli` (today's `model_dir.rs`) and
//! later by a residency-side supplier without either pulling in the other.

pub mod adapter_manifest;
pub mod family_spec;
pub mod fetch;
pub mod hub;
pub mod inventory;
pub mod plan;
pub mod reattribute;
pub mod recipe;
pub mod refurl;
pub mod resolve;
pub mod stage;
#[cfg(test)]
mod test_store;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use checkpoint::st::ModelCard;
use checkpoint::weightio::WeightReader;
use brain_modelref::{AdapterRef, ModelRef, Quant};
use serde::{Deserialize, Serialize};

pub use hub::{publish_hub_endpoint, FakeHub, HfHub, Hub, HubError};
pub use plan::{declared_architecture, execute, family_of_architecture, family_of_config, plan, plan_at, plan_file, remaining_download, Plan, PlanError, Remaining, Step};

/// The on-disk container format backing a [`LocalModel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Safetensors,
    Gguf,
    /// A [`CompoundManifest`]-described model: several distinct-role files
    /// (not shards of one tensor set) rather than a single weights file --
    /// see [`LocalModel::roles`].
    Compound,
}

/// One servable model found on disk: a fully-qualified [`ModelRef`], the file
/// that holds its weights, and whatever [`ModelCard`] could be read from it.
pub struct LocalModel {
    pub reference: ModelRef,
    pub dir: PathBuf,
    /// For [`Format::Compound`], the manifest file itself (there is no single
    /// weights file) -- real consumers of a compound model use [`roles`]
    /// instead. Present regardless of format so every `LocalModel` has SOME
    /// on-disk anchor to point at (logging, discovery).
    ///
    /// [`roles`]: LocalModel::roles
    pub weights: PathBuf,
    pub tokenizer: Option<PathBuf>,
    pub card: Option<ModelCard>,
    pub format: Format,
    /// A named LoRA adapter's own weight file, when `reference.adapter()` is
    /// `Some` -- `weights` above still points at the BASE model (a resident
    /// folds this into those weights at load; see `model::adapter::file::fold_adapter_into`).
    /// Always `None` for a plain base/quant reference.
    pub adapter: Option<PathBuf>,
    /// For [`Format::Compound`] only: role name (`"dit"`, `"vae"`, ...) to its
    /// absolute path (a file or a directory -- whatever the role's loader
    /// accepts) inside [`dir`](LocalModel::dir). `None` for every other format.
    pub roles: Option<BTreeMap<String, PathBuf>>,
}

impl LocalModel {
    /// The same model, its files read from `copy`, a verified copy of its entry directory ([`stage::staged_entry`]):
    /// every path inside [`LocalModel::dir`] is answered inside `copy`, and its reference and card, its identity,
    /// stay those of the store entry.
    pub fn read_from(self, copy: &Path) -> LocalModel {
        let entry = self.dir;
        let moved = |p: PathBuf| p.strip_prefix(&entry).map(|rel| copy.join(rel)).unwrap_or(p);
        LocalModel {
            weights: moved(self.weights),
            tokenizer: self.tokenizer.map(moved),
            adapter: self.adapter.map(moved),
            roles: self.roles.map(|roles| roles.into_iter().map(|(role, p)| (role, moved(p))).collect()),
            dir: copy.to_path_buf(),
            reference: self.reference,
            card: self.card,
            format: self.format,
        }
    }
}

/// The on-disk description of a compound (multi-file) model: several
/// distinct-role files that together make one servable model, rather than
/// shards of a single tensor set. Written by a [`recipe::ArtifactRecipe`]'s
/// finish step (`crates/cli/src/supply.rs::convert`) after the recipe's
/// artifacts have downloaded; read back by [`Store::local`]/[`Store::scan`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompoundManifest {
    /// The fully-qualified id this model registers under (`vendor/repo`).
    pub id: String,
    /// The `resident_for`-style family dispatch key (`"zimage"`, ...).
    pub family: String,
    /// Role name -> path RELATIVE to the repo directory (a file or a
    /// directory, whichever that role's loader accepts).
    pub roles: BTreeMap<String, String>,
}

/// The manifest file name inside a compound model's repo directory.
pub const MANIFEST_FILE: &str = "brain.manifest.json";

/// The file inside a repo directory naming the upstream commit every file of the repo was fetched at
/// ([`plan::execute`] writes it, [`recorded_revision`] reads it). Absent when the commit is unknown.
pub const REVISION_FILE: &str = "brain.revision";

/// The longest revision record read: a commit id is 40 or 64 hex digits; anything longer is not one.
const MAX_REVISION_LEN: usize = 128;

/// The upstream commit the store recorded for the repo holding `path` (a repo directory, or a file inside one), when
/// every file of it was fetched at that commit. `None` when nothing was recorded, or the record is not a plain
/// revision name: the file is in the store, which is shared, so it is read as hostile input.
pub fn recorded_revision(path: &Path) -> Option<String> {
    let dir = if path.is_dir() { path } else { path.parent()? };
    let bytes = std::fs::read(dir.join(REVISION_FILE)).ok()?;
    let text = std::str::from_utf8(&bytes).ok()?.trim_end_matches('\n');
    let plain = !text.is_empty() && text.len() <= MAX_REVISION_LEN && text.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.') && !text.starts_with('.');
    plain.then(|| text.to_string())
}

/// Families with a Hugging Face `config.json` architecture but no reader for
/// its checkpoint directory: `gpt2` is trained from scratch in brain's own
/// layout (an HF GPT-2's Conv1D weights are transposed from it), and
/// `deepseekvl`/`januspro`/`deepseek41` are recognized but not yet served.
pub const NO_CHECKPOINT_DIR_READER: &[&str] = &["gpt2", "deepseekvl", "januspro", "deepseek41"];

/// The role a family's Hugging Face checkpoint directory plays in its
/// manifest: `weights` for every decoder served from one, `dir` where a
/// family composes several checkpoints out of the one directory
/// (`deepseek2ocr`, `decide`).
pub fn checkpoint_dir_role(family: &str) -> &'static str {
    match family {
        "deepseek2ocr" | "deepseekocr2" | "decide" => "dir",
        _ => "weights",
    }
}

/// The manifest describing the Hugging Face checkpoint directory `dir` - its
/// `config.json`'s architecture mapped to a family brain serves from one,
/// the directory itself as that family's role - or `None` for an
/// architecture brain does not know or cannot read. What `brain pull`
/// writes for a transformers repo, and what [`Store::local`] reads off a
/// complete directory that has none.
pub fn checkpoint_dir_manifest(dir: &Path, id: &str) -> Option<CompoundManifest> {
    let config: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).ok()?).ok()?;
    let family = plan::family_of_config(&config)?;
    if NO_CHECKPOINT_DIR_READER.contains(&family) {
        return None;
    }
    Some(CompoundManifest { id: id.to_string(), family: family.to_string(), roles: BTreeMap::from([(checkpoint_dir_role(family).to_string(), ".".to_string())]) })
}

/// Why a PRESENT `brain.manifest.json` failed to resolve into a servable
/// compound model -- distinguished from "no manifest here at all" (which
/// [`Store::local_compound`]-style lookups report separately, not as one of
/// these) so a caller can tell "not installed" apart from "installed but
/// broken", and so a manifest that tries to escape its own repo directory is
/// rejected by name rather than folded into a generic "not found".
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalError {
    /// Nothing servable at `reference`'s repo dir at all -- no manifest, no
    /// weights file, an unparseable/cardless one. The same "not found"
    /// [`Store::local`] has always folded every failure into.
    NotFound,
    /// `role`'s manifest-declared path doesn't exist on disk.
    MissingRole { role: String, path: PathBuf },
    /// `role`'s manifest-declared path (`rel`, relative to the repo dir) is
    /// absolute or contains a `..` component -- accepting it would let a
    /// manifest read/serve a file outside the model's own directory.
    UnsafeRolePath { role: String, rel: String },
}

/// A models directory on disk, laid out `<vendor>/<base-repo>/...`.
pub struct Store {
    root: PathBuf,
}

/// brain's data root, published by the `--brain-data-dir` flag. `None` (the
/// default) means "nothing published", not "no data root" -- the environment
/// ladder in [`default_root`] then answers, exactly as it did before this
/// existed.
///
/// A published override rather than a second resolver function, so
/// [`default_root`] stays the ONE answer to "where do models live" for every
/// caller -- including the ones with no CLI flag in scope
/// (`brain_testutil`'s fixtures, this crate's own internals). A `RwLock`
/// rather than a `OnceLock` because clearing it has to work: it is written
/// once at process start in production, but tests must be able to put it
/// back.
static DATA_ROOT: std::sync::RwLock<Option<PathBuf>> = std::sync::RwLock::new(None);

/// Publish (or, with `None`, clear) brain's data root -- the top of
/// [`default_root`]'s ladder. Called once from the CLI's global flag parse
/// before any subcommand runs; a lock poisoned by a panicking writer is
/// recovered rather than propagated, since losing the override must not turn
/// an unrelated panic into a second one here.
pub fn publish_data_root(root: Option<PathBuf>) {
    let mut slot = DATA_ROOT.write().unwrap_or_else(|e| e.into_inner());
    *slot = root;
}

/// The models directory itself, published by a caller that holds one rather
/// than a data root (an embedding application, a test with a scratch store).
/// The top of [`default_root`]'s ladder; same lifetime rules as [`DATA_ROOT`].
static MODELS_DIR: std::sync::RwLock<Option<PathBuf>> = std::sync::RwLock::new(None);

/// Publish (or, with `None`, clear) the models directory itself, outranking a
/// published data root: an explicit directory beats a derived one.
pub fn publish_models_dir(dir: Option<PathBuf>) {
    let mut slot = MODELS_DIR.write().unwrap_or_else(|e| e.into_inner());
    *slot = dir;
}

fn published_models_dir() -> Option<PathBuf> {
    MODELS_DIR.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// brain's data root: the published one, else `$XDG_DATA_HOME/brain`, else
/// `$HOME/.local/share/brain`. A published models directory names models
/// only, so it does not move the rest of the data root.
pub fn default_data_root() -> Option<PathBuf> {
    if let Some(root) = DATA_ROOT.read().unwrap_or_else(|e| e.into_inner()).as_deref() {
        return Some(root.to_path_buf());
    }
    if let Some(x) = std::env::var_os("XDG_DATA_HOME").filter(|s| !s.is_empty()) {
        return Some(Path::new(&x).join("brain"));
    }
    std::env::var_os("HOME").filter(|s| !s.is_empty()).map(|h| Path::new(&h).join(".local").join("share").join("brain"))
}

/// The models directory inside a data root. brain's data root holds more
/// than models over time, so models live in their own subdirectory; this is
/// the one place that fact is written down.
pub fn models_dir_in(data_root: &Path) -> PathBuf {
    data_root.join("models")
}

/// The `vendor/repo` id a repo directory is filed under: the inverse of
/// [`Store::repo_dir`], read off its last two components. A checkpoint
/// directory outside that layout is `local/<path>`.
pub fn repo_id(dir: &Path) -> String {
    let parts: Vec<String> = dir.components().rev().take(2).map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    match parts.as_slice() {
        [repo, vendor] => format!("{vendor}/{repo}"),
        _ => format!("local/{}", dir.display()),
    }
}

/// Resolve the models directory. Precedence, highest first:
///
/// 1. the directory published with [`publish_models_dir`];
/// 2. the data root published by `--brain-data-dir <root>`, as
///    [`models_dir_in`] of it;
/// 3. `$XDG_DATA_HOME/brain/models`;
/// 4. `$HOME/.local/share/brain/models`.
///
/// `None` only when nothing is published and every platform default is unset
/// (no `$HOME`).
///
/// This is the published-state-only tail of `crates/serving/src/model_dir.rs`'s `resolve`
/// (which layers a `--models-dir` flag override on top) -- shared here so
/// anything that needs "the models dir" without a CLI flag in scope (this
/// crate's own callers, `brain_testutil`'s model-backed test fixtures)
/// doesn't duplicate the precedence.
pub fn default_root() -> Option<PathBuf> {
    if let Some(dir) = published_models_dir() {
        return Some(dir);
    }
    if let Some(root) = DATA_ROOT.read().unwrap_or_else(|e| e.into_inner()).as_deref() {
        return Some(models_dir_in(root));
    }
    if let Some(x) = std::env::var_os("XDG_DATA_HOME").filter(|s| !s.is_empty()) {
        return Some(Path::new(&x).join("brain").join("models"));
    }
    std::env::var_os("HOME")
        .filter(|s| !s.is_empty())
        .map(|h| Path::new(&h).join(".local").join("share").join("brain").join("models"))
}

/// [`default_root`]'s first three tiers only -- never the bare `$HOME`
/// fallback. For a caller that scans (and best-effort cache-writes into) the
/// resolved directory as a SIDE EFFECT of something else entirely, not because
/// anyone asked it to look at the models store: `crates/catalog`'s `imgpipe`
/// stage-registry composition is exactly this shape, reached from plain
/// `cargo test`/library construction with no CLI invocation, no `--models-dir`
/// flag and no opt-in in sight. A `$HOME` a caller merely INHERITS (every
/// process has one) is not the same kind of signal a published data root, an
/// published models directory, or `$XDG_DATA_HOME` is - all three are
/// something a user or the CLI's own flag parsing SET on purpose. Skipping
/// the bare-`$HOME` tier here is what keeps such a caller from silently
/// scanning (and writing a `.brain-inventory.json` cache into) a real
/// developer's actual model store the moment their crate happens to link one
/// that composes an architecture reachable this way.
pub fn explicit_models_root() -> Option<PathBuf> {
    if let Some(dir) = published_models_dir() {
        return Some(dir);
    }
    if let Some(root) = DATA_ROOT.read().unwrap_or_else(|e| e.into_inner()).as_deref() {
        return Some(models_dir_in(root));
    }
    if let Some(x) = std::env::var_os("XDG_DATA_HOME").filter(|s| !s.is_empty()) {
        return Some(Path::new(&x).join("brain").join("models"));
    }
    None
}

/// A brain-format conversion of a base repo's weights, the second place a
/// base reference resolves to: after a [`MANIFEST_FILE`] (which a pull writes
/// so the download serves as it is) and before a checkpoint directory.
const BASE_WEIGHTS_FILE: &str = "model.brain.safetensors";
const TOKENIZER_FILE: &str = "tokenizer.json";
/// Named LoRA adapters live inside their base repo's directory (they share
/// its tokenizer/config, same reasoning as quants) under
/// `adapters/<owner>/<name>/<tag>/`, one adapter-only safetensors file each
/// (`model::adapter::file::save_model_adapter`'s output). Adding this subdirectory is
/// backward compatible with `Store::scan`'s existing base/quant walk, which
/// only ever iterates `is_file()` entries in a repo dir.
const ADAPTERS_DIR: &str = "adapters";
const ADAPTER_WEIGHTS_FILE: &str = "adapter.brain.safetensors";

impl Store {
    pub fn new(root: impl Into<PathBuf>) -> Store {
        Store { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The directory holding everything for `reference`'s base repo
    /// (quant suffix stripped, since a quant shares its base repo's directory).
    pub fn repo_dir(&self, reference: &ModelRef) -> PathBuf {
        self.root.join(reference.vendor()).join(reference.repo())
    }

    /// Where `reference`'s adapter file belongs on disk, whether or not it
    /// exists yet -- for a trainer that is ABOUT TO WRITE one (unlike
    /// [`Store::local`], which requires the file to already be there).
    /// `None` if `reference` names no adapter.
    pub fn adapter_weights_path(&self, reference: &ModelRef) -> Option<PathBuf> {
        let a = reference.adapter()?;
        Some(self.repo_dir(reference).join(ADAPTERS_DIR).join(a.owner()).join(a.name()).join(a.tag()).join(ADAPTER_WEIGHTS_FILE))
    }

    /// Looks up `reference` on disk. `None` if the expected file is absent or
    /// unreadable as a weight file -- callers fall through to [`plan`] either way.
    ///
    /// A thin wrapper over [`local_detailed`](Store::local_detailed) that
    /// discards WHY a lookup failed -- existing callers that only ever
    /// needed "found or not" keep that shape; a caller that needs to tell
    /// "not installed" apart from "installed but missing/unsafe a role"
    /// (e.g. `discover`'s error reporting) uses `local_detailed` instead.
    pub fn local(&self, reference: &ModelRef) -> Option<LocalModel> {
        self.local_detailed(reference).ok()
    }

    /// [`Store::local`], but on failure names WHY: [`LocalError::MissingRole`]
    /// or [`LocalError::UnsafeRolePath`] for a compound manifest that is
    /// present but broken, [`LocalError::NotFound`] for every other "nothing
    /// here" case (no manifest, no weights file, unreadable card, ...) --
    /// [`Store::local`] just folds all three to `None`.
    pub fn local_detailed(&self, reference: &ModelRef) -> Result<LocalModel, LocalError> {
        let dir = self.repo_dir(reference);
        if reference.adapter().is_some() {
            return self.local_adapter(reference, &dir).ok_or(LocalError::NotFound);
        }
        match reference.quant() {
            Some(q) => self.local_quant(reference, &dir, q).ok_or(LocalError::NotFound),
            None => match self.local_compound(reference, &dir) {
                Some(result) => result,
                None => open_local(reference.clone(), dir.clone(), dir.join(BASE_WEIGHTS_FILE), Format::Safetensors)
                    .or_else(|| self.local_checkpoint_dir(reference, &dir))
                    .or_else(|| self.local_only_quant(reference, &dir))
                    .ok_or(LocalError::NotFound),
            },
        }
    }

    fn local_base(&self, reference: &ModelRef, dir: &Path) -> Option<LocalModel> {
        if let Some(result) = self.local_compound(reference, dir) {
            return result.ok();
        }
        let weights = dir.join(BASE_WEIGHTS_FILE);
        open_local(reference.clone(), dir.to_path_buf(), weights, Format::Safetensors).or_else(|| self.local_checkpoint_dir(reference, dir))
    }

    /// A complete Hugging Face checkpoint directory with no manifest - one
    /// downloaded some other way than `brain pull` - read as the manifest
    /// [`checkpoint_dir_manifest`] describes it. Nothing is written.
    fn local_checkpoint_dir(&self, reference: &ModelRef, dir: &Path) -> Option<LocalModel> {
        if !inventory::hf_checkpoint_is_complete(dir) {
            return None;
        }
        let manifest = checkpoint_dir_manifest(dir, &format!("{}/{}", reference.vendor(), reference.repo()))?;
        self.compound_from(reference, dir, &manifest, dir.join("config.json"))?.ok()
    }

    /// A [`CompoundManifest`]-described model: tried before the single-file
    /// case (same class -- no quant, no adapter), since a repo dir carrying
    /// `brain.manifest.json` has no `model.brain.safetensors` to fall back
    /// to.
    ///
    /// `None` when there is no manifest here at all (not compound, or
    /// unparseable -- fall through to the single-file case the same as
    /// before). `Some(Err(_))` when a manifest IS present but doesn't
    /// resolve -- a role's path is missing ([`LocalError::MissingRole`]) or
    /// escapes the repo dir ([`LocalError::UnsafeRolePath`]) -- so a caller
    /// that wants the reason (see `Store::local_detailed`) can have it,
    /// while [`Store::local`]'s plain `Option` still just folds this to
    /// `None` (an incomplete/unsafe compound model is "not found" there,
    /// the same policy [`open_local`] applies to a missing single weights
    /// file).
    fn local_compound(&self, reference: &ModelRef, dir: &Path) -> Option<Result<LocalModel, LocalError>> {
        let manifest_path = dir.join(MANIFEST_FILE);
        if !manifest_path.is_file() {
            return None;
        }
        let bytes = std::fs::read(&manifest_path).ok()?;
        let manifest: CompoundManifest = serde_json::from_slice(&bytes).ok()?;
        self.compound_from(reference, dir, &manifest, manifest_path)
    }

    /// The [`LocalModel`] `manifest` describes for `dir`, anchored at
    /// `anchor` (the manifest file, or what stands in for one).
    fn compound_from(&self, reference: &ModelRef, dir: &Path, manifest: &CompoundManifest, anchor: PathBuf) -> Option<Result<LocalModel, LocalError>> {
        let mut roles = BTreeMap::new();
        for (role, rel) in &manifest.roles {
            let rel_path = Path::new(rel);
            if rel_path.is_absolute() || rel_path.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
                return Some(Err(LocalError::UnsafeRolePath { role: role.clone(), rel: rel.clone() }));
            }
            // Normalized, so a role of "." is the repo directory itself.
            let p: PathBuf = dir.join(rel_path).components().collect();
            if !p.exists() {
                return Some(Err(LocalError::MissingRole { role: role.clone(), path: p }));
            }
            roles.insert(role.clone(), p);
        }
        let card = ModelCard::for_ref(&manifest.id, reference.vendor(), reference.repo(), None, &manifest.family);
        Some(Ok(LocalModel {
            reference: reference.clone(),
            dir: dir.to_path_buf(),
            weights: anchor,
            tokenizer: None,
            card: Some(card),
            format: Format::Compound,
            adapter: None,
            roles: Some(roles),
        }))
    }

    fn local_quant(&self, reference: &ModelRef, dir: &Path, quant: Quant) -> Option<LocalModel> {
        let single = dir.join(format!("{}.gguf", quant.as_str()));
        let weights = if single.is_file() { single } else { Self::split_quant_part1(dir, quant.as_str())? };
        open_local(reference.clone(), dir.to_path_buf(), weights, Format::Gguf)
    }

    /// A repository named without a quant whose directory holds GGUF weights of exactly one quant (a single
    /// `<QUANT>.gguf` or one split set `<QUANT>-NNNNN-of-MMMMM.gguf`, as `brain pull` writes them): that quant, under
    /// the reference as named. Files whose stem names no quant (a release's multi-token-prediction head or vision
    /// projector beside the text model) are not weights of their own. `None` when no quant or several are there: a
    /// choice between quants is the caller's to name.
    fn local_only_quant(&self, reference: &ModelRef, dir: &Path) -> Option<LocalModel> {
        let quants: BTreeSet<Quant> = std::fs::read_dir(dir)
            .ok()?
            .flatten()
            .filter_map(|e| e.file_name().to_str().map(str::to_string))
            .filter_map(|name| {
                let stem = match checkpoint::split::split_name(&name, "gguf") {
                    Some((base, _, _, _)) => base.to_string(),
                    None => name.strip_suffix(".gguf")?.to_string(),
                };
                Quant::parse(&stem)
            })
            .collect();
        let mut only = quants.into_iter();
        let quant = only.next()?;
        if only.next().is_some() {
            return None;
        }
        let local = self.local_quant(reference, dir, quant)?;
        Some(LocalModel { reference: reference.clone(), ..local })
    }

    /// `<QUANT>-00001-of-MMMMM.gguf` in `dir`, if one exists - the path a
    /// locally downloaded SPLIT quant lands at ([`recipe::GgufRecipe::
    /// artifacts`]'s split naming) and the one `MmapGguf::open` needs (it
    /// locates every sibling part from part 1's path). `None` if `dir` holds
    /// no such part, or holds more than one candidate set for the same
    /// quant (a corrupt/hand-edited directory) - deterministic, not a guess.
    fn split_quant_part1(dir: &Path, quant: &str) -> Option<PathBuf> {
        let entries = std::fs::read_dir(dir).ok()?;
        let mut candidates: Vec<String> = entries
            .flatten()
            .filter_map(|e| e.file_name().to_str().map(str::to_string))
            .filter(|name| matches!(checkpoint::split::split_name(name, "gguf"), Some((base, 1, _, _)) if base == quant))
            .collect();
        candidates.sort();
        candidates.into_iter().next().map(|name| dir.join(name))
    }

    /// `reference.adapter()` is `Some`: resolve the BASE weights the normal
    /// way (quant, if any, still respected) and the adapter's own file
    /// alongside it. `None` if either is missing -- a dangling adapter
    /// (base deleted) or a not-yet-trained adapter are both "not found",
    /// not a partial result.
    fn local_adapter(&self, reference: &ModelRef, dir: &Path) -> Option<LocalModel> {
        let base_ref = reference.without_adapter();
        let (base_weights, format) = match base_ref.quant() {
            Some(q) => {
                // A split quant's weights are its first part (`<QUANT>-00001-of-MMMMM.gguf`), as `local_quant` finds them.
                let single = dir.join(format!("{}.gguf", q.as_str()));
                let weights = if single.is_file() { single } else { Self::split_quant_part1(dir, q.as_str()).unwrap_or(single) };
                (weights, Format::Gguf)
            }
            None => (dir.join(BASE_WEIGHTS_FILE), Format::Safetensors),
        };
        let adapter_path = self.adapter_weights_path(reference)?;
        if !adapter_path.is_file() {
            return None;
        }
        let reader = WeightReader::open(adapter_path.to_str()?).ok()?;
        if !base_weights.is_file() {
            // No brain checkpoint beside the adapter: the base may be a
            // downloaded `transformers` directory, which the adapter is
            // served from as the base is.
            let base = base_ref.quant().is_none().then(|| self.local_checkpoint_dir(&base_ref, dir)).flatten()?;
            let mut card = reader.card()?;
            card.family = base.card.as_ref()?.family.clone();
            return Some(LocalModel { reference: reference.clone(), card: Some(card), adapter: Some(adapter_path), ..base });
        }
        let tokenizer = {
            let t = dir.join(TOKENIZER_FILE);
            t.is_file().then_some(t)
        };
        Some(LocalModel {
            reference: reference.clone(),
            dir: dir.to_path_buf(),
            weights: base_weights,
            tokenizer,
            card: reader.card(),
            format,
            adapter: Some(adapter_path),
            roles: None,
        })
    }

    /// Every servable model currently on disk: one entry per base repo with a
    /// `model.brain.safetensors`, plus one entry per `<QUANT>.gguf` file found
    /// in each vendor/repo directory. Unreadable files are skipped, not errors.
    pub fn scan(&self) -> Vec<LocalModel> {
        let mut out = Vec::new();
        let Ok(vendors) = std::fs::read_dir(&self.root) else {
            return out;
        };
        for v in vendors.flatten() {
            if !v.path().is_dir() {
                continue;
            }
            let Some(vendor) = v.file_name().to_str().map(str::to_string) else {
                continue;
            };
            let Ok(repos) = std::fs::read_dir(v.path()) else {
                continue;
            };
            for r in repos.flatten() {
                if !r.path().is_dir() {
                    continue;
                }
                let Some(repo) = r.file_name().to_str().map(str::to_string) else {
                    continue;
                };
                out.extend(self.scan_repo_dir(&vendor, &repo, &r.path()));
            }
        }
        out.sort_by(|a, b| a.reference.cmp(&b.reference));
        out
    }

    fn scan_repo_dir(&self, vendor: &str, repo: &str, dir: &Path) -> Vec<LocalModel> {
        let mut out = Vec::new();
        let base = ModelRef::new(vendor, repo, None);
        if let Some(m) = self.local_base(&base, dir) {
            out.push(m);
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return out;
        };
        // Dedup by quant: a split quant contributes one file PER PART, and
        // every part's name declares the same quant (`quant.as_str()` is
        // both `<QUANT>.gguf`'s stem and a split part's `split_name` base),
        // so without this a 3-part split would register the same
        // `LocalModel` three times.
        let mut seen: BTreeMap<Quant, ()> = BTreeMap::new();
        for e in entries.flatten() {
            let path = e.path();
            if !path.is_file() {
                continue;
            }
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !fname.ends_with(".gguf") {
                continue;
            }
            let quant = match checkpoint::split::split_name(fname, "gguf") {
                Some((base, _part, _count, _width)) => Quant::parse(base),
                None => path.file_stem().and_then(|s| s.to_str()).and_then(Quant::parse),
            };
            let Some(quant) = quant else {
                continue;
            };
            if seen.insert(quant, ()).is_some() {
                continue;
            }
            let r = ModelRef::new(vendor, repo, Some(quant));
            if let Some(m) = self.local_quant(&r, dir, quant) {
                out.push(m);
            }
        }
        // An adapter rides on the base the repo holds. A repo with only one
        // released quant (no brain checkpoint, no `transformers` directory) has
        // exactly one base: that quant, so the adapter is listed against it.
        let sole_quant = match (seen.len(), seen.keys().next()) {
            (1, Some(&q)) if !dir.join(BASE_WEIGHTS_FILE).is_file() && self.local_checkpoint_dir(&base, dir).is_none() => Some(q),
            _ => None,
        };
        out.extend(self.scan_adapters(vendor, repo, dir, sole_quant));
        out
    }

    /// Walk `<repo-dir>/adapters/<owner>/<name>/<tag>/` for every trained
    /// adapter on this base repo. Each level is skipped (not an error) if
    /// unreadable or contains a non-UTF8/non-directory entry -- a scan finds
    /// what's servable, it doesn't validate the whole tree.
    fn scan_adapters(&self, vendor: &str, repo: &str, base_dir: &Path, quant: Option<Quant>) -> Vec<LocalModel> {
        let mut out = Vec::new();
        let Ok(owners) = std::fs::read_dir(base_dir.join(ADAPTERS_DIR)) else {
            return out;
        };
        for o in owners.flatten().filter(|e| e.path().is_dir()) {
            let Some(owner) = o.file_name().to_str().map(str::to_string) else { continue };
            let Ok(names) = std::fs::read_dir(o.path()) else { continue };
            for n in names.flatten().filter(|e| e.path().is_dir()) {
                let Some(name) = n.file_name().to_str().map(str::to_string) else { continue };
                let Ok(tags) = std::fs::read_dir(n.path()) else { continue };
                for t in tags.flatten().filter(|e| e.path().is_dir()) {
                    let Some(tag) = t.file_name().to_str().map(str::to_string) else { continue };
                    let adapter = AdapterRef::new(&owner, &name, &tag);
                    let r = ModelRef::new_adapter(vendor, repo, quant, adapter);
                    if let Some(m) = self.local_adapter(&r, base_dir) {
                        out.push(m);
                    }
                }
            }
        }
        out
    }
}

fn open_local(reference: ModelRef, dir: PathBuf, weights: PathBuf, format: Format) -> Option<LocalModel> {
    if !weights.is_file() {
        return None;
    }
    let reader = WeightReader::open(weights.to_str()?).ok()?;
    let tokenizer = {
        let t = dir.join(TOKENIZER_FILE);
        t.is_file().then_some(t)
    };
    Some(LocalModel { reference, dir, weights, tokenizer, card: reader.card(), format, adapter: None, roles: None })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_store::test_store;
    use serde_json::json;

    /// A checkpoint downloaded some other way than `brain pull` - a complete
    /// Hugging Face directory with no manifest - is local exactly as the
    /// manifest `brain pull` would have written describes it, and a repo
    /// missing a declared shard is not local at all.
    #[test]
    fn a_downloaded_checkpoint_directory_is_local_without_a_manifest() {
        let store = test_store("brain-modelstore-hf-dir-no-manifest");
        let r = ModelRef::new("deepseek-ai", "tiny-coder", None);
        let dir = store.repo_dir(&r);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), json!({"architectures": ["LlamaForCausalLM"]}).to_string()).unwrap();
        checkpoint::st::save_safetensors(dir.join("model.safetensors").to_str().unwrap(), &[("w".to_string(), vec![2], vec![1.0, 2.0])], &json!({}), None).unwrap();

        let local = store.local(&r).expect("a complete checkpoint directory is local");
        assert_eq!(local.format, Format::Compound);
        assert_eq!(local.roles.as_ref().unwrap()["weights"], dir);
        assert_eq!(local.card.as_ref().unwrap().family, "llama");
        assert!(store.scan().iter().any(|m| m.reference == r), "listed by a scan too");
        assert!(!dir.join(MANIFEST_FILE).exists(), "nothing is written into the store");

        // A shard the index declares but the directory lacks: an
        // interrupted download, not a model.
        std::fs::write(dir.join("model.safetensors.index.json"), json!({"weight_map": {"w": "model-00002-of-00002.safetensors"}}).to_string()).unwrap();
        assert!(store.local(&r).is_none());
        // An architecture brain does not know is not a local model either.
        let other = ModelRef::new("someone", "mystery", None);
        let odir = store.repo_dir(&other);
        std::fs::create_dir_all(&odir).unwrap();
        std::fs::write(odir.join("config.json"), json!({"architectures": ["MysteryForCausalLM"]}).to_string()).unwrap();
        checkpoint::st::save_safetensors(odir.join("model.safetensors").to_str().unwrap(), &[("w".to_string(), vec![1], vec![1.0])], &json!({}), None).unwrap();
        assert!(store.local(&other).is_none());
    }

    fn write_base_fixture(store: &Store, vendor: &str, repo: &str) {
        let dir = store.repo_dir(&ModelRef::new(vendor, repo, None));
        std::fs::create_dir_all(&dir).unwrap();
        let card = ModelCard::new(format!("{vendor}/{repo}"), "qwen");
        checkpoint::st::save_safetensors(
            dir.join(BASE_WEIGHTS_FILE).to_str().unwrap(),
            &[("weight".to_string(), vec![2], vec![1.0, 2.0])],
            &json!({"hidden_size": 8}),
            Some(&card),
        )
        .unwrap();
        std::fs::write(dir.join(TOKENIZER_FILE), b"{}").unwrap();
    }

    #[test]
    fn every_declared_arch_variant_quant_token_parses_as_a_real_quant() {
        // `brain_arch::Variant::quants` stays a leaf-crate `&'static str` (see
        // that field's own doc for why), so this is the one place its
        // spelling is checked against the closed `Quant` enum it is supposed
        // to mirror -- both crates are already in scope here, unlike in
        // `brain-arch` itself.
        for a in brain_arch::ARCHS {
            for v in a.variants {
                for q in v.quants {
                    assert!(Quant::parse(q).is_some(), "{:?}: variant {:?} declares quant {q:?}, which is not a real Quant token", a.id, v.reference);
                }
            }
        }
    }

    #[test]
    fn repo_dir_is_vendor_slash_repo_regardless_of_quant() {
        let store = test_store("modelstore-lib-test-repo-dir");
        let base = ModelRef::new("Qwen", "Qwen3-0.6B", None);
        let quantized = ModelRef::new("Qwen", "Qwen3-0.6B", Some(Quant::Q4KM));
        assert_eq!(store.repo_dir(&base), store.repo_dir(&quantized));
        assert_eq!(store.repo_dir(&base), store.root().join("Qwen").join("Qwen3-0.6B"));
    }

    #[test]
    fn local_finds_a_real_base_model_and_reads_its_card_and_tokenizer() {
        let store = test_store("modelstore-lib-test-local-base");
        write_base_fixture(&store, "Qwen", "Qwen3-0.6B");

        let r = ModelRef::new("Qwen", "Qwen3-0.6B", None);
        let local = store.local(&r).expect("fixture should be found");
        assert_eq!(local.format, Format::Safetensors);
        assert!(local.tokenizer.is_some());
        let card = local.card.expect("save_safetensors wrote a card");
        assert_eq!(card.id, "Qwen/Qwen3-0.6B");
    }

    fn write_compound_fixture(store: &Store, vendor: &str, repo: &str) {
        let dir = store.repo_dir(&ModelRef::new(vendor, repo, None));
        std::fs::create_dir_all(dir.join("transformer")).unwrap();
        std::fs::create_dir_all(dir.join("vae")).unwrap();
        std::fs::write(dir.join("transformer").join("config.json"), b"{}").unwrap();
        std::fs::write(dir.join("vae").join("diffusion_pytorch_model.safetensors"), b"stub").unwrap();
        let manifest = CompoundManifest {
            id: format!("{vendor}/{repo}"),
            family: "zimage".to_string(),
            roles: BTreeMap::from([
                ("dit".to_string(), "transformer".to_string()),
                ("vae".to_string(), "vae/diffusion_pytorch_model.safetensors".to_string()),
            ]),
        };
        std::fs::write(dir.join(MANIFEST_FILE), serde_json::to_vec(&manifest).unwrap()).unwrap();
    }

    #[test]
    fn local_finds_a_compound_model_via_its_manifest_and_resolves_every_role() {
        let store = test_store("modelstore-lib-test-compound-local");
        write_compound_fixture(&store, "Tongyi-MAI", "Z-Image-Turbo");

        let r = ModelRef::new("Tongyi-MAI", "Z-Image-Turbo", None);
        let local = store.local(&r).expect("compound fixture should be found");
        assert_eq!(local.format, Format::Compound);
        assert!(local.tokenizer.is_none());
        let card = local.card.expect("local_compound synthesizes a card");
        assert_eq!(card.id, "Tongyi-MAI/Z-Image-Turbo");
        assert_eq!(card.family, "zimage");
        let roles = local.roles.expect("compound model must carry roles");
        assert_eq!(roles.len(), 2);
        assert!(roles["dit"].ends_with("transformer"));
        assert!(roles["vae"].ends_with("diffusion_pytorch_model.safetensors"));
    }

    #[test]
    fn local_compound_is_none_when_a_role_path_is_missing_incomplete_fetch() {
        let store = test_store("modelstore-lib-test-compound-incomplete");
        write_compound_fixture(&store, "Tongyi-MAI", "Z-Image-Turbo");
        // Simulate an interrupted fetch: the manifest is there, but one of its
        // role paths never landed.
        std::fs::remove_dir_all(store.repo_dir(&ModelRef::new("Tongyi-MAI", "Z-Image-Turbo", None)).join("transformer")).unwrap();

        let r = ModelRef::new("Tongyi-MAI", "Z-Image-Turbo", None);
        assert!(store.local(&r).is_none(), "an incomplete compound model must not resolve as found");
    }

    #[test]
    fn local_compound_rejects_a_role_path_that_escapes_the_repo_dir() {
        let store = test_store("modelstore-lib-test-compound-traversal");
        let dir = store.repo_dir(&ModelRef::new("Tongyi-MAI", "Z-Image-Turbo", None));
        std::fs::create_dir_all(&dir).unwrap();
        let manifest = CompoundManifest {
            id: "Tongyi-MAI/Z-Image-Turbo".to_string(),
            family: "zimage".to_string(),
            roles: BTreeMap::from([("vae".to_string(), "../../etc/passwd".to_string())]),
        };
        std::fs::write(dir.join(MANIFEST_FILE), serde_json::to_vec(&manifest).unwrap()).unwrap();

        let r = ModelRef::new("Tongyi-MAI", "Z-Image-Turbo", None);
        let result = store.local_compound(&r, &dir).expect("manifest is present, so this must not be None");
        match result {
            Err(LocalError::UnsafeRolePath { role, rel }) => {
                assert_eq!(role, "vae");
                assert_eq!(rel, "../../etc/passwd");
            }
            Err(other) => panic!("expected UnsafeRolePath, got {other:?}"),
            Ok(_) => panic!("expected UnsafeRolePath, got a resolved LocalModel"),
        }
    }

    #[test]
    fn local_detailed_names_the_missing_role_instead_of_a_bare_not_found() {
        let store = test_store("modelstore-lib-test-compound-detailed-missing");
        write_compound_fixture(&store, "Tongyi-MAI", "Z-Image-Turbo");
        let dir = store.repo_dir(&ModelRef::new("Tongyi-MAI", "Z-Image-Turbo", None));
        // Simulate an interrupted fetch: the manifest is there, but the "vae"
        // role's file never landed.
        std::fs::remove_file(dir.join("vae").join("diffusion_pytorch_model.safetensors")).unwrap();

        let r = ModelRef::new("Tongyi-MAI", "Z-Image-Turbo", None);
        match store.local_detailed(&r) {
            Err(LocalError::MissingRole { role, .. }) => assert_eq!(role, "vae"),
            Err(other) => panic!("expected MissingRole, got {other:?}"),
            Ok(_) => panic!("expected MissingRole, got a resolved LocalModel"),
        }
        // The plain Option-returning `local` keeps its existing "not found"
        // behavior -- callers that don't want the detail see none of it.
        assert!(store.local(&r).is_none());
    }

    #[test]
    fn local_detailed_names_an_unsafe_role_path_the_same_as_local_compound() {
        let store = test_store("modelstore-lib-test-compound-detailed-traversal");
        let dir = store.repo_dir(&ModelRef::new("Tongyi-MAI", "Z-Image-Turbo", None));
        std::fs::create_dir_all(&dir).unwrap();
        let manifest = CompoundManifest {
            id: "Tongyi-MAI/Z-Image-Turbo".to_string(),
            family: "zimage".to_string(),
            roles: BTreeMap::from([("vae".to_string(), "../../etc/passwd".to_string())]),
        };
        std::fs::write(dir.join(MANIFEST_FILE), serde_json::to_vec(&manifest).unwrap()).unwrap();

        let r = ModelRef::new("Tongyi-MAI", "Z-Image-Turbo", None);
        match store.local_detailed(&r) {
            Err(LocalError::UnsafeRolePath { role, rel }) => {
                assert_eq!(role, "vae");
                assert_eq!(rel, "../../etc/passwd");
            }
            Err(other) => panic!("expected UnsafeRolePath, got {other:?}"),
            Ok(_) => panic!("expected UnsafeRolePath, got a resolved LocalModel"),
        }
    }

    #[test]
    fn scan_finds_a_compound_model_alongside_a_single_file_one() {
        let store = test_store("modelstore-lib-test-compound-scan");
        write_base_fixture(&store, "Qwen", "Qwen3-0.6B");
        write_compound_fixture(&store, "Tongyi-MAI", "Z-Image-Turbo");

        let found = store.scan();
        let refs: Vec<ModelRef> = found.iter().map(|m| m.reference.clone()).collect();
        assert!(refs.contains(&ModelRef::new("Qwen", "Qwen3-0.6B", None)));
        assert!(refs.contains(&ModelRef::new("Tongyi-MAI", "Z-Image-Turbo", None)));
        assert_eq!(found.len(), 2);
    }

    fn tiny_gguf_tensor(name: &str) -> checkpoint::gguf_write::TensorOut {
        checkpoint::gguf_write::TensorOut {
            name: name.to_string(),
            shape: vec![4],
            ty: checkpoint::gguf::GgmlType::F32.id(),
            data: [1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    /// One distinctly-named tensor per part - a real split never repeats a
    /// tensor name across parts, and `MmapGguf::open`'s own merge refuses
    /// one that does.
    fn three_split_parts() -> Vec<Vec<checkpoint::gguf_write::TensorOut>> {
        vec![vec![tiny_gguf_tensor("w0")], vec![tiny_gguf_tensor("w1")], vec![tiny_gguf_tensor("w2")]]
    }

    /// `local`/`scan` must find a SPLIT quant (`<QUANT>-NNNNN-of-MMMMM.gguf`,
    /// what [`recipe::GgufRecipe::artifacts`] downloads a multi-part
    /// quantization as) exactly like a plain `<QUANT>.gguf`, resolving to
    /// part 1's path - the one `MmapGguf::open` needs to find every sibling.
    #[test]
    fn local_finds_a_split_quant_and_resolves_to_part_1() {
        let store = test_store("modelstore-lib-test-split-quant-local");
        let dir = store.repo_dir(&ModelRef::new("unsloth", "FLUX.2-klein-9B-GGUF", None));
        std::fs::create_dir_all(&dir).unwrap();
        checkpoint::gguf_write::write_split(dir.to_str().unwrap(), "Q4_K_M", &[], &three_split_parts(), 32).unwrap();

        let r = ModelRef::new("unsloth", "FLUX.2-klein-9B-GGUF", Some(Quant::Q4KM));
        let local = store.local(&r).expect("split quant should be found");
        assert_eq!(local.format, Format::Gguf);
        assert!(local.weights.ends_with("Q4_K_M-00001-of-00003.gguf"), "{}", local.weights.display());
    }

    /// A repository named without a quant resolves to the one quant its directory holds (a pulled GGUF release,
    /// beside files of no quant such as a multi-token-prediction head), and to nothing when it holds two.
    #[test]
    fn a_bare_reference_names_the_only_quant_its_directory_holds() {
        let store = test_store("modelstore-lib-test-only-quant");
        let r = ModelRef::new("ggml-org", "Qwen4-35B-A3B-GGUF", None);
        let dir = store.repo_dir(&r);
        std::fs::create_dir_all(&dir).unwrap();
        checkpoint::gguf_write::write_split(dir.to_str().unwrap(), "Q4_K_M", &[], &three_split_parts(), 32).unwrap();
        checkpoint::gguf_write::write(dir.join("mtp-Qwen4-35B-A3B-Q8_0.gguf").to_str().unwrap(), &[], &[tiny_gguf_tensor("head")], 32).unwrap();

        let local = store.local(&r).expect("the one quant is found under the bare reference");
        assert_eq!((local.format, local.reference.clone()), (Format::Gguf, r.clone()));
        assert!(local.weights.ends_with("Q4_K_M-00001-of-00003.gguf"), "{}", local.weights.display());

        checkpoint::gguf_write::write(dir.join("Q8_0.gguf").to_str().unwrap(), &[], &[tiny_gguf_tensor("w")], 32).unwrap();
        assert!(store.local(&r).is_none(), "two quants: the caller names one");
    }

    /// A repo dir holding a 3-part split quant must appear exactly ONCE in
    /// `scan()` - each part's filename declares the same quant, and without
    /// dedup that would register the same `LocalModel` three times.
    #[test]
    fn scan_dedupes_a_split_quants_parts_into_one_local_model() {
        let store = test_store("modelstore-lib-test-split-quant-scan");
        let dir = store.repo_dir(&ModelRef::new("unsloth", "FLUX.2-klein-9B-GGUF", None));
        std::fs::create_dir_all(&dir).unwrap();
        checkpoint::gguf_write::write_split(dir.to_str().unwrap(), "Q4_K_M", &[], &three_split_parts(), 32).unwrap();

        let found = store.scan();
        let matching: Vec<&LocalModel> = found.iter().filter(|m| m.reference.vendor() == "unsloth").collect();
        assert_eq!(matching.len(), 1, "expected exactly one LocalModel for the 3-part split, got {}", matching.len());
        assert_eq!(matching[0].reference.quant(), Some(Quant::Q4KM));
    }

    #[test]
    fn local_returns_none_when_nothing_is_on_disk() {
        let store = test_store("modelstore-lib-test-local-missing");
        let r = ModelRef::new("Qwen", "Qwen3-0.6B", None);
        assert!(store.local(&r).is_none());
    }

    #[test]
    fn scan_finds_the_base_model_and_ignores_unrelated_files() {
        let store = test_store("modelstore-lib-test-scan");
        write_base_fixture(&store, "Qwen", "Qwen3-0.6B");
        // A stray file that must not be picked up as a quant artifact.
        std::fs::write(store.repo_dir(&ModelRef::new("Qwen", "Qwen3-0.6B", None)).join("README.md"), b"hi").unwrap();

        let found = store.scan();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].reference, ModelRef::new("Qwen", "Qwen3-0.6B", None));
    }

    #[test]
    fn scan_across_two_vendors_returns_both_sorted_by_reference() {
        let store = test_store("modelstore-lib-test-scan-multi");
        write_base_fixture(&store, "Qwen", "Qwen3-0.6B");
        write_base_fixture(&store, "LiquidAI", "LFM2.5-350M");

        let found = store.scan();
        let refs: Vec<ModelRef> = found.into_iter().map(|m| m.reference).collect();
        let mut sorted = refs.clone();
        sorted.sort();
        assert_eq!(refs, sorted);
        assert_eq!(refs.len(), 2);
    }

    fn write_adapter_fixture(store: &Store, vendor: &str, repo: &str, owner: &str, name: &str, tag: &str) {
        let base_dir = store.repo_dir(&ModelRef::new(vendor, repo, None));
        let adapter_dir = base_dir.join(ADAPTERS_DIR).join(owner).join(name).join(tag);
        std::fs::create_dir_all(&adapter_dir).unwrap();
        let card_id = format!("{vendor}/{repo}:{owner}:{name}:{tag}");
        let mut card = ModelCard::new(&card_id, "qwen");
        card.variant_of = Some(format!("{vendor}/{repo}"));
        card.adapter = Some(checkpoint::st::Adapter {
            kind: "lora".into(),
            rank: Some(8),
            base: Some(format!("{vendor}/{repo}")),
            alpha: Some(16.0),
            targets: Some(vec!["wq".into()]),
            dataset_id: None,
            per_target: None, modules_to_save: None,
        });
        checkpoint::st::save_safetensors(
            adapter_dir.join(ADAPTER_WEIGHTS_FILE).to_str().unwrap(),
            &[("blocks.0.attn.wq.weight.lora_a".to_string(), vec![2], vec![0.1, 0.2])],
            &json!({"rank": 8, "alpha": 16.0}),
            Some(&card),
        )
        .unwrap();
    }

    #[test]
    fn local_resolves_an_adapter_ref_to_base_weights_plus_the_adapter_file() {
        let store = test_store("modelstore-lib-test-adapter-local");
        write_base_fixture(&store, "Qwen", "Qwen3-0.6B");
        write_adapter_fixture(&store, "Qwen", "Qwen3-0.6B", "swedishembedded-com", "generic-sft", "latest");

        let r = ModelRef::parse("Qwen/Qwen3-0.6B:swedishembedded-com:generic-sft:latest").unwrap();
        let found = store.local(&r).expect("adapter should resolve");
        assert!(found.weights.ends_with(BASE_WEIGHTS_FILE), "weights must point at the BASE model: {:?}", found.weights);
        assert!(found.weights.is_file());
        let adapter_path = found.adapter.expect("adapter path must be set");
        assert!(adapter_path.ends_with(ADAPTER_WEIGHTS_FILE));
        assert!(adapter_path.is_file());
        assert_eq!(found.tokenizer, Some(store.repo_dir(&ModelRef::new("Qwen", "Qwen3-0.6B", None)).join(TOKENIZER_FILE)));
        let card = found.card.expect("adapter file's card");
        assert_eq!(card.id, "Qwen/Qwen3-0.6B:swedishembedded-com:generic-sft:latest");
        assert_eq!(card.adapter.unwrap().rank, Some(8));
    }

    /// A release stored as one split quant (`<QUANT>-NNNNN-of-MMMMM.gguf`, the only quant of its repo) has the adapters
    /// trained over it listed against that quant, their weights its first part.
    #[test]
    fn a_scan_lists_the_adapter_of_a_split_quant_against_its_first_part() {
        let store = test_store("modelstore-lib-test-adapter-split-quant");
        let base = ModelRef::new("ggml-org", "Qwen4-35B-A3B-GGUF", None);
        let dir = store.repo_dir(&base);
        std::fs::create_dir_all(&dir).unwrap();
        checkpoint::gguf_write::write_split(dir.to_str().unwrap(), "Q4_K_M", &[], &three_split_parts(), 32).unwrap();
        write_adapter_fixture(&store, "ggml-org", "Qwen4-35B-A3B-GGUF", "local", "chat", "latest");

        let adapters: Vec<LocalModel> = store.scan().into_iter().filter(|m| m.adapter.is_some()).collect();
        assert_eq!(adapters.len(), 1, "{:?}", adapters.iter().map(|m| m.reference.to_string()).collect::<Vec<_>>());
        assert_eq!(adapters[0].reference.to_string(), "ggml-org/Qwen4-35B-A3B-GGUF-Q4_K_M:local:chat:latest");
        assert_eq!(adapters[0].weights, dir.join("Q4_K_M-00001-of-00003.gguf"));
        assert_eq!(adapters[0].format, Format::Gguf);
    }

    #[test]
    fn local_is_none_when_the_base_is_missing_even_if_the_adapter_exists() {
        let store = test_store("modelstore-lib-test-adapter-no-base");
        write_adapter_fixture(&store, "Qwen", "Qwen3-0.6B", "owner", "name", "latest");
        let r = ModelRef::parse("Qwen/Qwen3-0.6B:owner:name:latest").unwrap();
        assert!(store.local(&r).is_none());
    }

    #[test]
    fn local_is_none_when_the_adapter_is_missing_even_if_the_base_exists() {
        let store = test_store("modelstore-lib-test-adapter-no-adapter");
        write_base_fixture(&store, "Qwen", "Qwen3-0.6B");
        let r = ModelRef::parse("Qwen/Qwen3-0.6B:owner:name:latest").unwrap();
        assert!(store.local(&r).is_none());
    }

    /// An adapter trained on a downloaded `transformers` directory (no
    /// `model.brain.safetensors` beside it) is as servable as one trained on
    /// a brain checkpoint: it is its own catalog entry, carrying the
    /// directory the base reads from and the adapter's own file, under the
    /// base's family so the resident that serves the base serves it.
    #[test]
    fn an_adapter_on_a_downloaded_checkpoint_directory_is_its_own_servable_entry() {
        let store = test_store("modelstore-lib-test-scan-adapter-on-hf-dir");
        let base = ModelRef::new("someone", "llama-ish", None);
        let dir = store.repo_dir(&base);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), json!({"architectures": ["LlamaForCausalLM"]}).to_string()).unwrap();
        checkpoint::st::save_safetensors(dir.join("model.safetensors").to_str().unwrap(), &[("w".to_string(), vec![2], vec![1.0, 2.0])], &json!({}), None).unwrap();
        write_adapter_fixture(&store, "someone", "llama-ish", "acme", "tuned", "v1");

        let found = store.scan();
        let refs: Vec<String> = found.iter().map(|m| m.reference.to_string()).collect();
        assert_eq!(found.len(), 2, "the base and its adapter: {refs:?}");
        let adapter = found.iter().find(|m| m.adapter.is_some()).expect("the adapter is listed");
        assert_eq!(adapter.reference.to_string(), "someone/llama-ish:acme:tuned:v1");
        assert_eq!(adapter.roles.as_ref().expect("served from the base's directory")["weights"], dir);
        let card = adapter.card.as_ref().expect("the adapter's card");
        assert_eq!(card.id, "someone/llama-ish:acme:tuned:v1");
        assert_eq!(card.family, "llama", "the base's family decides which resident serves it");
        assert!(adapter.adapter.as_ref().unwrap().ends_with(ADAPTER_WEIGHTS_FILE));
        // A dangling adapter (base gone) is still nothing.
        std::fs::remove_file(dir.join("model.safetensors")).unwrap();
        assert!(store.scan().iter().all(|m| m.adapter.is_none()));
    }

    #[test]
    fn scan_finds_a_base_model_and_its_adapter_as_two_distinct_entries() {
        let store = test_store("modelstore-lib-test-scan-adapter");
        write_base_fixture(&store, "Qwen", "Qwen3-0.6B");
        write_adapter_fixture(&store, "Qwen", "Qwen3-0.6B", "swedishembedded-com", "generic-sft", "latest");

        let found = store.scan();
        assert_eq!(found.len(), 2, "base and adapter must be two distinct catalog entries, not merged");
        let refs: Vec<String> = found.iter().map(|m| m.reference.to_string()).collect();
        assert!(refs.contains(&"Qwen/Qwen3-0.6B".to_string()));
        assert!(refs.contains(&"Qwen/Qwen3-0.6B:swedishembedded-com:generic-sft:latest".to_string()));
    }
}
