// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Shared weight container, backed by safetensors (see [`st`]). Used for
//! inference weights and training checkpoints. The public `Container` API is
//! preserved: `header` carries `{"config": ...}` and every tensor has role `""`
//! (safetensors has no role concept). Reads/writes delegate to [`st`].

use std::collections::HashMap;

use serde_json::Value;

pub mod coverage;
pub mod safetensors;
pub mod st;
pub mod gguf;
pub mod quant;
pub mod gguf_write;
/// Quantize a checkpoint and write it as a GGUF.
pub mod quantize;
pub mod mmap;
/// Positioned file I/O and page-cache hints for every supported system.
pub mod pio;
pub mod weightio;
/// A tensor source over `gguf::MmapGguf`.
pub mod gguf_src;
pub mod license;
pub mod load_progress;
pub mod remap;
pub mod rewrite;
pub mod packed;
pub mod split;
pub mod srccheck;
pub mod torchpt;
pub mod torchpt_write;
pub mod zipread;
#[cfg(test)]
mod testalloc;

/// A by-name source of f32 tensor data for **streaming** model construction.
/// Both the eager `HashMap<String, Vec<f32>>` (a whole-model host copy) and the
/// mmap-backed [`weightio::WeightReader`] (one tensor decoded on demand)
/// implement it, so a builder can pull each weight, upload it to the device, and
/// drop it - peak host allocation ≈ one tensor of f32 - without ever holding the
/// entire model as a map (the second host copy the eager `by_role("")` load kept
/// alongside the device weights).
/// Implements [`TensorSource`] for a wrapper type by forwarding EVERY method
/// to its field `$field` - a source opened under a model's own validation
/// (`ltxv`'s, `wan`'s, `gemma4`'s GGUF readers) that adds nothing to how
/// tensors are read. Forwarding by hand let each wrapper silently fall back to
/// a trait default whenever the trait grew a method: a range read decoded the
/// whole tensor, and a page-release hint did nothing.
#[macro_export]
macro_rules! forward_tensor_source {
    ($ty:ty, $field:ident) => {
        impl $crate::TensorSource for $ty {
            fn with_tensor(&self, name: &str, f: &mut dyn FnMut(&[f32])) -> bool {
                $crate::TensorSource::with_tensor(&self.$field, name, f)
            }
            fn raw_words(&self, name: &str) -> Option<&[u32]> {
                $crate::TensorSource::raw_words(&self.$field, name)
            }
            fn with_tensor_chunks(&self, name: &str, max_elems: usize, f: &mut dyn FnMut(u64, &[f32])) -> bool {
                $crate::TensorSource::with_tensor_chunks(&self.$field, name, max_elems, f)
            }
            fn with_tensor_range(&self, name: &str, start: usize, len: usize, f: &mut dyn FnMut(&[f32])) -> bool {
                $crate::TensorSource::with_tensor_range(&self.$field, name, start, len, f)
            }
            fn with_tensor_u32_chunks(&self, name: &str, max_elems: usize, f: &mut dyn FnMut(u64, &[u32])) -> bool {
                $crate::TensorSource::with_tensor_u32_chunks(&self.$field, name, max_elems, f)
            }
            fn numel(&self, name: &str) -> Option<usize> {
                $crate::TensorSource::numel(&self.$field, name)
            }
            fn raw_blocks(&self, name: &str) -> Option<($crate::gguf::BlockLayout, std::borrow::Cow<'_, [u8]>)> {
                $crate::TensorSource::raw_blocks(&self.$field, name)
            }
            fn raw_block_layout(&self, name: &str) -> Option<$crate::gguf::BlockLayout> {
                $crate::TensorSource::raw_block_layout(&self.$field, name)
            }
            fn advise_drop(&self, name: &str) {
                $crate::TensorSource::advise_drop(&self.$field, name)
            }
            fn packed_descriptor(&self, name: &str) -> Option<$crate::packed::TensorDescriptor> {
                $crate::TensorSource::packed_descriptor(&self.$field, name)
            }
            fn load_packed(&self, names: &[&str], req: &$crate::packed::LoadRequest<'_>, sink: &mut dyn $crate::packed::TensorSink) -> Result<Option<$crate::packed::LoadReport>, String> {
                $crate::TensorSource::load_packed(&self.$field, names, req, sink)
            }
        }
    };
}

pub trait TensorSource {
    /// Invoke `f` with tensor `name`'s f32 data if present; returns whether it
    /// was found. The slice is valid only for the call - a `WeightReader`
    /// decodes into a temporary that is dropped on return (streaming), a
    /// `HashMap` lends its stored vec (no copy).
    fn with_tensor(&self, name: &str, f: &mut dyn FnMut(&[f32])) -> bool;

    /// Zero-copy path: `name`'s bytes AS ALREADY-STORED `u32` words, borrowed
    /// straight from wherever the source keeps them - no allocation, no
    /// decode. Only `Some` when the on-disk (or in-memory) representation is
    /// already exactly what the device binds (`F32`/packed-int8 `U32`) and,
    /// for an mmap-backed source, the byte range is 4-byte aligned. `None`
    /// means "not zero-copyable here" - the caller falls back to
    /// [`with_tensor_chunks`](Self::with_tensor_chunks) or
    /// [`with_tensor`](Self::with_tensor). Default: never zero-copyable (safe
    /// for any implementor that doesn't override it).
    fn raw_words(&self, _name: &str) -> Option<&[u32]> {
        None
    }

    /// Ordered chunks of at most `max_elems` f32, each decoded into a SINGLE
    /// reused scratch buffer owned by this call - so peak *extra* host
    /// allocation is `O(max_elems)`, never `O(tensor)`. Returns whether the
    /// tensor was found (`f` is never called if not). Default: materializes
    /// the whole tensor via [`with_tensor`](Self::with_tensor) and hands it
    /// over as one chunk at offset 0 - i.e. reproduces exactly what every
    /// implementor already does today. An mmap-backed source overrides this
    /// to decode incrementally instead.
    fn with_tensor_chunks(&self, name: &str, _max_elems: usize, f: &mut dyn FnMut(u64, &[f32])) -> bool {
        self.with_tensor(name, &mut |d| f(0, d))
    }

    /// Elements `[start, start + len)` of `name`'s flat layout, decoded WITHOUT
    /// decoding the rest of the tensor when the source can avoid it. Returns
    /// whether the tensor was found and the range lies inside it (`f` is never
    /// called otherwise - never a silently truncated read).
    ///
    /// The default decodes the whole tensor via [`with_tensor`](Self::with_tensor)
    /// and slices, which is correct for every f32-backed source (the data is
    /// already in memory). A quantised, mmap-backed source overrides it to
    /// decode only the blocks the range touches (`MmapGguf::tensor_range`):
    /// without that, reading ONE expert out of a stacked `[n_experts, ..]`
    /// tensor costs the whole stack - work proportional to the expert count of the layer.
    fn with_tensor_range(&self, name: &str, start: usize, len: usize, f: &mut dyn FnMut(&[f32])) -> bool {
        let mut in_range = false;
        let found = self.with_tensor(name, &mut |d| {
            if start.checked_add(len).is_some_and(|end| end <= d.len()) {
                in_range = true;
                f(&d[start..start + len]);
            }
        });
        found && in_range
    }

    /// Ordered chunks of at most `max_elems` **packed `u32` words** - the
    /// bounded reader for brain's int8-native storage convention
    /// (`model::int8::quantize_weight`'s 4-int8-per-`u32` layout, written by
    /// `weightio::StWriter::write_u32`; its scale sibling is a separate
    /// `[n, k/32]` F32 tensor - `weightio::PACKED_INT8_LAYOUT`). Same `O(max_elems)` peak guarantee as
    /// [`with_tensor_chunks`](Self::with_tensor_chunks), for the dtype that
    /// one cannot serve (a packed tensor has no meaningful f32 decoding).
    ///
    /// Returns whether the tensor was found AND could be served as packed
    /// words. The default satisfies it from [`raw_words`](Self::raw_words)
    /// when that lends a zero-copy view, and otherwise reports `false` - a
    /// source with no packed-word representation (a plain f32 `HashMap`, a
    /// GGUF) genuinely has nothing to give here, and saying so is better than
    /// silently reinterpreting float bits as packed lanes.
    fn with_tensor_u32_chunks(&self, name: &str, max_elems: usize, f: &mut dyn FnMut(u64, &[u32])) -> bool {
        match self.raw_words(name) {
            Some(words) => {
                let chunk = if max_elems == 0 { words.len().max(1) } else { max_elems };
                for (i, part) in words.chunks(chunk).enumerate() {
                    f((i * chunk) as u64, part);
                }
                true
            }
            None => false,
        }
    }

    /// Element count of `name`, if cheaply known without decoding. Default:
    /// unknown (`None`) - callers that need it fall back to `with_tensor`.
    fn numel(&self, _name: &str) -> Option<usize> {
        None
    }

    /// [`raw_words`](Self::raw_words)'s sibling for storage that is NOT what
    /// the device binds but IS something a caller can consume without an fp32
    /// round trip - `name`'s bytes exactly as the source holds them, plus the
    /// block format that decodes them. The zero-fp32 path a Q8_0 tensor takes
    /// on its way to brain's packed-int8 layout
    /// (`gguf::int8_direct::try_i8_rect`), or a K-quant tensor uploaded
    /// verbatim to a kernel that decodes blocks in WGSL, both go through
    /// this.
    ///
    /// The lend is the WHOLE tensor; a caller wanting a sub-rectangle slices
    /// it itself using `layout.block_elems()`/`block_bytes()` to find the cut
    /// points - a quant block is the smallest independently decodable unit,
    /// so there is no meaningful finer-grained lend. Usually borrowed from
    /// the source's own storage (no allocation, valid for the lifetime of
    /// `&self`); owned when the source rearranges whole blocks without
    /// decoding them (`remap::Fetch::RowPermute`).
    ///
    /// Unlike [`raw_words`](Self::raw_words) there is no alignment
    /// precondition - `&[u8]` has nothing to align - so a correct
    /// implementation reports `Some` for every tensor whose on-disk
    /// representation is a known quantized block format, not selectively.
    ///
    /// Default: `None`, "this source has no quantized representation to
    /// lend". Correct for every f32-backed source (a plain `HashMap`,
    /// safetensors) and - the case that matters - for ANY wrapper that
    /// transforms tensor VALUES on read. A transform applied on
    /// [`with_tensor`](Self::with_tensor) but skipped here would hand the
    /// caller PRE-transform bytes, silently, and it is weights: see
    /// `qwen35::int8_gguf_resident::SsmALogFix`'s explicit refusal for the
    /// worked example, and `remap::RemapSource`'s `Fetch::Concat` arm for the
    /// structural case (a destination assembled from several source pieces
    /// has no single contiguous block range to lend).
    fn raw_blocks(&self, _name: &str) -> Option<(gguf::BlockLayout, std::borrow::Cow<'_, [u8]>)> {
        None
    }

    /// The layout [`raw_blocks`](Self::raw_blocks) would lend `name` in,
    /// without producing the bytes - what a memory plan asks before loading.
    /// A source whose lend is a computed copy overrides this to answer
    /// without making one.
    fn raw_block_layout(&self, name: &str) -> Option<gguf::BlockLayout> {
        self.raw_blocks(name).map(|(layout, _)| layout)
    }

    /// Best-effort hint that the caller is done with `name` and any
    /// page-cache-backed pages behind it may be dropped now rather than
    /// waiting for memory-pressure-triggered reclaim. Default: a no-op -
    /// correct for a `HashMap` (nothing mmap-backed to advise) and for any
    /// wrapper with no opinion of its own.
    ///
    /// Touched mmap pages stay resident until the kernel reclaims them,
    /// which under cgroup v2 only happens once the cgroup is under real
    /// pressure - a large checkpoint streamed sequentially through
    /// `with_tensor_chunks` therefore still accrues its FULL on-disk size as
    /// page cache by the time it has been fully read, even though the
    /// caller (having already uploaded each tensor to its destination) has
    /// no further use for any of it. Measured on MiniMax-H3's 63GB
    /// `text_encoder/`: a streamed int8 decode-only load whose destination
    /// buffers alone total ~33GB nonetheless climbed to within a few GB of a
    /// 150GB cap before the kernel's own pressure-driven reclaim caught up.
    /// An mmap-backed source overrides this to call `MADV_DONTNEED` on that
    /// tensor's own byte range
    /// (`mmap::MmapSafetensors::advise_dontneed_tensor`), so a caller that
    /// calls this once per tensor right after consuming it keeps the
    /// resident footprint close to the true working set throughout the
    /// load, not just once memory pressure forces the issue.
    fn advise_drop(&self, _name: &str) {}

    /// The stored descriptor (shape, encoding) of `name` when this source can
    /// serve it packed; `None` for a source with no packed view.
    fn packed_descriptor(&self, _name: &str) -> Option<packed::TensorDescriptor> {
        None
    }

    /// Stream the tensors `names` (one tensor, or several joined row-wise into
    /// one fused tensor) into `sink` through the tiled load executor under
    /// `req`: the packed counterpart of [`with_tensor`](Self::with_tensor), for a
    /// consumer (a device upload) that takes a destination encoding directly,
    /// with one tile of staging leased from `req.workspace` and no f32 copy of
    /// the tensor.
    ///
    /// `Ok(None)` means "not served here, use the f32 interface": the default
    /// (no packed view), an unknown name, a value-changing wrapper, a request
    /// the executor cannot plan (no encoder, no lossless repack, parts that
    /// cannot be fused without re-quantizing). Nothing has been written to
    /// `sink` then. `Err` is a failure after the load started. A wrapper
    /// forwards this only for tensors whose values it does not change.
    fn load_packed(&self, _names: &[&str], _req: &packed::LoadRequest<'_>, _sink: &mut dyn packed::TensorSink) -> Result<Option<packed::LoadReport>, String> {
        Ok(None)
    }
}

/// A source lent by reference as an owned one (`Box<dyn TensorSource + 'a>`), every read forwarded: for a caller that
/// hands out a view of a source it keeps.
pub struct Borrowed<'a>(pub &'a dyn TensorSource);

impl TensorSource for Borrowed<'_> {
    fn with_tensor(&self, name: &str, f: &mut dyn FnMut(&[f32])) -> bool {
        self.0.with_tensor(name, f)
    }
    fn raw_words(&self, name: &str) -> Option<&[u32]> {
        self.0.raw_words(name)
    }
    fn with_tensor_chunks(&self, name: &str, max_elems: usize, f: &mut dyn FnMut(u64, &[f32])) -> bool {
        self.0.with_tensor_chunks(name, max_elems, f)
    }
    fn with_tensor_range(&self, name: &str, start: usize, len: usize, f: &mut dyn FnMut(&[f32])) -> bool {
        self.0.with_tensor_range(name, start, len, f)
    }
    fn with_tensor_u32_chunks(&self, name: &str, max_elems: usize, f: &mut dyn FnMut(u64, &[u32])) -> bool {
        self.0.with_tensor_u32_chunks(name, max_elems, f)
    }
    fn numel(&self, name: &str) -> Option<usize> {
        self.0.numel(name)
    }
    fn raw_blocks(&self, name: &str) -> Option<(gguf::BlockLayout, std::borrow::Cow<'_, [u8]>)> {
        self.0.raw_blocks(name)
    }
    fn raw_block_layout(&self, name: &str) -> Option<gguf::BlockLayout> {
        self.0.raw_block_layout(name)
    }
    fn advise_drop(&self, name: &str) {
        self.0.advise_drop(name)
    }
    fn packed_descriptor(&self, name: &str) -> Option<packed::TensorDescriptor> {
        self.0.packed_descriptor(name)
    }
    fn load_packed(&self, names: &[&str], req: &packed::LoadRequest<'_>, sink: &mut dyn packed::TensorSink) -> Result<Option<packed::LoadReport>, String> {
        self.0.load_packed(names, req, sink)
    }
}

impl TensorSource for HashMap<String, Vec<f32>> {
    fn with_tensor(&self, name: &str, f: &mut dyn FnMut(&[f32])) -> bool {
        match self.get(name) {
            Some(v) => {
                f(v);
                true
            }
            None => false,
        }
    }
    /// Already f32 in host memory - a bit-cast view, not a new allocation.
    fn raw_words(&self, name: &str) -> Option<&[u32]> {
        self.get(name).map(|v| bytemuck::cast_slice::<f32, u32>(v))
    }
    fn numel(&self, name: &str) -> Option<usize> {
        self.get(name).map(|v| v.len())
    }
}

/// Elements `[start, start + out.len())` of `name` decoded into `out`: a tile reader's one call. Returns whether the
/// tensor was found and the range lies inside it (`out` is untouched otherwise). Bounded to the tile for every source
/// that can decode a range ([`TensorSource::with_tensor_range`]: safetensors, packed and GGUF sources); a source that
/// holds plain f32 already has the tensor in memory.
pub fn read_range_into(src: &dyn TensorSource, name: &str, start: usize, out: &mut [f32]) -> bool {
    src.with_tensor_range(name, start, out.len(), &mut |values| copy_slice_parallel(out, values))
}

/// Elements below which a copy stays on the calling thread.
const PARALLEL_COPY_MIN: usize = 1 << 20;

/// `dst.copy_from_slice(src)`, cut into contiguous pieces on the CPU pool when it is large: one core does not saturate
/// the memory system, and a tile is megabytes.
fn copy_slice_parallel<T: Copy + Send + Sync>(dst: &mut [T], src: &[T]) {
    assert_eq!(dst.len(), src.len(), "copy_slice_parallel: {} into {}", src.len(), dst.len());
    if dst.len() >= PARALLEL_COPY_MIN {
        return backend_cpu::par::chunks_mut(dst, PARALLEL_COPY_MIN, |i, d| d.copy_from_slice(&src[i * PARALLEL_COPY_MIN..i * PARALLEL_COPY_MIN + d.len()]));
    }
    dst.copy_from_slice(src);
}

/// Replace `dst` with `src`, copied across the CPU pool (see [`sized_for_fill`] for the buffer it writes into).
pub(crate) fn copy_parallel(dst: &mut Vec<u8>, src: &[u8]) {
    sized_for_fill(dst, src.len());
    copy_slice_parallel(dst, src);
}

/// Make `buf` exactly `len` elements long for a fill that writes every one of them on the CPU pool. A buffer that is
/// already that long is kept as it is. Any other is replaced by zeroed pages, which the parallel fill touches first (a
/// `resize` would write them all on this thread); the buffer it replaces is released before they are taken, so a tile
/// never holds its old and its new values at once.
pub(crate) fn sized_for_fill<T: Copy + Default>(buf: &mut Vec<T>, len: usize) {
    if buf.len() != len {
        *buf = Vec::new();
        *buf = vec![T::default(); len];
    }
}

/// The shape-carrying eager map several model crates use for a small,
/// wholly-materialized checkpoint (`s3dit::block::Tensors`, `vae`'s import
/// map) - the same role as `HashMap<String, Vec<f32>>` above, plus a shape
/// alongside each tensor's data. Defined here, not in each of those crates,
/// because the orphan rule blocks a foreign crate from implementing a
/// foreign trait for `HashMap` regardless of its type parameters - this is
/// the one place that can be done, for every crate that needs it.
impl TensorSource for HashMap<String, (Vec<usize>, Vec<f32>)> {
    fn with_tensor(&self, name: &str, f: &mut dyn FnMut(&[f32])) -> bool {
        match self.get(name) {
            Some((_, data)) => {
                f(data);
                true
            }
            None => false,
        }
    }
    /// Already f32 in host memory - a bit-cast view, not a new allocation.
    fn raw_words(&self, name: &str) -> Option<&[u32]> {
        self.get(name).map(|(_, data)| bytemuck::cast_slice::<f32, u32>(data))
    }
    fn numel(&self, name: &str) -> Option<usize> {
        self.get(name).map(|(_, data)| data.len())
    }
}

/// One tensor read from a container (role is "" if the header omits it).
pub struct LoadedTensor {
    pub name: String,
    pub role: String,
    pub data: Vec<f32>,
}

pub struct Container {
    pub header: Value,
    pub tensors: Vec<LoadedTensor>,
}

impl Container {
    /// Tensors whose role matches `role`, keyed by name.
    ///
    /// Clones every matching tensor's data - the only option with a `&self`
    /// receiver. A caller that already owns the `Container` and is about to
    /// drop it right after this call (`checkpoint::load(path).by_role("")`,
    /// by far the most common shape) wants [`Self::into_by_role`] instead:
    /// same result, no second copy of the whole checkpoint.
    pub fn by_role(&self, role: &str) -> HashMap<String, Vec<f32>> {
        self.tensors
            .iter()
            .filter(|t| t.role == role)
            .map(|t| (t.name.clone(), t.data.clone()))
            .collect()
    }
    /// [`Self::by_role`], consuming `self` instead of cloning: each matching
    /// tensor's `Vec<f32>` is MOVED into the result rather than copied.
    ///
    /// Measured on a real 32.76 GB fp32 checkpoint (`brain serve`'s Qwen3-8B
    /// activation, `--kernel-profile`'s `re-load checkpoint tensors for engine
    /// build` stage): the clone in `by_role` was, on its own, a bigger cost
    /// than reading and decoding the entire file - a single-threaded copy of
    /// data nothing keeps a second reference to. `checkpoint::load(path)`
    /// only ever exists to feed straight into `by_role("")` at most call
    /// sites in this tree; this is the zero-copy shape of that exact chain.
    pub fn into_by_role(self, role: &str) -> HashMap<String, Vec<f32>> {
        self.tensors
            .into_iter()
            .filter(|t| t.role == role)
            .map(|t| (t.name, t.data))
            .collect()
    }
    pub fn find(&self, name: &str, role: &str) -> Option<&Vec<f32>> {
        self.tensors
            .iter()
            .find(|t| t.name == name && t.role == role)
            .map(|t| &t.data)
    }
}

/// Parse a weight container from an in-memory byte slice; `load` reads the file
/// then calls this. Backed by safetensors; every tensor gets role `""`.
pub fn parse(bytes: &[u8]) -> Container {
    container(st::parse_safetensors(bytes).expect("parse safetensors"))
}

/// Repackage a parsed [`st::StModel`] as the public [`Container`] shape.
fn container(m: st::StModel) -> Container {
    let header = serde_json::json!({ "config": m.config() });
    let tensors = m
        .tensors
        .into_iter()
        .map(|(name, data)| LoadedTensor { name, role: String::new(), data })
        .collect();
    Container { header, tensors }
}

/// Read a whole checkpoint into host memory.
///
/// Eager by design - the ~100 call sites that use this want every tensor as
/// f32 - but eager about the *tensors* only. It goes through
/// [`st::load_safetensors`]'s mapping rather than reading the file into an
/// owned buffer first, so the peak is one copy of the model instead of the
/// file plus the model. A caller that wants only the config should reach for
/// [`read_config`], and one that wants one tensor at a time for
/// [`weightio::WeightReader`].
pub fn load(path: &str) -> Container {
    container(st::load_safetensors(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}")))
}

/// Every tensor of `r` as f32, with its config - [`load`] for a reader, such
/// as a [`weightio::DerivedCheckpoint`] view of a download.
pub fn load_reader(r: &weightio::WeightReader) -> Result<Container, String> {
    let tensors = r
        .names()
        .map(|name| r.tensor(name).map(|data| LoadedTensor { name: name.to_string(), role: String::new(), data }).ok_or_else(|| format!("{name}: listed but unreadable")))
        .collect::<Result<_, _>>()?;
    Ok(Container { header: serde_json::json!({ "config": r.config() }), tensors })
}

/// Every tensor of a host-trained model's container, checked against what its
/// config expects: the one way a fine-tune reads its base or its own output.
///
/// `parse_config` turns the container's `config` into the caller's config and
/// the `(name, element count)` list it implies. A path that is not a file, a
/// config `parse_config` rejects, a missing tensor and a tensor of the wrong
/// size are all errors with a sentence naming the path, because a mistyped
/// path or a checkpoint of another model is an ordinary user mistake, not a
/// panic. Whole-tensor fp32 by design: such a model trains on the host, so its
/// weights are already a `name -> Vec<f32>` map in memory.
pub fn load_host_weights<C>(
    path: &str,
    parse_config: impl FnOnce(&Value) -> Result<(C, Vec<(String, usize)>), String>,
) -> Result<(C, HashMap<String, Vec<f32>>), String> {
    if !std::path::Path::new(path).is_file() {
        return Err(format!("{path}: not a readable checkpoint file"));
    }
    let c = st::load_safetensors(path).map(container).map_err(|e| format!("{path}: {e}"))?;
    let (cfg, expected) = parse_config(&c.header["config"]).map_err(|e| format!("{path}: {e}"))?;
    let weights = c.into_by_role("");
    for (name, want) in expected {
        match weights.get(&name) {
            None => return Err(format!("{path}: missing tensor {name}")),
            Some(v) if v.len() != want => return Err(format!("{path}: {name} has {} elements, expected {want}", v.len())),
            Some(_) => {}
        }
    }
    Ok((cfg, weights))
}

/// The model config of the checkpoint at `path`, for the cost of a header
/// parse - no tensor data is read.
///
/// This is what a call site wanting `block_size`, `vocab` or a whole
/// `SomeConfig::from_json` should use. The eager alternative,
/// `load(path).header["config"]`, materializes every tensor in the file as
/// f32 first and throws them away; on a real checkpoint that is a multi-GB
/// allocation to reach a few hundred bytes of JSON.
///
/// Reads **both** container formats, sniffed by content: a brain-native
/// safetensors answers with its `brain.config`, a GGUF with its KV map (which
/// is where a GGUF keeps the same information).
pub fn read_config(path: &str) -> Value {
    weightio::WeightReader::open(path)
        .unwrap_or_else(|e| panic!("cannot read {path}: {e}"))
        .config()
}

/// Write a checkpoint: `config` is the model config object, `tensors` is an
/// ordered list of (name, shape, data). Delegates to [`st::save_safetensors`],
/// which writes atomically (tmp + rename).
pub fn save(path: &str, config: Value, tensors: &[(String, Vec<u64>, Vec<f32>)]) {
    st::save_safetensors(path, tensors, &config, None).expect("save safetensors");
}

/// Same as [`save`], but attaches a [`st::ModelCard`] to the checkpoint's
/// metadata - the family/id every servable model needs for
/// `crates/serving/src/model_dir.rs::discover()` to auto-register it. An
/// additive sibling, not a `save` signature change: `save`'s ~30 existing
/// call sites (training/research crates that were never meant to be
/// servable) stay untouched; only a family's real save path that wants to
/// be auto-discoverable switches to this one.
pub fn save_carded(path: &str, config: Value, tensors: &[(String, Vec<u64>, Vec<f32>)], card: &st::ModelCard) {
    st::save_safetensors(path, tensors, &config, Some(card)).expect("save safetensors");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testalloc::peak_live;

    /// A checkpoint whose tensor blob is big enough that holding it twice is
    /// unmistakable in the peak, plus the byte counts to compare against.
    /// Returns `(path, config, tensor_bytes)`.
    fn big_checkpoint(tag: &str) -> (String, Value, usize) {
        let p = std::env::temp_dir()
            .join(format!("brain-ckpt-{}-{}-{}.safetensors", tag, std::process::id(), line!()))
            .to_str()
            .unwrap()
            .to_string();
        let cfg = serde_json::json!({"d_model": 64, "n_layers": 3, "name": "big"});
        let (n, ntensors) = (200_000usize, 8usize);
        let tensors: Vec<(String, Vec<u64>, Vec<f32>)> =
            (0..ntensors).map(|i| (format!("t{i}"), vec![n as u64], vec![i as f32; n])).collect();
        save(&p, cfg.clone(), &tensors);
        (p, cfg, n * ntensors * 4)
    }

    /// `load_host_weights` refuses, with a sentence instead of a panic, a path
    /// that is not a file, a config the caller rejects, a missing tensor and a
    /// tensor of the wrong size, and otherwise hands back config and weights.
    #[test]
    fn load_host_weights_checks_the_tensors_its_config_expects() {
        let p = std::env::temp_dir().join(format!("brain-ckpt-host-{}.safetensors", std::process::id()));
        let p = p.to_str().unwrap().to_string();
        save(&p, serde_json::json!({"n": 3}), &[("w".into(), vec![3], vec![1.0, 2.0, 3.0])]);
        let expect = |n: usize, name: &'static str| {
            move |cfg: &Value| -> Result<(usize, Vec<(String, usize)>), String> {
                let got = cfg["n"].as_u64().ok_or("no n")? as usize;
                Ok((got, vec![(name.to_string(), n)]))
            }
        };

        let (n, w) = load_host_weights(&p, expect(3, "w")).unwrap();
        assert_eq!((n, w["w"].clone()), (3, vec![1.0, 2.0, 3.0]));

        let missing = load_host_weights(&p, expect(3, "v")).err().unwrap();
        assert!(missing.contains("missing tensor v"), "{missing}");
        let wrong = load_host_weights(&p, expect(4, "w")).err().unwrap();
        assert!(wrong.contains("w has 3 elements, expected 4"), "{wrong}");
        let rejected = load_host_weights(&p, |_: &Value| -> Result<((), Vec<(String, usize)>), String> { Err("bad config".into()) });
        assert_eq!(rejected.err().unwrap(), format!("{p}: bad config"));
        let absent = load_host_weights("/nonexistent/brain.safetensors", expect(3, "w")).err().unwrap();
        assert!(absent.contains("not a readable checkpoint file"), "{absent}");
        std::fs::remove_file(&p).ok();
    }

    /// `load` must not hold the raw file bytes AND the decoded tensors at the
    /// same time. The tensors are F32 on disk, so the file is essentially the
    /// tensor blob: a `std::fs::read` + decode holds that blob twice over,
    /// while decoding straight out of a mapping holds it once.
    ///
    /// This is a *heap* measurement ([`crate::testalloc`]), which is what makes
    /// the distinction visible at all - a mapping's pages are not heap, so the
    /// owned-buffer copy is the only thing that can show up twice.
    #[test]
    fn load_does_not_hold_the_file_bytes_and_the_decoded_tensors_at_once() {
        let (p, cfg, tensor_bytes) = big_checkpoint("doubleread");

        let (c, peak) = peak_live(|| load(&p));

        // Still a correct, complete load - the cheaper route must change
        // nothing a caller can observe.
        assert_eq!(c.header["config"], cfg);
        assert_eq!(c.tensors.len(), 8);
        assert_eq!(c.find("t3", "").unwrap(), &vec![3.0f32; 200_000]);

        assert!(
            peak < tensor_bytes * 3 / 2,
            "load peak {peak} is not within ~one copy of the tensor blob ({tensor_bytes}) - the file bytes are being held alongside the decoded tensors"
        );
        std::fs::remove_file(&p).ok();
    }

    /// Reading a checkpoint's config must cost a header parse, not a whole
    /// model. Every call site that only wants `block_size`/`vocab` out of a
    /// multi-GB file rides on this.
    #[test]
    fn read_config_does_not_materialize_the_tensors() {
        let (p, cfg, tensor_bytes) = big_checkpoint("cfgonly");

        let (got, peak) = peak_live(|| read_config(&p));

        assert_eq!(got, cfg, "the config must be the same value the eager load reports");
        assert!(
            peak < tensor_bytes / 50,
            "read_config peak {peak} is not a header-sized read of a {tensor_bytes}-byte blob"
        );
        std::fs::remove_file(&p).ok();
    }

    /// ...and it must agree with what the eager path reports, exactly, for
    /// both a brain-native safetensors checkpoint and a GGUF - the two formats
    /// `weightio::WeightReader` sniffs between.
    #[test]
    fn read_config_agrees_with_the_eager_header_and_reads_gguf_too() {
        let (p, cfg, _) = big_checkpoint("agree");
        assert_eq!(read_config(&p), load(&p).header["config"]);
        assert_eq!(read_config(&p), cfg);
        std::fs::remove_file(&p).ok();

        // A GGUF has no `brain.config`; its KV map is its config, and the same
        // accessor must produce it rather than failing or reporting Null.
        let g = std::env::temp_dir().join(format!("brain-ckpt-agree-{}.gguf", std::process::id()));
        let g = g.to_str().unwrap();
        gguf_write::write(
            g,
            &[("general.architecture".to_string(), gguf::GgufValue::String("toy".to_string()))],
            &[gguf_write::TensorOut { name: "w".to_string(), shape: vec![2], ty: 0, data: vec![0u8; 8] }],
            32,
        )
        .unwrap();
        assert_eq!(read_config(g)["general.architecture"], serde_json::json!("toy"));
        std::fs::remove_file(g).ok();
    }

    #[test]
    fn save_load_roundtrip() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("moe_rs_ckpt_test_{}.bin", std::process::id()));
        let p = path.to_str().unwrap();
        let cfg = serde_json::json!({"d_model": 8, "n_layers": 1});
        let tensors = vec![
            ("a".to_string(), vec![2u64, 2], vec![1.0f32, -2.5, 3.25, 4.0]),
            ("b".to_string(), vec![3u64], vec![0.1f32, 0.2, 0.3]),
        ];
        save(p, cfg, &tensors);
        let c = load(p);
        assert_eq!(c.header["config"]["d_model"].as_u64().unwrap(), 8);
        let map = c.by_role(""); // saved tensors have no role
        assert_eq!(map["a"], vec![1.0, -2.5, 3.25, 4.0]);
        assert_eq!(map["b"], vec![0.1, 0.2, 0.3]);
        assert_eq!(c.find("a", "").unwrap().len(), 4);
        assert!(c.find("a", "init").is_none()); // role filter works
        std::fs::remove_file(p).ok();
    }

    /// `into_by_role` must return exactly what `by_role` would for the same
    /// container and role - the whole point is a cheaper route to the
    /// identical result, never a different one.
    #[test]
    fn into_by_role_matches_by_role_then_consumes_the_container() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("into_by_role_test_{}.bin", std::process::id()));
        let p = path.to_str().unwrap();
        let cfg = serde_json::json!({});
        let tensors = vec![
            ("a".to_string(), vec![2u64, 2], vec![1.0f32, -2.5, 3.25, 4.0]),
            ("b".to_string(), vec![3u64], vec![0.1f32, 0.2, 0.3]),
        ];
        save(p, cfg, &tensors);
        let by_ref = load(p).by_role("");
        let consumed = load(p).into_by_role("");
        assert_eq!(by_ref, consumed);
        assert_eq!(consumed["a"], vec![1.0, -2.5, 3.25, 4.0]);
        assert!(load(p).into_by_role("init").is_empty(), "role filter must still apply");
        std::fs::remove_file(p).ok();
    }

    /// `save_carded` must round-trip the card through `st::read_card` -- the
    /// exact reader `model_dir::discover()` uses to find a servable model --
    /// while `save`'s own plain (uncarded) path must keep reporting `None`,
    /// so switching one family to `save_carded` cannot accidentally make an
    /// untouched family's checkpoints look carded.
    #[test]
    fn save_carded_roundtrips_the_card_plain_save_does_not() {
        let dir = std::env::temp_dir();
        let carded_path = dir.join(format!("checkpoint-carded-test-{}.safetensors", std::process::id()));
        let plain_path = dir.join(format!("checkpoint-plain-test-{}.safetensors", std::process::id()));
        let (cp, pp) = (carded_path.to_str().unwrap(), plain_path.to_str().unwrap());
        let cfg = serde_json::json!({"d_model": 8});
        let tensors = vec![("w".to_string(), vec![2u64], vec![1.0f32, 2.0])];
        let card = st::ModelCard::new("brain/toy", "toy");

        save_carded(cp, cfg.clone(), &tensors, &card);
        let got = st::read_card(cp).unwrap();
        assert_eq!(got, Some(card), "save_carded must round-trip the exact card written");

        save(pp, cfg, &tensors);
        assert_eq!(st::read_card(pp).unwrap(), None, "plain save must stay cardless");

        std::fs::remove_file(cp).ok();
        std::fs::remove_file(pp).ok();
    }
}
