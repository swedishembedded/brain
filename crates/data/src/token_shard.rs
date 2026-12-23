// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for storing pretraining corpora as immutable, verifiable token shards
// that train in bounded memory for its clients. If your team needs expertise in training data pipelines for
// foundation models then you can procure our services by sending an email to info@swedishembedded.com.

//! `brain.token-corpus/v1`: a tokenized pretraining corpus as immutable shards with a document index.
//!
//! ```text
//! CORPUS/manifest.json       the corpus: tokenizer digest, vocabulary, dtype, domains, shard and index digests
//! CORPUS/documents.idx       b"BTOKIX01", u64 LE count, then one 64-byte entry per document
//! CORPUS/shard-NNNNN.tok     b"BTOKSH01", u64 LE token count, then the tokens (u16 or u32, little-endian)
//! ```
//!
//! A document index entry is `id u64 | source sha256 [32] | domain u32 | shard u32 | offset u64 | tokens u64`, all
//! little-endian: the document's ordinal (ids run 0, 1, 2, ... in corpus order), the digest of the source it was
//! encoded from, its domain (an index into the manifest's `domains`), the shard that holds it and its token span there.
//! A document never crosses a shard, and the documents of a shard are laid out one after another from offset 0.
//! Tokens are `u16` when the vocabulary has at most 65 536 ids and `u32` otherwise.
//!
//! A corpus is written once ([`CorpusWriter`], into `<dir>.tmp`, renamed into place on [`CorpusWriter::finish`]) and
//! never changed: its manifest names the sha256 of every file, so the manifest's own digest
//! ([`TokenCorpus::revision`]) is the corpus revision a run records. The bytes depend on the documents, their order
//! and the shard size alone, never on how a document's tokens were handed to the writer.
//!
//! The files are hostile input. [`TokenCorpus::open`] checks the structure (schema, every field, the index against the
//! shards, each file's length) and refuses a corpus encoded by another tokenizer than the one the caller trains with;
//! [`TokenCorpus::verify`] reads every shard once, in bounded chunks, checking its digest and that every token is in
//! the vocabulary. Every refusal names the file and the field. A reader keeps no token cache: it holds the bytes of
//! the one span it is reading ([`TokenCorpus::peak_resident_bytes`]), so a corpus of any length trains in memory
//! bounded by the row, plus the document index (64 bytes a document).

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use checkpoint::pio::PositionedIo;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// The schema `manifest.json` carries.
pub const SCHEMA: &str = "brain.token-corpus/v1";
/// The first bytes of a shard file.
pub const SHARD_MAGIC: &[u8; 8] = b"BTOKSH01";
/// The first bytes of the document index.
pub const INDEX_MAGIC: &[u8; 8] = b"BTOKIX01";
/// Bytes before the payload of a shard file or the index: the magic and a `u64` count.
pub const HEADER_BYTES: u64 = 16;
/// Bytes of one document index entry.
pub const ENTRY_BYTES: u64 = 64;
/// The largest manifest read.
pub const MAX_MANIFEST_BYTES: u64 = 64 << 20;
/// The most documents a corpus indexes: a bound on the index a reader keeps in memory (64 bytes a document).
pub const MAX_DOCUMENTS: u64 = 1 << 26;
/// The most domains a corpus declares, and the longest domain name in bytes.
pub const MAX_DOMAINS: usize = 4096;
pub const MAX_DOMAIN_BYTES: usize = 128;
/// The largest vocabulary a corpus declares.
pub const MAX_VOCAB: u64 = 1 << 31;
/// Bytes one chunk of [`TokenCorpus::verify`] reads.
const VERIFY_CHUNK: usize = 1 << 20;
/// The index file's name inside a corpus directory.
pub const INDEX_FILE: &str = "documents.idx";
/// The manifest's name inside a corpus directory.
pub const MANIFEST_FILE: &str = "manifest.json";

/// The width tokens are stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    U16,
    U32,
}

impl Dtype {
    /// The width a vocabulary of `vocab_size` ids is stored in.
    pub fn for_vocab(vocab_size: u64) -> Dtype {
        if vocab_size <= 1 << 16 {
            Dtype::U16
        } else {
            Dtype::U32
        }
    }

    /// Bytes per token.
    pub fn width(self) -> u64 {
        match self {
            Dtype::U16 => 2,
            Dtype::U32 => 4,
        }
    }
}

/// `manifest.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema: String,
    /// `sha256:<hex>` of the `tokenizer.json` the corpus was encoded with.
    pub tokenizer: String,
    pub vocab_size: u64,
    pub dtype: Dtype,
    pub domains: Vec<String>,
    pub documents: u64,
    pub tokens: u64,
    pub index: FileDigest,
    pub shards: Vec<ShardEntry>,
}

/// A file of the corpus and its sha256.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileDigest {
    pub file: String,
    /// Lowercase hex sha256 of the whole file.
    pub sha256: String,
}

/// One shard: its file, digest, and the documents and tokens it holds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShardEntry {
    pub file: String,
    pub sha256: String,
    pub tokens: u64,
    pub first_document: u64,
    pub documents: u64,
}

/// One document of the corpus, as its index entry declares it, with its span resolved to the corpus-wide token
/// offset (the shards laid end to end).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Document {
    pub id: u64,
    pub source: [u8; 32],
    pub domain: u32,
    pub shard: u32,
    /// The document's first token, counted across the whole corpus.
    pub start: u64,
    pub tokens: u64,
}

impl Document {
    /// One past the document's last token, counted across the whole corpus.
    pub fn end(&self) -> u64 {
        self.start + self.tokens
    }
}

/// The sha256 of a source document's bytes: what its index entry records.
pub fn source_digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn invalid(path: &Path, why: impl std::fmt::Display) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {why}", path.display()))
}

/// A file name the manifest may name: a plain name inside the corpus directory, never a path.
fn plain_file_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 255 && name != "." && name != ".." && !name.contains(['/', '\\', '\0']) && !name.starts_with('.')
}

fn sha256_hex(name: &str, value: &str) -> Result<(), String> {
    if value.len() == 64 && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        Ok(())
    } else {
        Err(format!("{name} is {value:?}, not 64 lowercase hex digits of a sha256"))
    }
}

/// Domains a corpus may declare: 1 to [`MAX_DOMAINS`], each 1 to [`MAX_DOMAIN_BYTES`] bytes without control
/// characters, no two alike.
fn check_domains(domains: &[String]) -> Result<(), String> {
    if domains.is_empty() || domains.len() > MAX_DOMAINS {
        return Err(format!("domains: {} declared; a corpus declares 1 to {MAX_DOMAINS}", domains.len()));
    }
    for (i, d) in domains.iter().enumerate() {
        check_domain_name(d).map_err(|why| format!("domains[{i}] {why}"))?;
        if domains[..i].contains(d) {
            return Err(format!("domains[{i}] {d:?} is declared twice"));
        }
    }
    Ok(())
}

/// A domain name a corpus may declare: 1 to [`MAX_DOMAIN_BYTES`] bytes without control characters.
///
/// # Errors
/// The name, and what it must be.
pub fn check_domain_name(domain: &str) -> Result<(), String> {
    if domain.is_empty() || domain.len() > MAX_DOMAIN_BYTES || domain.chars().any(char::is_control) {
        return Err(format!("{domain:?} must be 1 to {MAX_DOMAIN_BYTES} bytes without control characters"));
    }
    Ok(())
}

/// What a new corpus is: the tokenizer it is encoded with, its vocabulary, its domains and the size a shard is
/// closed at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusSpec {
    /// `sha256:<hex>` of the `tokenizer.json`.
    pub tokenizer: String,
    pub vocab_size: u64,
    pub domains: Vec<String>,
    /// A shard is closed after the first document that brings it to at least this many tokens.
    pub shard_tokens: u64,
}

/// The shard being written.
struct OpenShard {
    file: BufWriter<File>,
    tokens: u64,
    first_document: u64,
    documents: u64,
}

/// The document being written.
struct OpenDocument {
    source: [u8; 32],
    domain: u32,
    offset: u64,
    tokens: u64,
}

/// Streaming writer of a corpus. See the module doc for the layout and its guarantees.
pub struct CorpusWriter {
    dir: PathBuf,
    tmp: PathBuf,
    spec: CorpusSpec,
    dtype: Dtype,
    /// The document index being written; taken by [`Self::finish`].
    index: Option<BufWriter<File>>,
    shards: Vec<ShardEntry>,
    shard: Option<OpenShard>,
    document: Option<OpenDocument>,
    documents: u64,
    tokens: u64,
    finished: bool,
}

/// What [`CorpusWriter::finish`] wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusSummary {
    pub dir: PathBuf,
    /// `sha256:<hex>` of `manifest.json`: the corpus revision.
    pub revision: String,
    pub documents: u64,
    pub tokens: u64,
    pub shards: usize,
}

impl CorpusWriter {
    /// Start a corpus at `dir`, which must not exist yet. Files stream into `<dir>.tmp`; nothing appears at `dir`
    /// until [`Self::finish`].
    pub fn create(dir: &Path, spec: CorpusSpec) -> std::io::Result<CorpusWriter> {
        let refuse = |why: String| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{}: {why}", dir.display()));
        let digest = spec.tokenizer.strip_prefix("sha256:").ok_or_else(|| refuse(format!("tokenizer {:?} is not a sha256:<hex> digest", spec.tokenizer)))?;
        sha256_hex("tokenizer", digest).map_err(refuse)?;
        check_domains(&spec.domains).map_err(refuse)?;
        if spec.vocab_size == 0 || spec.vocab_size > MAX_VOCAB {
            return Err(refuse(format!("vocab_size {} must be 1 to {MAX_VOCAB}", spec.vocab_size)));
        }
        if spec.shard_tokens == 0 {
            return Err(refuse("shard_tokens must be at least 1".to_string()));
        }
        if dir.exists() {
            return Err(refuse("already exists; a corpus is immutable, write a new one".to_string()));
        }
        let mut tmp = dir.as_os_str().to_os_string();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        if tmp.exists() {
            std::fs::remove_dir_all(&tmp)?;
        }
        std::fs::create_dir_all(&tmp)?;
        let mut index = BufWriter::new(File::create(tmp.join(INDEX_FILE))?);
        index.write_all(INDEX_MAGIC)?;
        index.write_all(&0u64.to_le_bytes())?;
        let dtype = Dtype::for_vocab(spec.vocab_size);
        Ok(CorpusWriter { dir: dir.to_path_buf(), tmp, spec, dtype, index: Some(index), shards: Vec::new(), shard: None, document: None, documents: 0, tokens: 0, finished: false })
    }

    /// Open a document from the source whose sha256 is `source`, in `domain` (one of the spec's).
    pub fn begin_document(&mut self, source: [u8; 32], domain: &str) -> std::io::Result<()> {
        if self.document.is_some() {
            return Err(std::io::Error::other("a document is already open; end it first"));
        }
        let domain = self.spec.domains.iter().position(|d| d == domain).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("domain {domain:?} is not one of the corpus's {:?}", self.spec.domains)))?;
        if self.documents >= MAX_DOCUMENTS {
            return Err(std::io::Error::other(format!("a corpus indexes at most {MAX_DOCUMENTS} documents")));
        }
        if self.shard.is_none() {
            let name = format!("shard-{:05}.tok", self.shards.len());
            let mut file = BufWriter::new(File::create(self.tmp.join(&name))?);
            // The count is patched in when the shard closes; the digest is taken then, over the final bytes.
            file.write_all(SHARD_MAGIC)?;
            file.write_all(&0u64.to_le_bytes())?;
            self.shard = Some(OpenShard { file, tokens: 0, first_document: self.documents, documents: 0 });
        }
        let offset = self.shard.as_ref().map_or(0, |s| s.tokens);
        self.document = Some(OpenDocument { source, domain: domain as u32, offset, tokens: 0 });
        Ok(())
    }

    /// Append `tokens` to the open document. Every token must be in the vocabulary.
    pub fn extend(&mut self, tokens: &[u32]) -> std::io::Result<()> {
        let (Some(doc), Some(shard)) = (self.document.as_mut(), self.shard.as_mut()) else {
            return Err(std::io::Error::other("no document is open; begin one first"));
        };
        if let Some(t) = tokens.iter().find(|&&t| u64::from(t) >= self.spec.vocab_size) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("document {}: token {t} is past the vocabulary of {}", self.documents, self.spec.vocab_size)));
        }
        let mut bytes = Vec::with_capacity(tokens.len() * self.dtype.width() as usize);
        for &t in tokens {
            match self.dtype {
                Dtype::U16 => bytes.extend_from_slice(&(t as u16).to_le_bytes()),
                Dtype::U32 => bytes.extend_from_slice(&t.to_le_bytes()),
            }
        }
        shard.file.write_all(&bytes)?;
        shard.tokens += tokens.len() as u64;
        doc.tokens += tokens.len() as u64;
        Ok(())
    }

    /// Close the open document: written to the index, and the shard closed when it reached the spec's size. An empty
    /// document is refused: it has nothing to train.
    pub fn end_document(&mut self) -> std::io::Result<()> {
        let doc = self.document.take().ok_or_else(|| std::io::Error::other("no document is open"))?;
        if doc.tokens == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("document {} holds no tokens", self.documents)));
        }
        let mut entry = [0u8; ENTRY_BYTES as usize];
        entry[0..8].copy_from_slice(&self.documents.to_le_bytes());
        entry[8..40].copy_from_slice(&doc.source);
        entry[40..44].copy_from_slice(&doc.domain.to_le_bytes());
        entry[44..48].copy_from_slice(&(self.shards.len() as u32).to_le_bytes());
        entry[48..56].copy_from_slice(&doc.offset.to_le_bytes());
        entry[56..64].copy_from_slice(&doc.tokens.to_le_bytes());
        self.index.as_mut().expect("the index is open until finish").write_all(&entry)?;
        self.documents += 1;
        self.tokens += doc.tokens;
        let shard = self.shard.as_mut().expect("an open document has a shard");
        shard.documents += 1;
        if shard.tokens >= self.spec.shard_tokens {
            self.close_shard()?;
        }
        Ok(())
    }

    /// One whole document.
    pub fn push_document(&mut self, source: [u8; 32], domain: &str, tokens: &[u32]) -> std::io::Result<()> {
        self.begin_document(source, domain)?;
        self.extend(tokens)?;
        self.end_document()
    }

    fn close_shard(&mut self) -> std::io::Result<()> {
        let Some(shard) = self.shard.take() else { return Ok(()) };
        let name = format!("shard-{:05}.tok", self.shards.len());
        let path = self.tmp.join(&name);
        let mut file = shard.file.into_inner().map_err(|e| e.into_error())?;
        file.seek(SeekFrom::Start(8))?;
        file.write_all(&shard.tokens.to_le_bytes())?;
        file.sync_all()?;
        drop(file);
        let sha256 = file_sha256(&path)?;
        self.shards.push(ShardEntry { file: name, sha256, tokens: shard.tokens, first_document: shard.first_document, documents: shard.documents });
        Ok(())
    }

    /// Close the last shard, write the manifest and move the corpus into place. A corpus of no documents is refused.
    pub fn finish(mut self) -> std::io::Result<CorpusSummary> {
        if self.document.is_some() {
            return Err(std::io::Error::other("a document is still open; end it before finishing the corpus"));
        }
        if self.documents == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{}: a corpus holds at least one document", self.dir.display())));
        }
        self.close_shard()?;
        let index_path = self.tmp.join(INDEX_FILE);
        let mut index = self.index.take().expect("the index is open until finish").into_inner().map_err(|e| e.into_error())?;
        index.seek(SeekFrom::Start(8))?;
        index.write_all(&self.documents.to_le_bytes())?;
        index.sync_all()?;
        drop(index);
        let manifest = Manifest {
            schema: SCHEMA.to_string(),
            tokenizer: self.spec.tokenizer.clone(),
            vocab_size: self.spec.vocab_size,
            dtype: self.dtype,
            domains: self.spec.domains.clone(),
            documents: self.documents,
            tokens: self.tokens,
            index: FileDigest { file: INDEX_FILE.to_string(), sha256: file_sha256(&index_path)? },
            shards: std::mem::take(&mut self.shards),
        };
        let bytes = serde_json::to_vec_pretty(&manifest).map_err(std::io::Error::other)?;
        std::fs::write(self.tmp.join(MANIFEST_FILE), &bytes)?;
        std::fs::rename(&self.tmp, &self.dir)?;
        self.finished = true;
        Ok(CorpusSummary { dir: self.dir.clone(), revision: format!("sha256:{}", hex::encode(Sha256::digest(&bytes))), documents: manifest.documents, tokens: manifest.tokens, shards: manifest.shards.len() })
    }
}

impl Drop for CorpusWriter {
    fn drop(&mut self) {
        if !self.finished {
            let _ = std::fs::remove_dir_all(&self.tmp);
        }
    }
}

/// Lowercase hex sha256 of the file at `path`, read in bounded chunks.
fn file_sha256(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; VERIFY_CHUNK];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// An opened shard file: lazily opened on its first read.
struct ShardFile {
    path: PathBuf,
    /// The shard's first token, counted across the corpus.
    base: u64,
    tokens: u64,
    file: OnceLock<File>,
}

/// An opened corpus: its manifest and document index, reading token spans from the shards on demand. See the module
/// doc.
pub struct TokenCorpus {
    dir: PathBuf,
    manifest: Manifest,
    revision: String,
    documents: Vec<Document>,
    shards: Vec<ShardFile>,
    /// The largest number of token bytes one read held, and the bytes asked of the file system in all.
    peak_resident: AtomicU64,
    requested: AtomicU64,
}

impl std::fmt::Debug for TokenCorpus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TokenCorpus({}, {} documents, {} tokens)", self.dir.display(), self.manifest.documents, self.manifest.tokens)
    }
}

impl TokenCorpus {
    /// Open the corpus at `dir`, encoded with the tokenizer whose `tokenizer.json` has the digest `tokenizer`
    /// (`sha256:<hex>`): the structure is checked in full (see the module doc) and a corpus of another tokenizer is
    /// refused. The shards' contents are checked by [`Self::verify`].
    pub fn open(dir: &Path, tokenizer: &str) -> std::io::Result<TokenCorpus> {
        let manifest_path = dir.join(MANIFEST_FILE);
        let file = File::open(&manifest_path).map_err(|e| invalid(&manifest_path, e))?;
        let len = file.metadata()?.len();
        if len > MAX_MANIFEST_BYTES {
            return Err(invalid(&manifest_path, format!("{len} bytes; a manifest is at most {MAX_MANIFEST_BYTES}")));
        }
        let mut bytes = Vec::with_capacity(len as usize);
        file.take(MAX_MANIFEST_BYTES).read_to_end(&mut bytes)?;
        let manifest: Manifest = serde_json::from_slice(&bytes).map_err(|e| invalid(&manifest_path, e))?;
        let revision = format!("sha256:{}", hex::encode(Sha256::digest(&bytes)));
        check_manifest(&manifest).map_err(|why| invalid(&manifest_path, why))?;
        if manifest.tokenizer != tokenizer {
            return Err(invalid(&manifest_path, format!("tokenizer {} is not the tokenizer this run encodes with ({tokenizer}); a corpus is read only by the tokenizer that wrote it", manifest.tokenizer)));
        }
        let documents = read_index(dir, &manifest)?;
        let mut shards = Vec::with_capacity(manifest.shards.len());
        let mut base = 0u64;
        for (i, s) in manifest.shards.iter().enumerate() {
            let path = dir.join(&s.file);
            let mut file = File::open(&path).map_err(|e| invalid(&path, format!("shards[{i}]: {e}")))?;
            let want = HEADER_BYTES + s.tokens * manifest.dtype.width();
            let got = file.metadata()?.len();
            if got != want {
                return Err(invalid(&path, format!("shards[{i}] is {got} bytes; {} tokens of {:?} need {want} (truncated or corrupt)", s.tokens, manifest.dtype)));
            }
            let mut header = [0u8; HEADER_BYTES as usize];
            file.read_exact(&mut header)?;
            if &header[..8] != SHARD_MAGIC {
                return Err(invalid(&path, format!("shards[{i}] does not start with {SHARD_MAGIC:?}")));
            }
            let count = u64::from_le_bytes(header[8..16].try_into().expect("8 bytes"));
            if count != s.tokens {
                return Err(invalid(&path, format!("shards[{i}] header counts {count} tokens and the manifest {}", s.tokens)));
            }
            shards.push(ShardFile { path, base, tokens: s.tokens, file: OnceLock::new() });
            base += s.tokens;
        }
        let documents = documents.into_iter().map(|(d, offset)| Document { start: shards[d.shard as usize].base + offset, ..d }).collect();
        Ok(TokenCorpus { dir: dir.to_path_buf(), manifest, revision, documents, shards, peak_resident: AtomicU64::new(0), requested: AtomicU64::new(0) })
    }

    /// Read every shard once, in bounded chunks: its sha256 must be the manifest's and every token must be in the
    /// vocabulary. The index's digest is checked by [`Self::open`].
    pub fn verify(&self) -> std::io::Result<()> {
        let width = self.manifest.dtype.width() as usize;
        for (i, (entry, shard)) in self.manifest.shards.iter().zip(&self.shards).enumerate() {
            let mut file = File::open(&shard.path)?;
            let mut hasher = Sha256::new();
            let mut header = [0u8; HEADER_BYTES as usize];
            file.read_exact(&mut header)?;
            hasher.update(header);
            let mut buf = vec![0u8; VERIFY_CHUNK - VERIFY_CHUNK % width];
            let mut at = 0u64;
            loop {
                let n = read_full(&mut file, &mut buf)?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                for (k, t) in decode(&buf[..n - n % width], self.manifest.dtype).into_iter().enumerate() {
                    if u64::from(t) >= self.manifest.vocab_size {
                        return Err(invalid(&shard.path, format!("shards[{i}] token {} is {t}, past the vocabulary of {}", at + k as u64, self.manifest.vocab_size)));
                    }
                }
                at += (n / width) as u64;
            }
            let digest = hex::encode(hasher.finalize());
            if digest != entry.sha256 {
                return Err(invalid(&shard.path, format!("shards[{i}] has sha256 {digest} and the manifest names {} (corrupt)", entry.sha256)));
            }
        }
        Ok(())
    }

    /// The corpus directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// `sha256:<hex>` of `manifest.json`, which names every file's digest: the corpus revision.
    pub fn revision(&self) -> &str {
        &self.revision
    }

    /// Every document, in corpus order.
    pub fn documents(&self) -> &[Document] {
        &self.documents
    }

    /// Tokens across every shard.
    pub fn tokens(&self) -> u64 {
        self.manifest.tokens
    }

    /// The tokens `range` (counted across the corpus, the shards laid end to end), read from the shards that hold
    /// them. Out of range is refused.
    pub fn read(&self, range: std::ops::Range<u64>) -> std::io::Result<Vec<u32>> {
        if range.start > range.end || range.end > self.manifest.tokens {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{}: tokens {range:?} are not inside the corpus's {}", self.dir.display(), self.manifest.tokens)));
        }
        let width = self.manifest.dtype.width();
        let mut out = Vec::with_capacity((range.end - range.start) as usize);
        let first = self.shards.partition_point(|s| s.base + s.tokens <= range.start);
        for shard in &self.shards[first..] {
            if shard.base >= range.end {
                break;
            }
            let (a, e) = (range.start.max(shard.base) - shard.base, range.end.min(shard.base + shard.tokens) - shard.base);
            let file = match shard.file.get() {
                Some(f) => f,
                None => {
                    let opened = File::open(&shard.path)?;
                    shard.file.get_or_init(|| opened)
                }
            };
            let mut bytes = vec![0u8; ((e - a) * width) as usize];
            self.peak_resident.fetch_max(bytes.len() as u64, Ordering::Relaxed);
            file.read_exact_at(&mut bytes, HEADER_BYTES + a * width).map_err(|e| invalid(&shard.path, e))?;
            self.requested.fetch_add(bytes.len() as u64, Ordering::Relaxed);
            out.extend(decode(&bytes, self.manifest.dtype));
        }
        Ok(out)
    }

    /// The most token bytes one read has held at once: the reader's whole resident token memory, since it caches
    /// nothing between reads.
    pub fn peak_resident_bytes(&self) -> u64 {
        self.peak_resident.load(Ordering::Relaxed)
    }

    /// Token bytes read from the shards so far.
    pub fn requested_bytes(&self) -> u64 {
        self.requested.load(Ordering::Relaxed)
    }
}

/// Read until `buf` is full or the file ends: the bytes read.
fn read_full(file: &mut File, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut got = 0;
    while got < buf.len() {
        match file.read(&mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(got)
}

fn decode(bytes: &[u8], dtype: Dtype) -> Vec<u32> {
    match dtype {
        Dtype::U16 => bytes.as_chunks::<2>().0.iter().map(|&b| u32::from(u16::from_le_bytes(b))).collect(),
        Dtype::U32 => bytes.as_chunks::<4>().0.iter().map(|&b| u32::from_le_bytes(b)).collect(),
    }
}

/// The manifest's fields, each against the others.
fn check_manifest(m: &Manifest) -> Result<(), String> {
    if m.schema != SCHEMA {
        return Err(format!("schema is {:?}; this reader reads {SCHEMA:?}", m.schema));
    }
    let digest = m.tokenizer.strip_prefix("sha256:").ok_or_else(|| format!("tokenizer {:?} is not a sha256:<hex> digest", m.tokenizer))?;
    sha256_hex("tokenizer", digest)?;
    if m.vocab_size == 0 || m.vocab_size > MAX_VOCAB {
        return Err(format!("vocab_size {} must be 1 to {MAX_VOCAB}", m.vocab_size));
    }
    if m.dtype != Dtype::for_vocab(m.vocab_size) {
        return Err(format!("dtype {:?} is not the width of a vocabulary of {} ({:?})", m.dtype, m.vocab_size, Dtype::for_vocab(m.vocab_size)));
    }
    check_domains(&m.domains)?;
    if m.documents == 0 || m.documents > MAX_DOCUMENTS {
        return Err(format!("documents {} must be 1 to {MAX_DOCUMENTS}", m.documents));
    }
    if m.index.file != INDEX_FILE {
        return Err(format!("index.file is {:?}; the index is {INDEX_FILE:?}", m.index.file));
    }
    sha256_hex("index.sha256", &m.index.sha256)?;
    if m.shards.is_empty() {
        return Err("shards: a corpus holds at least one shard".to_string());
    }
    let (mut documents, mut tokens) = (0u64, 0u64);
    for (i, s) in m.shards.iter().enumerate() {
        if !plain_file_name(&s.file) || s.file == INDEX_FILE || s.file == MANIFEST_FILE {
            return Err(format!("shards[{i}].file {:?} is not a plain file name inside the corpus", s.file));
        }
        if m.shards[..i].iter().any(|o| o.file == s.file) {
            return Err(format!("shards[{i}].file {:?} is named twice", s.file));
        }
        sha256_hex(&format!("shards[{i}].sha256"), &s.sha256)?;
        if s.documents == 0 || s.tokens < s.documents {
            return Err(format!("shards[{i}] holds {} documents of {} tokens; a shard holds at least one document of at least one token each", s.documents, s.tokens));
        }
        if s.first_document != documents {
            return Err(format!("shards[{i}].first_document is {}; the shards before it hold {documents}", s.first_document));
        }
        documents += s.documents;
        tokens = tokens.checked_add(s.tokens).ok_or_else(|| format!("shards[{i}]: the token count overflows"))?;
    }
    if documents != m.documents {
        return Err(format!("documents is {} and the shards hold {documents}", m.documents));
    }
    if tokens != m.tokens {
        return Err(format!("tokens is {} and the shards hold {tokens}", m.tokens));
    }
    Ok(())
}

/// The index entries, each with its offset inside its shard, checked against the manifest.
fn read_index(dir: &Path, m: &Manifest) -> std::io::Result<Vec<(Document, u64)>> {
    let path = dir.join(INDEX_FILE);
    let mut file = File::open(&path).map_err(|e| invalid(&path, e))?;
    let want = HEADER_BYTES + m.documents * ENTRY_BYTES;
    let got = file.metadata()?.len();
    if got != want {
        return Err(invalid(&path, format!("{got} bytes; {} documents need {want} (truncated or corrupt)", m.documents)));
    }
    let mut bytes = Vec::with_capacity(want as usize);
    file.read_to_end(&mut bytes)?;
    let digest = hex::encode(Sha256::digest(&bytes));
    if digest != m.index.sha256 {
        return Err(invalid(&path, format!("sha256 {digest} is not the manifest's index.sha256 {} (corrupt)", m.index.sha256)));
    }
    if &bytes[..8] != INDEX_MAGIC {
        return Err(invalid(&path, format!("does not start with {INDEX_MAGIC:?}")));
    }
    let count = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
    if count != m.documents {
        return Err(invalid(&path, format!("header counts {count} documents and the manifest {}", m.documents)));
    }
    let u64_at = |e: &[u8], at: usize| u64::from_le_bytes(e[at..at + 8].try_into().expect("8 bytes"));
    let u32_at = |e: &[u8], at: usize| u32::from_le_bytes(e[at..at + 4].try_into().expect("4 bytes"));
    let mut out = Vec::with_capacity(m.documents as usize);
    let (mut shard, mut offset) = (0usize, 0u64);
    for (n, e) in bytes[HEADER_BYTES as usize..].as_chunks::<{ ENTRY_BYTES as usize }>().0.iter().enumerate() {
        let n = n as u64;
        let (id, domain, shard_of, at, tokens) = (u64_at(e, 0), u32_at(e, 40), u32_at(e, 44), u64_at(e, 48), u64_at(e, 56));
        let entry = |why: String| invalid(&path, format!("document {n}: {why}"));
        if id != n {
            return Err(entry(format!("id is {id}; ids run in corpus order from 0")));
        }
        if domain as usize >= m.domains.len() {
            return Err(entry(format!("domain is {domain}; the corpus declares {}", m.domains.len())));
        }
        while shard < m.shards.len() && n >= m.shards[shard].first_document + m.shards[shard].documents {
            if offset != m.shards[shard].tokens {
                return Err(invalid(&path, format!("the documents of shards[{shard}] span {offset} tokens and the shard holds {}", m.shards[shard].tokens)));
            }
            shard += 1;
            offset = 0;
        }
        if shard_of as usize != shard {
            return Err(entry(format!("shard is {shard_of}; the manifest places it in shards[{shard}]")));
        }
        if at != offset || tokens == 0 {
            return Err(entry(format!("span is {at}+{tokens}; it must start where the previous document ended ({offset}) and hold at least one token")));
        }
        offset = offset.checked_add(tokens).ok_or_else(|| entry("the span overflows".to_string()))?;
        if offset > m.shards[shard].tokens {
            return Err(entry(format!("ends at token {offset} of shards[{shard}], which holds {}", m.shards[shard].tokens)));
        }
        out.push((Document { id, source: e[8..40].try_into().expect("32 bytes"), domain, shard: shard_of, start: 0, tokens }, at));
    }
    if offset != m.shards[shard].tokens {
        return Err(invalid(&path, format!("the documents of shards[{shard}] span {offset} tokens and the shard holds {}", m.shards[shard].tokens)));
    }
    Ok(out)
}

/// The schema of a prepared dataset's reference to a corpus ([`write_split_corpus`]).
pub const CORPUS_REF_SCHEMA: &str = "brain.prepared-corpus/v1";

/// `<split>.corpus.json` in a prepared dataset directory: the split is the corpus at `dir`, pinned to its revision and
/// tokenizer, instead of a `<split>.u32.bin` token stream.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorpusRef {
    pub schema: String,
    pub dir: PathBuf,
    pub revision: String,
    pub tokenizer: String,
}

/// Where a prepared dataset's reference to the corpus of `split` lives.
pub fn split_corpus_path(dir: &Path, split: &str) -> PathBuf {
    dir.join(format!("{split}.corpus.json"))
}

/// Make the corpus `corpus` the `split` of the prepared dataset at `dir`.
pub fn write_split_corpus(dir: &Path, split: &str, corpus: &TokenCorpus) -> std::io::Result<()> {
    let at = std::fs::canonicalize(corpus.dir())?;
    let reference = CorpusRef { schema: CORPUS_REF_SCHEMA.to_string(), dir: at, revision: corpus.revision().to_string(), tokenizer: corpus.manifest().tokenizer.clone() };
    std::fs::write(split_corpus_path(dir, split), serde_json::to_vec_pretty(&reference).map_err(std::io::Error::other)?)
}

/// The corpus a prepared dataset's `split` refers to, opened ([`TokenCorpus::open`]) and checked to be the revision
/// the reference pins: `None` when the split is not a corpus.
pub fn open_split_corpus(dir: &Path, split: &str) -> std::io::Result<Option<TokenCorpus>> {
    let path = split_corpus_path(dir, split);
    if !path.exists() {
        return Ok(None);
    }
    let file = File::open(&path).map_err(|e| invalid(&path, e))?;
    let mut bytes = Vec::new();
    file.take(MAX_MANIFEST_BYTES).read_to_end(&mut bytes)?;
    let reference: CorpusRef = serde_json::from_slice(&bytes).map_err(|e| invalid(&path, e))?;
    if reference.schema != CORPUS_REF_SCHEMA {
        return Err(invalid(&path, format!("schema is {:?}; this reader reads {CORPUS_REF_SCHEMA:?}", reference.schema)));
    }
    let corpus = TokenCorpus::open(&reference.dir, &reference.tokenizer)?;
    if corpus.revision() != reference.revision {
        return Err(invalid(&path, format!("revision {} is pinned and the corpus at {} is {}", reference.revision, reference.dir.display(), corpus.revision())));
    }
    Ok(Some(corpus))
}
