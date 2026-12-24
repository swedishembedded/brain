// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model distribution for training and serving
// clusters for its clients. If your team needs expertise in getting large
// checkpoints onto many nodes quickly and verifiably, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Node-local staging of model-store entries.
//!
//! On a cluster every rank reading a 50 GB base from the shared filesystem at
//! once is slow, and every node has fast local disk. [`stage`] copies the
//! store entry (`<vendor>/<repo>`) a path lies in to a local directory once
//! per node and answers the same path inside the copy: the first process on a
//! node takes the entry's lock and copies, every other process on the node
//! blocks on the lock and then finds the copy complete.
//!
//! Every file is checked as it is copied: its SHA-256 is computed from the
//! bytes written and compared with the source's digest (the store's validated
//! sidecar when there is one, otherwise the source read again), and a mismatch
//! fails the stage and leaves nothing behind. The copy is built in a private
//! temporary directory and renamed into place only once complete, so a crash
//! leaves either the old state or a whole copy, never a partial one.
//!
//! A copy is the store entry it was made from, not a model of its own: its
//! marker records that entry, and [`staged_entry`] answers it for any path
//! inside the copy, so a reader that also finds the entry in the store (a
//! server's model scan) reads it from the copy instead of serving it twice.
//!
//! **Reuse.** The marker is a manifest: the entry and every file's length and
//! SHA-256 as staged. A later stage reuses a copy only when the store still
//! holds those digests (a changed entry is staged again) and the copy's bytes,
//! hashed again, are what was staged. A copy whose bytes differ (a file
//! altered, missing or added on the node's disk) is refused by name and
//! removed, never read; the next stage copies the store afresh. A marker
//! without a manifest (written before it was kept) is never trusted: the entry
//! is staged again. Verifying a reused copy reads it once from local disk,
//! which is what a node-local copy is for; it never reads the shared store
//! beyond its digest sidecars.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

use sha2::{Digest as _, Sha256};

/// The marker a complete staged copy carries: its [`Manifest`] (or, from a stager before it, the bare path of the
/// store entry the copy was made from).
const COMPLETE: &str = ".staged";

/// What a staged copy holds: the store entry it was made from and every file's length and digest as staged.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    source: String,
    files: Vec<StagedFile>,
}

/// One file of a [`Manifest`], relative to the copy.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct StagedFile {
    path: String,
    bytes: u64,
    sha256: String,
}

/// The source a marker's text names: a manifest's, or a bare path (a copy staged before manifests were kept).
fn marker_source(marker: &str) -> Option<String> {
    match serde_json::from_str::<Manifest>(marker) {
        Ok(manifest) => Some(manifest.source),
        Err(_) if !marker.is_empty() && !marker.starts_with('{') => Some(marker.to_string()),
        Err(_) => None,
    }
}

/// A node-local copy of a store entry, and the entry it copies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedEntry {
    /// The copy's `<vendor>/<repo>` directory.
    pub copy: PathBuf,
    /// The store entry's directory the copy was made from, as it was named when staging.
    pub source: PathBuf,
}

/// The staged copy `path` lies in, and the store entry it copies; `None` for a path in no complete staged copy.
pub fn staged_entry(path: &Path) -> Option<StagedEntry> {
    path.ancestors().find_map(|dir| {
        let source = marker_source(&fs::read_to_string(dir.join(COMPLETE)).ok()?)?;
        Some(StagedEntry { copy: dir.to_path_buf(), source: PathBuf::from(source) })
    })
}

/// What `dest` holds of `source`.
#[derive(Debug)]
enum Copy {
    /// A complete copy whose bytes verify against its manifest, of what the store still holds: reuse it.
    Verified,
    /// No copy of `source` to reuse: none, one of another entry, one without a manifest, or one of what the store no
    /// longer holds. Stage it (again).
    Absent,
    /// A copy whose bytes are not what it staged: the reason, naming the file.
    Corrupted(String),
}

/// Whether `dest` holds a verified copy of `source` (see the module documentation).
fn examine(dest: &Path, source: &Path) -> io::Result<Copy> {
    let Ok(marker) = fs::read_to_string(dest.join(COMPLETE)) else { return Ok(Copy::Absent) };
    let Ok(manifest) = serde_json::from_str::<Manifest>(&marker) else { return Ok(Copy::Absent) };
    if manifest.source != source.to_string_lossy() {
        return Ok(Copy::Absent);
    }
    // The store first: a copy of an entry that changed since is stale, not corrupted.
    for file in &manifest.files {
        let in_store = source.join(&file.path);
        let current = if is_sidecar(&in_store) { hash_file(&in_store) } else { crate::fetch::file_digest_sidecar(&in_store) };
        if current.ok().as_deref() != Some(file.sha256.as_str()) {
            return Ok(Copy::Absent);
        }
    }
    let mut held = Vec::new();
    files(dest, Path::new(""), &mut held)?;
    let staged: std::collections::BTreeSet<&str> = manifest.files.iter().map(|f| f.path.as_str()).collect();
    if let Some(extra) = held.iter().map(|p| p.to_string_lossy().into_owned()).find(|p| p != COMPLETE && !staged.contains(p.as_str())) {
        return Ok(Copy::Corrupted(format!("{extra} was not staged")));
    }
    for file in &manifest.files {
        let path = dest.join(&file.path);
        let Ok(meta) = fs::metadata(&path) else { return Ok(Copy::Corrupted(format!("{} is missing", file.path))) };
        if meta.len() != file.bytes {
            return Ok(Copy::Corrupted(format!("{} holds {} bytes, staged as {}", file.path, meta.len(), file.bytes)));
        }
        let got = hash_file(&path)?;
        if got != file.sha256 {
            return Ok(Copy::Corrupted(format!("{} holds {got}, staged as {}", file.path, file.sha256)));
        }
    }
    Ok(Copy::Verified)
}

/// Whether `path` is a digest sidecar of the store (it is copied, and has no sidecar of its own to check against).
fn is_sidecar(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "sha256")
}

/// The SHA-256 of a file's bytes, as the store names digests.
fn hash_file(path: &Path) -> io::Result<String> {
    let mut from = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 8 << 20];
    loop {
        match from.read(&mut buffer) {
            Ok(0) => break,
            Ok(n) => hasher.update(&buffer[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(format!("sha256:{}", crate::fetch::hex_lower(&hasher.finalize())))
}

/// How many files are copied at once: enough to keep a parallel filesystem and a local NVMe busy.
const PARALLEL_FILES: usize = 8;

/// `path` inside a node-local copy of its store entry, staging the entry under `local` first when this node has none
/// yet. A path that is not inside a `<vendor>/<repo>` entry of `store_root` is answered unchanged.
pub fn stage(store_root: &Path, path: &Path, local: &Path) -> io::Result<PathBuf> {
    let Ok(rel) = path.strip_prefix(store_root) else { return Ok(path.to_path_buf()) };
    let parts: Vec<&std::ffi::OsStr> = rel.components().filter_map(|c| if let Component::Normal(p) = c { Some(p) } else { None }).collect();
    if parts.len() < 2 || rel.components().any(|c| !matches!(c, Component::Normal(_))) {
        return Ok(path.to_path_buf());
    }
    let entry = Path::new(parts[0]).join(parts[1]);
    let staged = stage_entry(&store_root.join(&entry), &local.join(&entry))?;
    Ok(staged.join(rel.strip_prefix(&entry).expect("the entry is a prefix of the path")))
}

/// Copy the directory `source` to `dest` once (see the module documentation); answers `dest`.
fn stage_entry(source: &Path, dest: &Path) -> io::Result<PathBuf> {
    // Verified without the lock (it only reads); a corrupted copy is removed under it.
    if matches!(examine(dest, source)?, Copy::Verified) {
        return Ok(dest.to_path_buf());
    }
    let parent = dest.parent().ok_or_else(|| io::Error::other(format!("{} has no parent", dest.display())))?;
    fs::create_dir_all(parent)?;
    let name = dest.file_name().ok_or_else(|| io::Error::other(format!("{} has no name", dest.display())))?.to_string_lossy().into_owned();
    let lock = File::create(parent.join(format!(".{name}.lock")))?;
    // Every other process staging this entry on this node waits here, then finds the copy complete.
    lock.lock()?;
    match examine(dest, source)? {
        Copy::Verified => return Ok(dest.to_path_buf()),
        Copy::Corrupted(why) => {
            fs::remove_dir_all(dest)?;
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("the staged copy {} is corrupted: {why}; it was removed, and staging again copies the store", dest.display())));
        }
        Copy::Absent => {}
    }
    let temp = parent.join(format!(".{name}.staging-{}", std::process::id()));
    let _ = fs::remove_dir_all(&temp);
    let copied = copy_tree(source, &temp).and_then(|files| {
        let manifest = Manifest { source: source.to_string_lossy().into_owned(), files };
        let mut marker = File::create(temp.join(COMPLETE))?;
        marker.write_all(&serde_json::to_vec(&manifest).map_err(io::Error::other)?)?;
        marker.sync_all()?;
        // A copy a crashed stager left complete but unrenamed is replaced, never merged.
        let _ = fs::remove_dir_all(dest);
        fs::rename(&temp, dest)
    });
    if copied.is_err() {
        let _ = fs::remove_dir_all(&temp);
    }
    copied.map(|()| dest.to_path_buf())
}

/// Every regular file under `source` (recursively), relative to it.
fn files(source: &Path, rel: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(source.join(rel))? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let path = rel.join(entry.file_name());
        // A symlink inside a store entry points at the same bytes; copy what it names.
        if kind.is_dir() || (kind.is_symlink() && fs::metadata(entry.path())?.is_dir()) {
            files(source, &path, out)?;
        } else {
            out.push(path);
        }
    }
    Ok(())
}

/// Copy every file of `source` to `dest`, verified; answers each file as staged, in path order.
fn copy_tree(source: &Path, dest: &Path) -> io::Result<Vec<StagedFile>> {
    let mut all = Vec::new();
    files(source, Path::new(""), &mut all)?;
    // The largest first, so the parallel copies finish together.
    all.sort_by_key(|p| std::cmp::Reverse(fs::metadata(source.join(p)).map(|m| m.len()).unwrap_or(0)));
    for dir in all.iter().filter_map(|p| p.parent()) {
        fs::create_dir_all(dest.join(dir))?;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut staged: Vec<StagedFile> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..PARALLEL_FILES.min(all.len().max(1)))
            .map(|_| {
                scope.spawn(|| -> io::Result<Vec<StagedFile>> {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(rel) = all.get(i) else { return Ok(done) };
                        let path = rel.to_str().ok_or_else(|| io::Error::other(format!("{}: not a UTF-8 path", rel.display())))?.to_string();
                        let (bytes, sha256) = copy_verified(&source.join(rel), &dest.join(rel))?;
                        done.push(StagedFile { path, bytes, sha256 });
                    }
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap_or_else(|_| Err(io::Error::other("a staging thread panicked")))).collect::<io::Result<Vec<Vec<_>>>>()
    })?
    .into_iter()
    .flatten()
    .collect();
    staged.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(staged)
}

/// Copy one file, hashing what is written, and refuse it unless the digest is the source's; answers the length and
/// digest written.
fn copy_verified(source: &Path, dest: &Path) -> io::Result<(u64, String)> {
    let expected = if is_sidecar(source) { None } else { Some(crate::fetch::file_digest_sidecar(source)?) };
    let mut from = File::open(source)?;
    let mut to = File::create(dest)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 8 << 20];
    let mut written = 0u64;
    loop {
        let n = match from.read(&mut buffer) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        hasher.update(&buffer[..n]);
        to.write_all(&buffer[..n])?;
        written += n as u64;
    }
    to.sync_all()?;
    let got = format!("sha256:{}", crate::fetch::hex_lower(&hasher.finalize()));
    match expected {
        Some(expected) if expected != got => Err(io::Error::new(io::ErrorKind::InvalidData, format!("{}: copied {got}, the store holds {expected}", source.display()))),
        _ => Ok((written, got)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree(root: &Path) {
        let repo = root.join("acme/model");
        fs::create_dir_all(repo.join("sub")).unwrap();
        fs::write(repo.join("config.json"), b"{\"x\":1}").unwrap();
        fs::write(repo.join("weights.safetensors"), vec![7u8; 3 << 20]).unwrap();
        fs::write(repo.join("sub/tokenizer.json"), b"{}").unwrap();
    }

    #[test]
    fn concurrent_ranks_stage_one_verified_copy_and_read_from_it() {
        let dir = brain_testutil::Scratch::dir("stage-concurrent");
        let (store, local) = (dir.path().join("store"), dir.path().join("local"));
        tree(&store);
        let wanted = store.join("acme/model/sub/tokenizer.json");
        let got: Vec<PathBuf> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..4).map(|_| s.spawn(|| stage(&store, &wanted, &local).unwrap())).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for path in &got {
            assert_eq!(path, &local.join("acme/model/sub/tokenizer.json"));
        }
        assert_eq!(fs::read(local.join("acme/model/weights.safetensors")).unwrap(), vec![7u8; 3 << 20]);
        // The copy answers which store entry it is, from any path inside it.
        let entry = StagedEntry { copy: local.join("acme/model"), source: store.join("acme/model") };
        assert_eq!(staged_entry(&got[0]), Some(entry));
        assert_eq!(staged_entry(&wanted), None, "the store entry is no copy");
        // Nothing of a staging attempt is left beside the copy.
        let leftovers: Vec<_> = fs::read_dir(local.join("acme")).unwrap().filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.contains("staging")).collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
    }

    /// Spec (B-033): a staged copy whose every file still verifies against the digests it was staged with, and whose
    /// store entry still holds those digests, is reused as it is (nothing is copied again); a copy whose store entry
    /// changed since is staged again; a copy left by a stager that recorded no digests is never trusted.
    #[test]
    fn a_verified_copy_is_reused_and_a_stale_one_staged_again() {
        use std::os::unix::fs::MetadataExt;
        let dir = brain_testutil::Scratch::dir("stage-reuse");
        let (store, local) = (dir.path().join("store"), dir.path().join("local"));
        tree(&store);
        let wanted = store.join("acme/model/config.json");
        let copy = stage(&store, &wanted, &local).unwrap();
        let ino = |p: &Path| fs::metadata(p).unwrap().ino();
        let weights = local.join("acme/model/weights.safetensors");
        let first = ino(&weights);
        assert_eq!(stage(&store, &wanted, &local).unwrap(), copy);
        assert_eq!(ino(&weights), first, "a verified copy is reused, not copied again");

        fs::write(store.join("acme/model/config.json"), b"{\"x\":2}").unwrap();
        assert_eq!(stage(&store, &wanted, &local).unwrap(), copy);
        assert_eq!(fs::read(&copy).unwrap(), b"{\"x\":2}", "a copy of what the store no longer holds is staged again");

        // A marker naming only the source (no digests) is no verified copy: it is replaced by one.
        fs::write(local.join("acme/model").join(COMPLETE), store.join("acme/model").to_string_lossy().as_bytes()).unwrap();
        let before = ino(&weights);
        stage(&store, &wanted, &local).unwrap();
        assert_ne!(ino(&weights), before, "an unverifiable copy is staged again");
        assert_eq!(staged_entry(&copy).map(|e| e.source), Some(store.join("acme/model")), "the manifest still names the entry");
    }

    /// Spec (B-033): a staged copy whose bytes no longer match the digests it was staged with (a file altered, lost or
    /// added on the node's disk) is refused by name and removed, never read; the next stage copies the store afresh.
    #[test]
    fn a_corrupted_copy_is_refused_and_removed() {
        let dir = brain_testutil::Scratch::dir("stage-corrupt");
        let (store, local) = (dir.path().join("store"), dir.path().join("local"));
        tree(&store);
        let wanted = store.join("acme/model/config.json");
        type Corruption = (&'static str, fn(&Path));
        let corruptions: [Corruption; 3] = [
            ("weights.safetensors", |copy| {
                let mut bytes = fs::read(copy.join("weights.safetensors")).unwrap();
                bytes[12345] ^= 1;
                fs::write(copy.join("weights.safetensors"), bytes).unwrap();
            }),
            ("sub/tokenizer.json", |copy| fs::remove_file(copy.join("sub/tokenizer.json")).unwrap()),
            ("planted.bin", |copy| fs::write(copy.join("planted.bin"), b"x").unwrap()),
        ];
        for (file, corrupt) in corruptions {
            let copy = stage(&store, &wanted, &local).unwrap().parent().unwrap().to_path_buf();
            corrupt(&copy);
            let err = stage(&store, &wanted, &local).expect_err("a corrupted copy is refused");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{file}: {err}");
            assert!(err.to_string().contains("corrupted") && err.to_string().contains(file), "{file}: {err}");
            assert!(!copy.exists(), "{file}: the corrupted copy is removed");
            stage(&store, &wanted, &local).unwrap();
            assert_eq!(fs::read(copy.join("weights.safetensors")).unwrap(), vec![7u8; 3 << 20], "{file}: staged afresh");
        }
    }

    #[test]
    fn a_path_outside_the_store_is_answered_unchanged() {
        let dir = brain_testutil::Scratch::dir("stage-outside");
        let elsewhere = dir.path().join("data/train.jsonl");
        assert_eq!(stage(&dir.path().join("store"), &elsewhere, &dir.path().join("local")).unwrap(), elsewhere);
        assert!(!dir.path().join("local").exists(), "nothing is staged for it");
    }

    #[test]
    fn a_copy_that_does_not_match_the_stores_digest_is_refused_and_removed() {
        let dir = brain_testutil::Scratch::dir("stage-mismatch");
        let (store, local) = (dir.path().join("store"), dir.path().join("local"));
        tree(&store);
        let weights = store.join("acme/model/weights.safetensors");
        // A sidecar is trusted only for a file whose last change is more than a timestamp tick (a second) older.
        std::thread::sleep(std::time::Duration::from_millis(1100));
        // The store's recorded digest names other bytes: the sidecar a corrupted file would disagree with.
        crate::fetch::file_digest_sidecar(&weights).unwrap();
        let sidecar = fs::read_to_string(store.join("acme/model/weights.safetensors.sha256")).unwrap();
        let forged = format!("sha256:{}{}", "0".repeat(64), &sidecar[sidecar.find('\t').unwrap()..]);
        fs::write(store.join("acme/model/weights.safetensors.sha256"), forged).unwrap();
        let err = stage(&store, &store.join("acme/model/config.json"), &local).expect_err("a mismatch must fail");
        assert!(err.to_string().contains("the store holds"), "{err}");
        assert!(!local.join("acme/model").exists(), "no partial copy is left");
    }
}
