// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for moving image datasets between
// services safely, as one verifiable file, for its clients. If your team needs
// expertise in data pipelines for vision training then you can procure our
// services by sending an email to info@swedishembedded.com.

//! A dataset directory carried as one archive: plain ustar, as any tar writer
//! makes it, unpacked by a reader that takes nothing but regular files and
//! directories at plain relative paths.
//!
//! The archive comes from a caller, so it is untrusted: a member naming an
//! absolute path, a `..` component or an empty one, a link, a device, a
//! repeated path, a header whose checksum fails, more than [`Limits::files`]
//! members or more than [`Limits::bytes`] bytes is refused. Long names
//! (the ustar `prefix` field) are read; GNU and pax extensions are refused, a
//! dataset's paths fit in ustar. `dest` must be a new, empty directory; on a
//! refusal what was written there stays for the caller to remove.

use std::collections::BTreeSet;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

const BLOCK: usize = 512;

/// The most an archive may hold.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub files: usize,
    pub bytes: u64,
}

/// What an archive held.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unpacked {
    pub files: usize,
    pub bytes: u64,
}

fn field_str(field: &[u8]) -> Result<&str, String> {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    std::str::from_utf8(&field[..end]).map_err(|_| "a member's name is not UTF-8".to_string())
}

fn octal(field: &[u8]) -> Result<u64, String> {
    let text = field_str(field)?.trim_matches(|c: char| c == ' ' || c == '\0');
    if text.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(text, 8).map_err(|_| format!("a header field {text:?} is not an octal number"))
}

/// A member's path, refused unless it is plain and relative; `.` components (as `tar -C dir .` writes them) are
/// dropped, and the archive's root itself is `None`.
fn plain_path(name: &str) -> Result<Option<PathBuf>, String> {
    let trimmed = name.trim_end_matches('/');
    let mut path = PathBuf::new();
    for part in trimmed.split('/') {
        match Path::new(part).components().next() {
            _ if part == "." => {}
            Some(Component::Normal(_)) if Path::new(part).components().count() == 1 => path.push(part),
            _ => return Err(format!("the member {name:?} is not a plain relative path")),
        }
    }
    Ok((!path.as_os_str().is_empty()).then_some(path))
}

fn read_block(input: &mut impl Read, block: &mut [u8; BLOCK]) -> Result<bool, String> {
    let mut filled = 0;
    while filled < BLOCK {
        match input.read(&mut block[filled..]) {
            Ok(0) if filled == 0 => return Ok(false),
            Ok(0) => return Err("the archive ends inside a block".into()),
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(format!("reading the archive: {e}")),
        }
    }
    Ok(true)
}

/// Unpack the ustar archive `input` into the new, empty directory `dest`.
pub fn unpack(mut input: impl Read, dest: &Path, limits: Limits) -> Result<Unpacked, String> {
    let mut seen = BTreeSet::new();
    let mut out = Unpacked { files: 0, bytes: 0 };
    let mut block = [0u8; BLOCK];
    loop {
        if !read_block(&mut input, &mut block)? || block.iter().all(|&b| b == 0) {
            return Ok(out);
        }
        let stored = octal(&block[148..156])?;
        let sum: u64 = block.iter().enumerate().map(|(i, &b)| if (148..156).contains(&i) { u64::from(b' ') } else { u64::from(b) }).sum();
        if sum != stored {
            return Err("a member's header checksum does not match (not a ustar archive, or a damaged one)".into());
        }
        let (prefix, name) = (field_str(&block[345..500])?, field_str(&block[0..100])?);
        let full = if prefix.is_empty() { name.to_string() } else { format!("{prefix}/{name}") };
        let Some(path) = plain_path(&full)? else {
            if block[156] != b'5' {
                return Err(format!("the member {full:?} is not a plain relative path"));
            }
            continue;
        };
        if !seen.insert(path.clone()) {
            return Err(format!("the member {full:?} appears twice"));
        }
        let size = octal(&block[124..136])?;
        match block[156] {
            b'5' => std::fs::create_dir_all(dest.join(&path)).map_err(|e| format!("{full}: {e}"))?,
            b'0' | 0 => {
                out.files += 1;
                out.bytes += size;
                if out.files > limits.files || out.bytes > limits.bytes {
                    return Err(format!("the archive holds more than {} files or {} bytes", limits.files, limits.bytes));
                }
                let target = dest.join(&path);
                if let Some(parent) = target.parent() {
                    std::fs::create_dir_all(parent).map_err(|e| format!("{full}: {e}"))?;
                }
                let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&target).map_err(|e| format!("{full}: {e}"))?;
                let copied = io::copy(&mut (&mut input).take(size), &mut file).map_err(|e| format!("{full}: {e}"))?;
                if copied != size {
                    return Err(format!("the archive ends inside {full:?}"));
                }
                let pad = (BLOCK - (size as usize % BLOCK)) % BLOCK;
                io::copy(&mut (&mut input).take(pad as u64), &mut io::sink()).map_err(|e| format!("reading the archive: {e}"))?;
            }
            other => return Err(format!("the member {full:?} is not a file or a directory (type {:?})", other as char)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ustar member header (and data) as any writer makes it.
    fn member(name: &str, kind: u8, data: &[u8]) -> Vec<u8> {
        let mut h = [0u8; BLOCK];
        h[..name.len()].copy_from_slice(name.as_bytes());
        h[100..107].copy_from_slice(b"0000644");
        h[124..135].copy_from_slice(format!("{:011o}", data.len()).as_bytes());
        h[156] = kind;
        h[257..263].copy_from_slice(b"ustar\0");
        h[148..156].copy_from_slice(b"        ");
        let sum: u64 = h.iter().map(|&b| u64::from(b)).sum();
        h[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
        let mut out = h.to_vec();
        out.extend_from_slice(data);
        out.resize(out.len().div_ceil(BLOCK) * BLOCK, 0);
        out
    }

    fn archive(members: &[Vec<u8>]) -> Vec<u8> {
        let mut out = members.concat();
        out.extend_from_slice(&[0u8; 2 * BLOCK]);
        out
    }

    const ROOMY: Limits = Limits { files: 10, bytes: 1 << 20 };

    #[test]
    fn a_dataset_directory_unpacks_and_nothing_else_does() {
        // As `tar -C dir .` writes it: the root and every path under `./`.
        let ok = archive(&[member("./", b'5', b""), member("./images/", b'5', b""), member("./images/a.jpg", b'0', b"jpeg bytes"), member("dataset.json", b'0', b"{}")]);
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(unpack(ok.as_slice(), dir.path(), ROOMY).unwrap(), Unpacked { files: 2, bytes: 12 });
        assert_eq!(std::fs::read(dir.path().join("images/a.jpg")).unwrap(), b"jpeg bytes");

        for (bad, why) in [
            (archive(&[member("../escape", b'0', b"x")]), "plain relative"),
            (archive(&[member("/etc/passwd", b'0', b"x")]), "plain relative"),
            (archive(&[member("a//b", b'0', b"x")]), "plain relative"),
            (archive(&[member(".", b'0', b"x")]), "plain relative"),
            (archive(&[member("a/../../b", b'0', b"x")]), "plain relative"),
            (archive(&[member("link", b'2', b"")]), "not a file"),
            (archive(&[member("a", b'0', b"x"), member("a", b'0', b"y")]), "twice"),
            (archive(&[member("a", b'0', b"x"), member("b", b'0', b"y")]), "more than"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let limits = Limits { files: 1, bytes: 1 << 20 };
            let e = unpack(bad.as_slice(), dir.path(), limits).unwrap_err();
            assert!(e.contains(why), "{e}");
        }
        let mut damaged = archive(&[member("a", b'0', b"x")]);
        damaged[0] = b'b';
        assert!(unpack(damaged.as_slice(), tempfile::tempdir().unwrap().path(), ROOMY).unwrap_err().contains("checksum"));
        let short = &member("a", b'0', &[7u8; 600])[..700];
        assert!(unpack(short, tempfile::tempdir().unwrap().path(), ROOMY).is_err());
    }
}
