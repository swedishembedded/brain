// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for portable, high-throughput
// model storage for its clients. If your team needs expertise in model I/O
// across Linux, macOS and Windows then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Positioned file I/O and page-cache hints that work on every supported
//! system: what checkpoint writers, readers and optimizer state use to read
//! and write a file at an offset, and to let the kernel drop pages of a
//! mapping that are no longer needed.
//!
//! On Unix these are `pread`/`pwrite` and `madvise`. On Windows a read or
//! write at an offset is `seek_read`/`seek_write`, which may transfer fewer
//! bytes than asked and so loop to the end; dropping pages is a hint that
//! Windows has no equivalent of for a mapped file, so it does nothing.

use std::fs::File;
use std::io;

/// Reading and writing a file at an offset, without moving a shared cursor
/// that concurrent callers would race on.
pub trait PositionedIo {
    /// Fills `buf` from `offset`, or fails (`UnexpectedEof` past the end).
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()>;
    /// Writes all of `buf` at `offset`.
    fn write_all_at(&self, buf: &[u8], offset: u64) -> io::Result<()>;
}

#[cfg(unix)]
impl PositionedIo for File {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(self, buf, offset)
    }

    fn write_all_at(&self, buf: &[u8], offset: u64) -> io::Result<()> {
        std::os::unix::fs::FileExt::write_all_at(self, buf, offset)
    }
}

#[cfg(windows)]
impl PositionedIo for File {
    fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            match self.seek_read(buf, offset) {
                Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "failed to fill whole buffer")),
                Ok(n) => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn write_all_at(&self, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            match self.seek_write(buf, offset) {
                Ok(0) => return Err(io::Error::new(io::ErrorKind::WriteZero, "failed to write whole buffer")),
                Ok(n) => {
                    buf = &buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

/// Lets the kernel drop the pages of `len` bytes of a read-only file mapping
/// from `offset`: best-effort, and nothing at all where the system has no
/// such hint. Dropped pages re-fault from the file if they are read again.
pub fn drop_mapped_pages(mmap: &memmap2::Mmap, offset: usize, len: usize) {
    #[cfg(unix)]
    {
        // SAFETY: a read-only file mapping loses no data to MADV_DONTNEED.
        let _ = unsafe { mmap.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, offset, len) };
    }
    #[cfg(not(unix))]
    let _ = (mmap, offset, len);
}

/// How [`RangeReader`] reads a byte range of a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadMode {
    /// Positioned reads through the page cache, with the file advised random access so the kernel does not read
    /// ahead around each range (a later read of the same bytes may be served from the cache).
    Buffered,
    /// Positioned reads that bypass the page cache (`O_DIRECT` on Linux): each range is read as the whole
    /// alignment blocks it touches and nothing else, and nothing is left in the cache. A system or file system that
    /// refuses it falls back to [`ReadMode::Buffered`] ([`RangeReader::mode`] says which one runs).
    Direct,
}

/// The alignment a direct read's buffer, offset and length keep: the page size, which covers every logical block
/// size in use (512 B to 4 KiB).
const DIRECT_ALIGN: usize = 4096;

/// Bytes read from a file into a buffer aligned for direct I/O; derefs to exactly the range asked for.
pub struct RangeBytes {
    buf: Vec<u8>,
    /// The asked-for bytes start `skip` bytes into the block-aligned allocation `buf[pad..]`.
    pad: usize,
    skip: usize,
    len: usize,
}

impl std::fmt::Debug for RangeBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RangeBytes({} bytes)", self.len)
    }
}

impl std::ops::Deref for RangeBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.buf[self.pad + self.skip..self.pad + self.skip + self.len]
    }
}

/// Exact byte ranges of one file, read with positioned reads (no shared cursor, so any number of threads may read
/// at once) instead of faulting them through a memory map, whose readahead brings in the neighbouring bytes too
/// (knowledge 651). Counts the bytes it asked the file system for.
pub struct RangeReader {
    file: File,
    mode: ReadMode,
    requested: std::sync::atomic::AtomicU64,
}

impl RangeReader {
    /// Open `path` for reading in `mode` ([`ReadMode::Direct`] falls back to buffered where it is refused).
    pub fn open(path: &std::path::Path, mode: ReadMode) -> io::Result<RangeReader> {
        if mode == ReadMode::Direct {
            if let Some(file) = open_direct(path) {
                return Ok(RangeReader { file, mode, requested: Default::default() });
            }
        }
        let file = File::open(path)?;
        advise_random(&file);
        Ok(RangeReader { file, mode: ReadMode::Buffered, requested: Default::default() })
    }

    /// The mode the reader runs in.
    pub fn mode(&self) -> ReadMode {
        self.mode
    }

    /// Bytes asked of the file system so far (a direct read's alignment blocks included).
    pub fn requested(&self) -> u64 {
        self.requested.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Bytes `range` of the file.
    pub fn read(&self, range: std::ops::Range<u64>) -> io::Result<RangeBytes> {
        let len = usize::try_from(range.end.saturating_sub(range.start)).map_err(|_| io::Error::other("range too long"))?;
        let (first, skip, span) = match self.mode {
            ReadMode::Buffered => (range.start, 0, len),
            ReadMode::Direct => {
                let first = range.start / DIRECT_ALIGN as u64 * DIRECT_ALIGN as u64;
                let skip = (range.start - first) as usize;
                (first, skip, (skip + len).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN)
            }
        };
        // over-allocate by one alignment block and start at the first aligned address inside it
        let mut buf = vec![0u8; span + DIRECT_ALIGN];
        let pad = buf.as_ptr().align_offset(DIRECT_ALIGN).min(DIRECT_ALIGN);
        let want = skip + len;
        let mut got = 0;
        while got < want {
            // a direct read may end short at the end of the file: the last block is partial
            match read_at(&self.file, &mut buf[pad + got..pad + span], first + got as u64) {
                Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("{} bytes past the end of the file", want - got))),
                // a short direct read is the end of the file (the next offset would not be aligned)
                Ok(n) if self.mode == ReadMode::Direct && n < span - got && got + n < want => {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("{} bytes past the end of the file", want - got - n)))
                }
                Ok(n) => got += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        self.requested.fetch_add(got as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(RangeBytes { buf, pad, skip, len })
    }
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, offset)
}

#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, buf, offset)
}

/// `path` opened for direct reads, or `None` where the system or file system refuses them (the caller reads
/// buffered). A file system may accept the open and refuse the read, so one aligned block is read to check.
#[cfg(target_os = "linux")]
fn open_direct(path: &std::path::Path) -> Option<File> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path).ok()?;
    let mut probe = vec![0u8; 2 * DIRECT_ALIGN];
    let pad = probe.as_ptr().align_offset(DIRECT_ALIGN).min(DIRECT_ALIGN);
    read_at(&file, &mut probe[pad..pad + DIRECT_ALIGN], 0).ok()?;
    Some(file)
}

#[cfg(not(target_os = "linux"))]
fn open_direct(_path: &std::path::Path) -> Option<File> {
    None
}

/// Tell the kernel `file` is read at random offsets, so it does not read ahead around each read. Best-effort.
#[cfg(target_os = "linux")]
fn advise_random(file: &File) {
    use std::os::fd::AsRawFd;
    // SAFETY: an advisory call on an open descriptor; it reads no memory of ours.
    let _ = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
}

#[cfg(not(target_os = "linux"))]
fn advise_random(_file: &File) {}

#[cfg(test)]
mod tests {
    use super::PositionedIo;

    #[test]
    fn a_range_reader_returns_exactly_the_bytes_asked_in_either_mode() {
        use super::{RangeReader, ReadMode};
        let dir = std::env::temp_dir().join(format!("brain-pio-range-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("f.bin");
        let data: Vec<u8> = (0..20_000u32).map(|i| (i * 7 % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        for mode in [ReadMode::Buffered, ReadMode::Direct] {
            let r = RangeReader::open(&path, mode).unwrap();
            for range in [0..1, 5..4100, 4096..8192, 12_345..20_000, 19_999..20_000, 7..7] {
                assert_eq!(&*r.read(range.start as u64..range.end as u64).unwrap(), &data[range.clone()], "{mode:?} {range:?}");
            }
            assert_eq!(r.read(19_990..20_010).unwrap_err().kind(), std::io::ErrorKind::UnexpectedEof, "{mode:?}");
            assert!(r.requested() >= 20_000 - 12_345, "{mode:?}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_is_written_and_read_back_at_offsets() {
        let dir = std::env::temp_dir().join(format!("brain-pio-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("f.bin");
        let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path).unwrap();
        file.write_all_at(b"world", 6).unwrap();
        file.write_all_at(b"hello ", 0).unwrap();
        let mut back = [0u8; 11];
        file.read_exact_at(&mut back, 0).unwrap();
        assert_eq!(&back, b"hello world");
        let mut past = [0u8; 4];
        assert_eq!(file.read_exact_at(&mut past, 9).unwrap_err().kind(), std::io::ErrorKind::UnexpectedEof);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
