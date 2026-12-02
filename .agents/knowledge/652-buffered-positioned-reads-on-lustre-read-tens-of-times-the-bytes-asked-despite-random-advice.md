<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 652. Buffered positioned reads on Lustre read tens of times the bytes asked, despite random-access advice

**Lesson:** replacing the memory map of #651 with `pread` of exact ranges through the page cache, the files advised
`POSIX_FADV_RANDOM`, made the storage reads worse, not better, on the cluster's Lustre mount: the DeepSeek V4.1 Flash
whole-model timing (`deepseek41.md` DS-35) asked for 1.53 GB per decode token and the process's `read_bytes` grew by
45.9 GB (30x; 8.4 GB per prefill token for 2.38 GB asked), and a step took 17.9 s against 2.3 s with direct reads of
the same ranges. The Lustre client's own readahead serves each positioned read with large windows and does not honour
the random-access advice; the job's memory limit then drops those pages before they are used. Direct reads
(`O_DIRECT`, 4 KiB-aligned) read exactly the blocks asked (`rchar` equals the bytes asked, `read_bytes` 0 because the
page cache is bypassed).

**Rule:** to read sparse slices of a large file on a network file system, read them with direct I/O and measure
`read_bytes` and `rchar` against the bytes asked; never assume `fadvise` stops readahead. `RangeReader` falls back to
buffered only where direct reads are refused, and a test that reports storage bytes reports both counters, because
direct reads do not show in `read_bytes`.
