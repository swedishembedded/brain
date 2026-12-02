<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 651. Streaming routed experts through a memory map reads about three times the bytes it uses

**Lesson:** the whole DeepSeek V4.1 Flash forward on one A100 (`deepseek41.md` DS-34) takes each selected expert's
MXFP4 payload and scales straight from the memory-mapped shards (`Weights::packed`, `MmapSafetensors::raw_range`).
Per decode token it used 11.7 GB of checkpoint bytes with every layer streamed and 4.5 GB with the dense layers kept
on the device (the 240 selected experts), but the process read 36 GB and 22 GB from storage (`/proc/self/io`
`read_bytes`), every token, also after a full prefill had touched the same shards: about 3x the bytes used, and the
decode step's time (28 s and 18 s) tracks the storage bytes (about 1.2-1.3 GB/s either way). An expert is 18 MB in a 10 GB shard; faults on a cold map bring readahead windows around each
range, and the job's memory limit (32 cores x 3.9 GB) keeps the page cache from holding the 137 GB the scenario
touches, so the next token faults the same pages in again.

**Rule:** when a forward streams sparse slices of a checkpoint larger than the page cache it can keep, measure
storage bytes against bytes used before optimising compute, and read the slices with exact-range reads (or advise the
map random and drop ranges after use) instead of faulting them through a map.

**Measured fix (DS-35):** with each tensor read as its exact range by direct positioned reads
(`checkpoint::pio::RangeReader`, `deepseek41::weights::Reads::Direct`), the bytes asked of the file system equal the
bytes used (11.72 GB per streamed decode token for 11.71 GB decoded) and the streamed decode step went from 28 s to
5.2 s (about 2.2 GB/s from Lustre on 16 reader threads). Buffered positioned reads did not fix it: see #652.
