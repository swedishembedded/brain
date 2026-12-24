<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 659. A progress callback that waits for one reader holds every request on the lane

**Lesson:** `apiserve::stream_queue` used to bound a streamed generation by making the producer wait: a full queue
(64 messages, text deltas merged up to 1 KiB) blocked `StreamSender::send` until the client read, and a client that
read nothing for the stall deadline (30 s) had its generation cancelled. That bounds memory and is harmless when one
job owns its lane. It is not harmless on a continuous-batching lane: `residency::executor::run_group` routes every
request's progress from the one decode loop (`llmserve::run_open_scheduled`), so the send that waited for one slow or
abandoned client stopped every sequence on the lane at that client's reading speed, or for the whole stall deadline.
Nothing failed and no counter moved; the other clients just saw their tokens stop.

**Rule:** a progress callback never waits for its consumer. The stream queue merges past its size (deltas, reasoning
and tool-argument text, ticks), bounds memory by the unread output it holds (`STREAM_UNREAD_BYTES`), and ends a
stream whose reader stalled or fell past that bound by cancelling the generation, never by holding the producer.
`crates/apiserve/tests/it/backpressure.rs::a_reader_that_stops_reading_never_holds_back_a_stream_batched_beside_it`
pins it with a lane that decodes every request in one loop; `brain perf run ... --target http:... --readers` measures
it on a real model.
