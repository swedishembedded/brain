<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 658. A scanner that withholds to the last newline streams reasoning a line at a time

**Lesson:** inside a think block `data::qwen_chat::ChatScanner` must not emit the newline the render writes before
`</think>`, so it withholds text until it knows a newline is not that one. It withheld everything from the last
newline on, and a think block starts with one (`<think>\n`). A thinking model's reasoning therefore reached a
streaming client only when the next newline arrived: a first line that runs to `max_tokens` (common in short
interactive replies) streamed nothing until the reply was over, so time to first token was the whole generation,
and every later line arrived as one burst. Text equality tests passed, because the concatenated text was right;
only the timing was wrong.

**Rule:** withhold only what may still turn out to be framing or a marker: a suffix that may start a marker and the
one newline right before it (or last). Any test of a streaming scanner checks *when* text is emitted, not only what
the whole run concatenates to (`qwen_chat::tests::reasoning_streams_before_its_line_ends`), and a served stream's
time to first token is measured through the HTTP target (`brain perf run serve --target http:...`), where a
scanner's withholding is visible and the engine-direct targets cannot see it.
