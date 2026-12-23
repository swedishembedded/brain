<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Token corpus format

A pretraining corpus is stored tokenized, as immutable shards with an index of
its documents (`brain.token-corpus/v1`). The library writes and reads the
format through `data::token_shard` (`CorpusWriter`, `TokenCorpus`), and a
training dataset reads it lazily through `TokenDataset::from_corpus`: windows of
at most one row that never cross a document. `brain::Pretrain::corpus` accepts a
corpus directory as well as a JSONL file, which it encodes into one under
`<out_dir>/prepared/train.tokens`.

## Layout

```text
CORPUS/manifest.json     the corpus: tokenizer digest, vocabulary, dtype, domains, file digests
CORPUS/documents.idx     the document index
CORPUS/shard-00000.tok   tokens, one shard file after another
```

Every integer is little-endian.

**Shard file**: the 8 bytes `BTOKSH01`, a `u64` token count, then the tokens,
each a `u16` when the vocabulary has at most 65 536 ids and a `u32` otherwise.

**Document index**: the 8 bytes `BTOKIX01`, a `u64` document count, then one
64-byte entry per document, in corpus order:

| Bytes | Field | Meaning |
|---|---|---|
| 0..8 | `id` (`u64`) | the document's ordinal: entries run 0, 1, 2, ... |
| 8..40 | `source` | sha256 of the source document's bytes |
| 40..44 | `domain` (`u32`) | index into the manifest's `domains` |
| 44..48 | `shard` (`u32`) | index into the manifest's `shards` |
| 48..56 | `offset` (`u64`) | the document's first token inside its shard |
| 56..64 | `tokens` (`u64`) | the document's length, at least 1 |

A document never crosses a shard, and the documents of a shard are laid out one
after another from offset 0.

**Manifest** (`manifest.json`, unknown fields refused):

```json
{
  "schema": "brain.token-corpus/v1",
  "tokenizer": "sha256:<hex of tokenizer.json>",
  "vocab_size": 151669,
  "dtype": "u32",
  "domains": ["text"],
  "documents": 2,
  "tokens": 9,
  "index": {"file": "documents.idx", "sha256": "<hex>"},
  "shards": [{"file": "shard-00000.tok", "sha256": "<hex>", "tokens": 9, "first_document": 0, "documents": 2}]
}
```

The sha256 of `manifest.json` is the corpus **revision**: it names every file's
digest, so a run that records it records exactly what it trained on.

## Guarantees

- **Immutable.** A corpus is written into `<dir>.tmp` and renamed into place
  once complete; the writer refuses an existing directory.
- **Deterministic.** The bytes depend on the documents, their order and the
  shard size only: a shard is closed after the first document that brings it to
  the shard size, never inside a document, however the writer was handed a
  document's tokens.
- **Validated as hostile input.** Opening a corpus checks every manifest field
  against the others, the index against the shards (ids in order, spans
  contiguous, counts equal), each file's length and header, and the index's
  digest. A corpus encoded by another tokenizer than the one a run trains with is
  refused. Verifying it reads each shard once in bounded chunks, checking its
  digest and that every token is inside the vocabulary. Every refusal names the
  file and the field.
- **Bounded memory.** A reader keeps the manifest and the document index (64
  bytes a document) and no token cache: it holds the bytes of the one span it
  reads, so training memory does not grow with the corpus.

## How pretraining reads it

Each document is cut into consecutive windows of at most `block` tokens, one
window a row. A window's last token is trained on its document's next token,
the document's last token predicts nothing, and no row shows or trains one
document's tokens from another; a one-token document has nothing to train.
Every token of a document after its first is a target once per epoch. The run
records, in its outcome, the tokens it forwarded, trained and applied, the
distinct tokens it trained, the effective epochs per domain and the tokens each
document contributed (`PretrainOutcome::exposure`).

A prepared dataset names a corpus split with `<split>.corpus.json`
(`brain.prepared-corpus/v1`: the corpus directory, its revision and its
tokenizer digest); a corpus whose revision is not the pinned one is refused.
