// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for storing pretraining corpora as immutable, verifiable token shards
// for its clients. If your team needs expertise in training data pipelines for foundation models then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The `brain.token-corpus/v1` contract (`data::token_shard`): what is written is read back exactly, the bytes do not
//! depend on how a document was handed to the writer, and a corrupt, truncated, tampered or foreign corpus is refused
//! naming the file and field.

use brain_testutil::Scratch;
use data::rng::Rng;
use data::token_shard::{source_digest, CorpusSpec, CorpusWriter, Dtype, TokenCorpus};

const TOKENIZER: &str = "sha256:1111111111111111111111111111111111111111111111111111111111111111";
const FOREIGN: &str = "sha256:2222222222222222222222222222222222222222222222222222222222222222";

/// `count` documents of 1 to 40 tokens below `vocab`, alternating between the domains `web` and `code`.
fn documents(rng: &mut Rng, count: usize, vocab: u32) -> Vec<(&'static str, Vec<u32>)> {
    (0..count)
        .map(|i| {
            let len = rng.gen_range_inclusive(1, 40) as usize;
            (if i % 3 == 0 { "code" } else { "web" }, (0..len).map(|_| rng.gen_range_inclusive(0, i64::from(vocab) - 1) as u32).collect())
        })
        .collect()
}

fn spec(vocab: u64, shard_tokens: u64) -> CorpusSpec {
    CorpusSpec { tokenizer: TOKENIZER.to_string(), vocab_size: vocab, domains: vec!["web".to_string(), "code".to_string()], shard_tokens }
}

/// Write `docs` handing each document to the writer `chunk` tokens at a time (`0`: whole).
fn write(dir: &std::path::Path, docs: &[(&str, Vec<u32>)], vocab: u64, shard_tokens: u64, chunk: usize) -> data::token_shard::CorpusSummary {
    let mut w = CorpusWriter::create(dir, spec(vocab, shard_tokens)).expect("create");
    for (i, (domain, tokens)) in docs.iter().enumerate() {
        w.begin_document(source_digest(format!("doc {i}").as_bytes()), domain).expect("begin");
        if chunk == 0 {
            w.extend(tokens).expect("extend");
        } else {
            for piece in tokens.chunks(chunk) {
                w.extend(piece).expect("extend");
            }
        }
        w.end_document().expect("end");
    }
    w.finish().expect("finish")
}

fn files(dir: &std::path::Path) -> Vec<(String, Vec<u8>)> {
    let mut out: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap()).map(|e| (e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path()).unwrap())).collect();
    out.sort();
    out
}

/// Every document reads back as written, with its id, source, domain and span; the shards split at document
/// boundaries, and the files are the same bytes however the documents were chunked on the way in.
#[test]
fn a_corpus_reads_back_exactly_and_its_bytes_do_not_depend_on_ingestion_chunks() {
    let mut rng = Rng::new(data::rng::random_seed());
    for vocab in [300u64, 70_000] {
        let docs = documents(&mut rng, 57, vocab as u32);
        let root = Scratch::dir("token-corpus");
        let whole = write(&root.join("whole"), &docs, vocab, 100, 0);
        assert!(whole.shards > 3, "the corpus spans several shards");
        for chunk in [1, 7] {
            let again = write(&root.join(format!("chunk{chunk}")), &docs, vocab, 100, chunk);
            assert_eq!(again.revision, whole.revision, "chunks of {chunk} tokens wrote another revision");
            assert_eq!(files(&root.join(format!("chunk{chunk}"))), files(&root.join("whole")));
        }
        let corpus = TokenCorpus::open(&root.join("whole"), TOKENIZER).expect("opens");
        corpus.verify().expect("verifies");
        assert_eq!(corpus.revision(), whole.revision);
        assert_eq!(corpus.manifest().dtype, if vocab <= 65_536 { Dtype::U16 } else { Dtype::U32 });
        assert_eq!(corpus.documents().len(), docs.len());
        for (i, (doc, (domain, tokens))) in corpus.documents().iter().zip(&docs).enumerate() {
            assert_eq!((doc.id, doc.source, corpus.manifest().domains[doc.domain as usize].as_str()), (i as u64, source_digest(format!("doc {i}").as_bytes()), *domain));
            assert_eq!(&corpus.read(doc.start..doc.end()).unwrap(), tokens, "document {i}");
        }
        // A span across a shard boundary reads the two shards' tokens in order.
        let all: Vec<u32> = docs.iter().flat_map(|(_, t)| t.iter().copied()).collect();
        assert_eq!(corpus.read(0..corpus.tokens()).unwrap(), all);
    }
}

/// The reader holds the bytes of the one span it reads and nothing else, however long the corpus: reading a large
/// corpus window by window never holds more than one window.
#[test]
fn reading_a_large_corpus_holds_one_span_at_a_time() {
    let mut rng = Rng::new(data::rng::random_seed());
    let root = Scratch::dir("token-corpus-large");
    let dir = root.join("c");
    let mut w = CorpusWriter::create(&dir, spec(50_000, 1 << 16)).unwrap();
    let mut expected_sum = 0u64;
    for i in 0..2_000u32 {
        let doc: Vec<u32> = (0..1_000).map(|_| rng.gen_range_inclusive(0, 49_999) as u32).collect();
        expected_sum += doc.iter().map(|&t| u64::from(t)).sum::<u64>();
        w.push_document(source_digest(&i.to_le_bytes()), "web", &doc).unwrap();
    }
    w.finish().unwrap();
    let corpus = TokenCorpus::open(&dir, TOKENIZER).unwrap();
    const WINDOW: u64 = 513;
    let mut sum = 0u64;
    let mut at = 0;
    while at < corpus.tokens() {
        let end = (at + WINDOW).min(corpus.tokens());
        sum += corpus.read(at..end).unwrap().iter().map(|&t| u64::from(t)).sum::<u64>();
        at = end;
    }
    assert_eq!(sum, expected_sum, "every token read once");
    assert_eq!(corpus.requested_bytes(), corpus.tokens() * 2, "each byte read once");
    assert!(corpus.peak_resident_bytes() <= WINDOW * 2, "the reader held {} bytes for windows of {} tokens", corpus.peak_resident_bytes(), WINDOW);
}

fn small_corpus(root: &Scratch) -> std::path::PathBuf {
    let dir = root.join("c");
    let docs = vec![("web", vec![1, 2, 3]), ("code", vec![4, 5]), ("web", vec![6, 7, 8, 9])];
    write(&dir, &docs, 300, 4, 0);
    dir
}

fn refused(dir: &std::path::Path, expect: &[&str]) {
    let err = TokenCorpus::open(dir, TOKENIZER).and_then(|c| c.verify()).expect_err("must refuse");
    let msg = err.to_string();
    for part in expect {
        assert!(msg.contains(part), "the refusal {msg:?} does not name {part:?}");
    }
}

/// Truncation, a flipped byte, a tampered manifest or index, and a corpus written by another tokenizer are each
/// refused, naming the file and the field.
#[test]
fn a_damaged_or_foreign_corpus_is_refused_by_name() {
    let root = Scratch::dir("token-corpus-refuse");
    let dir = small_corpus(&root);
    let pristine = files(&dir);
    let restore = || {
        for (name, bytes) in &pristine {
            std::fs::write(dir.join(name), bytes).unwrap();
        }
    };
    TokenCorpus::open(&dir, TOKENIZER).unwrap().verify().unwrap();

    let err = TokenCorpus::open(&dir, FOREIGN).expect_err("a foreign tokenizer");
    assert!(err.to_string().contains("tokenizer") && err.to_string().contains("manifest.json"), "{err}");

    // Truncated shard.
    let shard = dir.join("shard-00000.tok");
    let bytes = std::fs::read(&shard).unwrap();
    std::fs::write(&shard, &bytes[..bytes.len() - 1]).unwrap();
    refused(&dir, &["shard-00000.tok", "shards[0]", "truncated"]);
    restore();

    // One flipped token byte: structurally sound, caught by the digest.
    let mut bytes = std::fs::read(&shard).unwrap();
    bytes[16] ^= 1;
    std::fs::write(&shard, &bytes).unwrap();
    refused(&dir, &["shard-00000.tok", "sha256", "corrupt"]);
    restore();

    // Truncated index.
    let index = dir.join("documents.idx");
    let bytes = std::fs::read(&index).unwrap();
    std::fs::write(&index, &bytes[..bytes.len() - 8]).unwrap();
    refused(&dir, &["documents.idx", "truncated"]);
    restore();

    // Manifest tampering, field by field.
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let tamper = |edit: &dyn Fn(&mut serde_json::Value), expect: &[&str]| {
        let mut m = manifest.clone();
        edit(&mut m);
        std::fs::write(dir.join("manifest.json"), serde_json::to_vec(&m).unwrap()).unwrap();
        refused(&dir, expect);
        restore();
    };
    tamper(&|m| m["extra"] = serde_json::json!(1), &["unknown field", "extra"]);
    tamper(&|m| m["schema"] = serde_json::json!("brain.token-corpus/v0"), &["schema"]);
    tamper(&|m| m["dtype"] = serde_json::json!("u32"), &["dtype"]);
    tamper(&|m| m["tokens"] = serde_json::json!(10), &["tokens"]);
    tamper(&|m| m["shards"][0]["file"] = serde_json::json!("../escape.tok"), &["shards[0].file"]);
    tamper(&|m| m["shards"][1]["first_document"] = serde_json::json!(0), &["shards[1].first_document"]);
    tamper(&|m| m["domains"] = serde_json::json!(["web", "web"]), &["domains[1]"]);
    tamper(&|m| m["index"]["sha256"] = serde_json::json!("0".repeat(64)), &["documents.idx", "index.sha256"]);
}

/// The writer refuses what it could not write honestly: a token past the vocabulary, an empty document, an unknown
/// domain, and a corpus that already exists (a corpus is immutable).
#[test]
fn the_writer_refuses_what_it_cannot_write_honestly() {
    let root = Scratch::dir("token-corpus-writer");
    let mut w = CorpusWriter::create(&root.join("c"), spec(300, 8)).unwrap();
    w.begin_document(source_digest(b"a"), "web").unwrap();
    assert!(w.extend(&[300]).unwrap_err().to_string().contains("past the vocabulary"));
    assert!(w.begin_document(source_digest(b"b"), "web").unwrap_err().to_string().contains("already open"), "an open document blocks another");
    assert!(w.end_document().unwrap_err().to_string().contains("no tokens"));
    drop(w);
    assert!(!root.join("c").exists() && !root.join("c.tmp").exists(), "an unfinished corpus leaves nothing behind");
    let mut w = CorpusWriter::create(&root.join("c"), spec(300, 8)).unwrap();
    assert!(w.begin_document(source_digest(b"b"), "news").unwrap_err().to_string().contains("news"));
    w.push_document(source_digest(b"c"), "web", &[1]).unwrap();
    w.finish().unwrap();
    assert!(CorpusWriter::create(&root.join("c"), spec(300, 8)).err().expect("an existing corpus").to_string().contains("immutable"));
}

/// A corpus trains as windows that never cross a document: every row is one document's tokens, every token of a
/// document but its first is a target exactly once, and no target reads another document.
#[test]
fn document_windows_never_cross_a_document_and_train_every_token_once() {
    use data::loader::{BatchConfig, TokenDataset, IGNORE};
    let mut rng = Rng::new(data::rng::random_seed());
    let root = Scratch::dir("token-corpus-windows");
    let block = 8usize;
    let docs: Vec<(&str, Vec<u32>)> = (0..40).map(|i| ("web", (0..rng.gen_range_inclusive(1, 3 * block as i64 + 2)).map(|t| (i * 100 + t) as u32).collect())).collect();
    write(&root.join("c"), &docs, 5_000, 64, 0);
    let corpus = std::sync::Arc::new(TokenCorpus::open(&root.join("c"), TOKENIZER).unwrap());
    let cfg = BatchConfig { batch_size: 3, block_size: block, ..Default::default() };
    const PAD: u32 = 4_999;
    let ds = TokenDataset::from_corpus(corpus, PAD, &cfg);
    let windows = ds.example_count().unwrap();
    let mut trained: Vec<Vec<u32>> = vec![Vec::new(); docs.len()];
    for first in (0..windows).step_by(cfg.batch_size) {
        let (x, y) = ds.example_rows(&cfg, first).unwrap();
        for b in 0..cfg.batch_size {
            let (row, targets) = (&x[b * block..(b + 1) * block], &y[b * block..(b + 1) * block]);
            let Some(doc) = ds.example_document(first + b) else {
                assert!(row.iter().all(|&t| t == PAD) && targets.iter().all(|&t| t == IGNORE), "a row past the last window is padding");
                continue;
            };
            let tokens = &docs[doc].1;
            let at = ds.example_targets_span(first + b, &cfg).unwrap().start - 1 - corpus_start(&ds, doc);
            let real = (tokens.len() - at).min(block);
            assert_eq!(&row[..real], &tokens[at..at + real], "row {} is not its document's window", first + b);
            assert!(row[real..].iter().all(|&t| t == PAD), "row {} runs past its document", first + b);
            for (t, &target) in targets.iter().enumerate() {
                if target != IGNORE {
                    assert_eq!(target as u32, tokens[at + 1 + t], "a target outside its document");
                    trained[doc].push(target as u32);
                }
            }
        }
    }
    for (doc, (_, tokens)) in docs.iter().enumerate() {
        assert_eq!(trained[doc], tokens[1..], "document {doc}'s tokens after its first are each trained once, in order");
    }
}

/// The corpus offset of `doc`'s first token.
fn corpus_start(ds: &data::loader::TokenDataset, doc: usize) -> usize {
    ds.corpus().unwrap().documents()[doc].start as usize
}

/// Training a large corpus holds one row's span in the reader at a time.
#[test]
fn a_corpus_dataset_trains_in_memory_bounded_by_its_row() {
    use data::loader::{BatchConfig, TokenDataset};
    let mut rng = Rng::new(data::rng::random_seed());
    let root = Scratch::dir("token-corpus-bounded");
    let dir = root.join("c");
    let mut w = CorpusWriter::create(&dir, spec(100_000, 1 << 18)).unwrap();
    for i in 0..1_500u32 {
        let len = rng.gen_range_inclusive(2, 2_000) as usize;
        let doc: Vec<u32> = (0..len).map(|_| rng.gen_range_inclusive(0, 99_999) as u32).collect();
        w.push_document(source_digest(&i.to_le_bytes()), "web", &doc).unwrap();
    }
    w.finish().unwrap();
    let corpus = std::sync::Arc::new(TokenCorpus::open(&dir, TOKENIZER).unwrap());
    let cfg = BatchConfig { batch_size: 4, block_size: 64, ..Default::default() };
    let ds = TokenDataset::from_corpus(corpus.clone(), 0, &cfg);
    let windows = ds.example_count().unwrap();
    for first in (0..windows).step_by(cfg.batch_size) {
        ds.example_rows(&cfg, first).unwrap();
    }
    let row_bytes = (cfg.block_size as u64 + 1) * corpus.manifest().dtype.width();
    assert!(corpus.peak_resident_bytes() <= row_bytes, "the reader held {} bytes for rows of {row_bytes}", corpus.peak_resident_bytes());
    assert!(corpus.requested_bytes() >= corpus.tokens() * 4, "every token was read");
}
