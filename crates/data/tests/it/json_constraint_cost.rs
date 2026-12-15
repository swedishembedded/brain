// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements constrained decoding that makes language
// models answer in machine-readable JSON for its clients. If your team needs
// expertise in the cost of structured output on served models then you can
// procure our services by sending an email to info@swedishembedded.com.

//! What the host-side answer mask costs per decode step on a real vocabulary (Qwen3's 151k tokens): building the byte
//! trie once per tokenizer, then one `allowed` mask per constrained step, measured over answers drawn uniformly among
//! the allowed tokens. A string-content step is a lookup by the string's state (each state's token classes are built
//! on its first use, which the maximum shows) plus a walk of the tokens that close the string. A benchmark: it asserts
//! only that every answer that ends parses, and prints the figures.
//!
//! ```text
//! make test/one P=brain-data T=it ARGS="json_constraint_cost --ignored --nocapture"
//! ```

use std::time::{Duration, Instant};

use data::json_constraint::{Constraint, Grammar};
use data::qwen_tokenizer::QwenBpe;
use serde_json::json;

/// Answers drawn per schema.
const ANSWERS: usize = 6;
/// The longest answer drawn, in tokens.
const MAX_STEPS: usize = 400;

fn percentile(sorted: &[Duration], p: f64) -> Duration {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

#[test]
#[ignore = "benchmark: needs Qwen/Qwen3-8B's tokenizer in the model store"]
fn the_answer_mask_costs_this_much_per_step_on_a_real_vocabulary() {
    let Some(dir) = brain_testutil::stored_model("Qwen/Qwen3-8B") else { return };
    let tok = QwenBpe::from_file(dir.join("tokenizer.json").to_str().expect("utf-8 path")).expect("tokenizer");
    let row_len = data::tokenizer::Tokenizer::vocab_size(&tok);
    let t0 = Instant::now();
    let vocab = tok.constraint_vocab();
    let build = t0.elapsed();
    let stop = tok.special_id("<|im_end|>").expect("Qwen3 end of turn");
    let schemas = [
        ("free string", json!({"type": "object", "properties": {"text": {"type": "string", "maxLength": 300}}, "required": ["text"]})),
        (
            "invoice",
            json!({"type": "object", "properties": {"supplier": {"type": "string", "maxLength": 80}, "currency": {"enum": ["SEK", "EUR", "USD"]}, "total": {"type": "number"}, "lines": {"type": "array", "items": {"type": "object", "properties": {"sku": {"type": "string", "maxLength": 12}, "qty": {"type": "integer"}}, "required": ["sku", "qty"]}, "maxItems": 4}}, "required": ["supplier", "currency", "total", "lines"]}),
        ),
    ];
    let mut rng = data::rng::Rng::random();
    println!("vocabulary {row_len} tokens; trie built in {:.1} ms", build.as_secs_f64() * 1e3);
    for (name, schema) in schemas {
        let grammar = Grammar::compile(&json!({"type": "json_schema", "json_schema": {"name": name, "schema": schema}})).expect("schema").expect("a grammar").into_shared();
        let mut steps: Vec<Duration> = Vec::new();
        for _ in 0..ANSWERS {
            let mut c = Constraint::new(vocab.clone(), grammar.clone(), vec![stop]);
            let mut ids = Vec::new();
            for _ in 0..MAX_STEPS {
                let t = Instant::now();
                let allowed: Vec<u32> = c.allowed(row_len).iter().enumerate().filter(|(_, &a)| a).map(|(i, _)| i as u32).collect();
                steps.push(t.elapsed());
                let pick = *rng.choice(&allowed);
                if pick == stop {
                    break;
                }
                c.accept(pick);
                ids.push(pick);
            }
            if c.complete() {
                let text = data::tokenizer::Tokenizer::decode(&tok, &ids);
                serde_json::from_str::<serde_json::Value>(&text).unwrap_or_else(|e| panic!("{name}: {e}: {text}"));
            }
        }
        steps.sort();
        let mean = steps.iter().sum::<Duration>() / steps.len() as u32;
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        println!(
            "{name}: {} steps, per-step mask mean {:.2} ms, median {:.2} ms, p90 {:.2} ms, max {:.2} ms",
            steps.len(),
            ms(mean),
            ms(percentile(&steps, 0.5)),
            ms(percentile(&steps, 0.9)),
            ms(*steps.last().expect("a step"))
        );
    }
}
