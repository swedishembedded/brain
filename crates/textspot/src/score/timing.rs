// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements evaluation protocols that make text-spotting
// recognition results comparable and honest for its clients. If your team needs
// expertise in measuring detection and OCR pipelines then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Per-stage latency summaries.

use std::collections::BTreeMap;

use serde::Serialize;

/// Summary of one stage's samples, in milliseconds.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StageTiming {
    pub count: usize,
    pub mean: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

fn nearest_rank(sorted: &[f64], percent: f64) -> f64 {
    let rank = (percent / 100.0 * sorted.len() as f64).ceil().max(1.0) as usize;
    sorted[rank - 1]
}

/// Summarise each stage of `samples` (stage to values); stages without values are omitted.
pub fn summarise(samples: BTreeMap<String, Vec<f64>>) -> BTreeMap<String, StageTiming> {
    samples
        .into_iter()
        .filter(|(_, values)| !values.is_empty())
        .map(|(stage, mut values)| {
            values.sort_by(f64::total_cmp);
            let summary = StageTiming {
                count: values.len(),
                mean: values.iter().sum::<f64>() / values.len() as f64,
                p50: nearest_rank(&values, 50.0),
                p95: nearest_rank(&values, 95.0),
                p99: nearest_rank(&values, 99.0),
                max: values[values.len() - 1],
            };
            (stage, summary)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_use_nearest_rank() {
        let values: Vec<f64> = (1..=100).map(f64::from).collect();
        let s = &summarise(BTreeMap::from([("s".to_string(), values)]))["s"];
        assert_eq!(
            (s.p50, s.p95, s.p99, s.max, s.mean),
            (50.0, 95.0, 99.0, 100.0, 50.5)
        );
    }
}
