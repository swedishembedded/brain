// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for keeping accelerators busy with
// image training data decoded and augmented in parallel for its clients. If
// your team needs expertise in high-throughput training input pipelines then
// you can procure our services by sending an email to info@swedishembedded.com.

//! A bounded, prefetching, deterministic stream of prepared items.
//!
//! Positions are global: position `p` is item `p % n` of epoch `p / n`, the
//! order of each epoch a seeded shuffle of the chosen samples. Worker threads
//! claim positions in order, decode and prepare them with an RNG derived from
//! `(seed, position)` alone, and the consumer reassembles them in position
//! order, so the stream is the same whatever the worker count or timing, and a
//! run resumed at position `p` sees exactly what the uninterrupted run saw from
//! `p` on. At most `prefetch` prepared items wait between the workers and the
//! consumer.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::Arc;
use std::thread::JoinHandle;

use image::RgbImage;

use super::manifest::{Dataset, Sample};
use super::prepare::decode;
use crate::rng::Rng;

/// What turns one decoded sample into one training item.
pub type Prepare<T> = dyn Fn(&Sample, &RgbImage, &mut Rng) -> Result<T, String> + Send + Sync;

/// The order of epoch `epoch` over `n` items.
pub fn epoch_order(n: usize, seed: u64, epoch: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = Rng::new(seed ^ epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for i in (1..n).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    order
}

fn item_rng(seed: u64, position: u64) -> Rng {
    Rng::new(seed.wrapping_add(position.wrapping_mul(0xD1B5_4A32_D192_ED03)).rotate_left(17) ^ 0xA076_1D64_78BD_642F)
}

/// The stream's settings.
#[derive(Clone, Debug)]
pub struct StreamOptions {
    pub seed: u64,
    /// The first position delivered (a resumed run's).
    pub start: u64,
    /// Decode and prepare threads.
    pub workers: usize,
    /// Prepared items allowed to wait for the consumer.
    pub prefetch: usize,
    /// Shuffle each epoch; off, every epoch is the samples in order.
    pub shuffle: bool,
}

/// A prepared item and where it came from.
pub struct Item<T> {
    pub position: u64,
    pub sample: usize,
    pub value: Result<T, String>,
}

/// The stream itself; dropping it stops the workers.
pub struct Stream<T: Send + 'static> {
    rx: Receiver<Item<T>>,
    pending: BTreeMap<u64, Item<T>>,
    next: u64,
    stop: Arc<AtomicBool>,
    workers: Vec<JoinHandle<()>>,
}

impl<T: Send + 'static> Stream<T> {
    /// Stream the samples `indices` of `dataset`, prepared by `prepare`.
    pub fn new(dataset: Arc<Dataset>, indices: Vec<usize>, opts: StreamOptions, prepare: Arc<Prepare<T>>) -> Result<Stream<T>, String> {
        if indices.is_empty() {
            return Err("the stream has no samples".into());
        }
        if let Some(&bad) = indices.iter().find(|&&i| i >= dataset.samples.len()) {
            return Err(format!("sample index {bad} is outside the dataset of {}", dataset.samples.len()));
        }
        let (tx, rx) = sync_channel(opts.prefetch.max(1));
        let claim = Arc::new(AtomicU64::new(opts.start));
        let stop = Arc::new(AtomicBool::new(false));
        let indices = Arc::new(indices);
        let orders = Arc::new(std::sync::Mutex::new(BTreeMap::<u64, Arc<Vec<usize>>>::new()));
        let mut workers = Vec::new();
        for _ in 0..opts.workers.max(1) {
            let (tx, claim, stop, ds, idx, prep, orders) = (tx.clone(), claim.clone(), stop.clone(), dataset.clone(), indices.clone(), prepare.clone(), orders.clone());
            let (seed, shuffle) = (opts.seed, opts.shuffle);
            workers.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let position = claim.fetch_add(1, Ordering::Relaxed);
                    let n = idx.len() as u64;
                    let (epoch, k) = (position / n, (position % n) as usize);
                    let slot = if shuffle {
                        let order = {
                            let mut held = orders.lock().expect("epoch orders");
                            // Keep the current and the next epoch's orders only.
                            while held.len() > 2 {
                                let first = *held.keys().next().expect("non-empty");
                                if first + 1 >= epoch {
                                    break;
                                }
                                held.remove(&first);
                            }
                            held.entry(epoch).or_insert_with(|| Arc::new(epoch_order(idx.len(), seed, epoch))).clone()
                        };
                        order[k]
                    } else {
                        k
                    };
                    let sample_index = idx[slot];
                    let sample = &ds.samples[sample_index];
                    let value = std::fs::read(sample.path(&ds.dir))
                        .map_err(|e| format!("{}: {e}", sample.id))
                        .and_then(|bytes| decode(&bytes, sample))
                        .and_then(|img| prep(sample, &img, &mut item_rng(seed, position)));
                    if tx.send(Item { position, sample: sample_index, value }).is_err() {
                        return;
                    }
                }
            }));
        }
        Ok(Stream { rx, pending: BTreeMap::new(), next: opts.start, stop, workers })
    }

    /// The item at the next position.
    pub fn next_item(&mut self) -> Result<Item<T>, String> {
        loop {
            if let Some(item) = self.pending.remove(&self.next) {
                self.next += 1;
                return Ok(item);
            }
            let item = self.rx.recv().map_err(|_| "every stream worker stopped".to_string())?;
            self.pending.insert(item.position, item);
        }
    }

    /// The next `n` items, failing on the first one that could not be prepared.
    pub fn batch(&mut self, n: usize) -> Result<Vec<(usize, T)>, String> {
        (0..n).map(|_| self.next_item().and_then(|i| i.value.map(|v| (i.sample, v)))).collect()
    }

    /// The position the next item will have (what a checkpoint saves).
    pub fn position(&self) -> u64 {
        self.next
    }
}

impl<T: Send + 'static> Drop for Stream<T> {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // Unblock workers waiting on a full channel, then join them.
        while self.rx.try_recv().is_ok() {}
        for w in self.workers.drain(..) {
            while !w.is_finished() {
                while self.rx.try_recv().is_ok() {}
                std::thread::yield_now();
            }
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::manifest::{Object, Split};
    use super::*;

    fn dataset(n: usize) -> (tempfile::TempDir, Arc<Dataset>) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("images")).unwrap();
        let samples: Vec<Sample> = (0..n)
            .map(|i| {
                let s = Sample {
                    id: format!("s{i}"),
                    image: format!("images/s{i}.png"),
                    width: 4 + i as u32,
                    height: 3,
                    split: Split::Train,
                    group: None,
                    objects: vec![Object { class: 0, bbox: [0.0, 0.0, 2.0, 2.0], quad: None, text: None }],
                    meta: Default::default(),
                };
                RgbImage::new(s.width, s.height).save(s.path(dir.path())).unwrap();
                s
            })
            .collect();
        Dataset::write(dir.path(), "t", &["x".into()], &samples).unwrap();
        let ds = Arc::new(Dataset::open(dir.path()).unwrap());
        (dir, ds)
    }

    fn widths(ds: &Arc<Dataset>, workers: usize, start: u64, take: usize) -> Vec<(u32, u64)> {
        let prep: Arc<Prepare<(u32, u64)>> = Arc::new(|_s: &Sample, img: &RgbImage, rng: &mut Rng| Ok((img.width(), rng.next_u64())));
        let opts = StreamOptions { seed: 7, start, workers, prefetch: 3, shuffle: true };
        let mut st = Stream::new(ds.clone(), (0..ds.samples.len()).collect(), opts, prep).unwrap();
        (0..take).map(|_| st.next_item().unwrap().value.unwrap()).collect()
    }

    #[test]
    fn every_epoch_is_a_permutation_and_the_stream_is_worker_count_independent() {
        let (_d, ds) = dataset(5);
        let one = widths(&ds, 1, 0, 15);
        let four = widths(&ds, 4, 0, 15);
        assert_eq!(one, four);
        for epoch in one.chunks(5) {
            let mut w: Vec<u32> = epoch.iter().map(|p| p.0).collect();
            w.sort();
            assert_eq!(w, vec![4, 5, 6, 7, 8]);
        }
        assert_ne!(one[..5].iter().map(|p| p.0).collect::<Vec<_>>(), one[5..10].iter().map(|p| p.0).collect::<Vec<_>>());
    }

    #[test]
    fn a_resumed_stream_continues_exactly_where_the_whole_one_was() {
        let (_d, ds) = dataset(4);
        let whole = widths(&ds, 2, 0, 12);
        let resumed = widths(&ds, 3, 7, 5);
        assert_eq!(&whole[7..12], &resumed[..]);
    }

    #[test]
    fn a_failing_item_is_reported_with_its_sample() {
        let (_d, ds) = dataset(2);
        std::fs::remove_file(ds.samples[1].path(&ds.dir)).unwrap();
        let prep: Arc<Prepare<u32>> = Arc::new(|_s: &Sample, img: &RgbImage, _r: &mut Rng| Ok(img.width()));
        let opts = StreamOptions { seed: 1, start: 0, workers: 2, prefetch: 2, shuffle: false };
        let mut st = Stream::new(ds.clone(), vec![0, 1], opts, prep).unwrap();
        assert_eq!(st.next_item().unwrap().value.unwrap(), 4);
        assert!(st.next_item().unwrap().value.unwrap_err().contains("s1"));
    }
}
