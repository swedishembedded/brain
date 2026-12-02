// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for keeping accelerators busy with
// image training data decoded and augmented in parallel for its clients. If
// your team needs expertise in high-throughput training input pipelines then
// you can procure our services by sending an email to info@swedishembedded.com.

//! What one training item costs on the host, and what a worker pool delivers:
//! decode, the detector's letterboxed scene and the recognizer's rectified
//! line, each single-threaded, then the streamed rate at several worker counts.
//!
//! ```text
//! cargo test --profile fast -p brain-data --test vision_perf -- --data <vision.dataset/v1 dir> --kind scene|line
//! ```
//!
//! `--kind scene` prepares 640 x 640 detector items, `--kind line` 192 x 48
//! recognizer lines. `--items` (default 256) is how many items each
//! measurement covers.

use std::sync::Arc;
use std::time::Instant;

use data::rng::Rng;
use data::vision::{decode, line, scene, Dataset, LineAugment, Photometric, Prepare, Sample, SceneAugment, Split, Stream, StreamOptions};

fn flag(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let (Some(dir), Some(kind)) = (flag("--data"), flag("--kind")) else {
        eprintln!("usage: vision_perf --data <vision.dataset/v1 dir> --kind scene|line [--items N]");
        std::process::exit(2);
    };
    let items: usize = flag("--items").map_or(256, |v| v.parse().expect("--items is a count"));
    let ds = Arc::new(Dataset::open(std::path::Path::new(&dir)).expect("open the dataset"));
    let train = ds.split(Split::Train);
    let pick: Vec<usize> = train.iter().copied().take(items).collect();
    let is_scene = match kind.as_str() {
        "scene" => true,
        "line" => false,
        other => panic!("--kind scene|line, not {other}"),
    };

    let prepare = move |s: &Sample, img: &image::RgbImage, rng: &mut Rng| -> Result<usize, String> {
        if is_scene {
            Ok(scene(img, &s.objects, 640, Some((&SceneAugment::DEFAULT, rng)))?.chw.len())
        } else {
            let o = s.objects.iter().find(|o| o.text.is_some()).ok_or("no text")?;
            Ok(line(img, &o.corners(), 192, 48, Some((&LineAugment::DEFAULT, rng)))?.len())
        }
    };

    if is_scene {
        // The photometric pass on a 640 x 640 canvas, each perturbation alone.
        let mut canvas = vec![0.5f32; 3 * 640 * 640];
        let mut time = |name: &str, p: &Photometric| {
            let reps = 20;
            let t = Instant::now();
            for k in 0..reps {
                p.apply(&mut canvas, 640, 640, &mut Rng::new(k));
            }
            println!("  photometric {name}: {:.2} ms", t.elapsed().as_secs_f64() * 1e3 / reps as f64);
        };
        let none = Photometric::NONE;
        time("clamp only", &none);
        time("colour", &Photometric { brightness: 0.15, contrast: 0.35, saturation: 0.5, ..none.clone() });
        time("noise", &Photometric { noise: 0.04, ..none.clone() });
        time("blur (always)", &Photometric { blur: 1.0, ..none.clone() });
    }

    let files: Vec<Vec<u8>> = pick.iter().map(|&i| std::fs::read(ds.samples[i].path(&ds.dir)).unwrap()).collect();
    let t = Instant::now();
    let imgs: Vec<_> = pick.iter().zip(&files).map(|(&i, b)| decode(b, &ds.samples[i]).unwrap()).collect();
    let decode_ms = t.elapsed().as_secs_f64() * 1e3 / pick.len() as f64;
    let t = Instant::now();
    for (k, (&i, img)) in pick.iter().zip(&imgs).enumerate() {
        prepare(&ds.samples[i], img, &mut Rng::new(k as u64)).unwrap();
    }
    let prep_ms = t.elapsed().as_secs_f64() * 1e3 / pick.len() as f64;
    // The same items without augmentation: the resample alone, so the difference is the photometric pass.
    let t = Instant::now();
    for (&i, img) in pick.iter().zip(&imgs) {
        let s = &ds.samples[i];
        if is_scene {
            scene(img, &s.objects, 640, None).unwrap();
        } else if let Some(o) = s.objects.iter().find(|o| o.text.is_some()) {
            line(img, &o.corners(), 192, 48, None).unwrap();
        }
    }
    let plain_ms = t.elapsed().as_secs_f64() * 1e3 / pick.len() as f64;
    println!("{kind}: decode {decode_ms:.2} ms/item, prepare {prep_ms:.2} ms/item, of which the resample alone {plain_ms:.2} (single thread, {} items, mean source {}x{})", pick.len(), imgs.iter().map(|i| i.width() as usize).sum::<usize>() / imgs.len(), imgs.iter().map(|i| i.height() as usize).sum::<usize>() / imgs.len());

    let prepare: Arc<Prepare<usize>> = Arc::new(prepare);
    for workers in [1usize, 4, 8, 16] {
        let mut stream = Stream::new(ds.clone(), train.clone(), StreamOptions { seed: 1, start: 0, workers, prefetch: 64, shuffle: true }, prepare.clone()).unwrap();
        stream.batch(workers * 2).unwrap();
        let t = Instant::now();
        let n = (workers * 24).max(96);
        stream.batch(n).unwrap();
        println!("  {workers:2} workers: {:.0} items/s", n as f64 / t.elapsed().as_secs_f64());
    }
}
