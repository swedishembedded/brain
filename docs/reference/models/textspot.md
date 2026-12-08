<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
-->

# Text spotting (textspot)

Reads every piece of text - a number plate, a label, a code - in a whole
image: a YOLO-family detector finds the text regions, each box is rectified
into the input of a [`textrec`](textrec.md) CTC recognizer, and the recognizer
reads it. Both models stay resident on one card as one pipeline, and every
stage is timed after its results reached the host, so the timings include the
device work. There is no checkpoint of its own: it is assembled from a detector
and a recognizer you trained.

## Support

| Capability | Supported |
|---|---|
| Inference               | [x] |
| Training from scratch   | [ ] (train the [detector](yolov8/readme.md) and the [recognizer](textrec.md) separately) |
| CLI                     | [x] |
| Dataset scoring         | [x] |

## Getting the weights

Two roles, both filled from the model store by scanning checkpoint headers: a
`.safetensors` whose card family is `yolo` is the `detector`, one whose
family is `textrec` is the `recognizer`. Both must be present. Name them
outright with `--detector FILE` and `--recognizer FILE`, or pin them for the
server with `brain serve --pin textspot.detector=FILE --pin
textspot.recognizer=FILE`.

## Running it

```bash
brain caps textspot

# read the plates of one image
brain textspot read --detector out/yolo.safetensors --recognizer out/rec.safetensors \
    --in image=car.png --grammar 'LLLNNNN|LLLNLNN' --beam 8 --json

# read a whole split of a dataset, with per-stage latency
brain textspot read_dataset --detector out/yolo.safetensors --recognizer out/rec.safetensors \
    --data plates/ --split test --predictions out/preds.jsonl
```

- **`read`** - required `image` input; returns a JSON array of
  `{box: [x, y, w, h], score, text, text_score, char_conf, grammatical}` and
  the per-stage timings in milliseconds.
- **`read_dataset`** - reads every image of a split of a `vision.dataset/v1`
  directory (default `test`) into a predictions JSONL, one line per image with
  its id, its regions with texts and scores, and its stage timings, and
  returns mean, p50, p95, p99 and max per stage (detect, rectify, recognize,
  total). `warmup` images (default 3) are read first and left out of the
  timing. Both actions are cancellable.

## Options

| Param | Effect |
|---|---|
| `conf` | detector confidence threshold (default 0.25) |
| `iou` | detector NMS IoU threshold (default 0.45) |
| `beam` | prefix beam width, 1 to 64; 1 is greedy |
| `pad` | each box grows by this fraction of its height on every side before it is read |
| `grammar` | decode under a positional grammar: alternatives of `L`, `N`, `A` separated by `\|`; empty reads freely |
| `pick` | with several recognizers: a grammatical reading first, then `min_confidence` (default) or `log_probability` |

The library's `Reader::load_ensemble` loads one detector with several
recognizers on one card; each region is read by all of them and `pick`
chooses the reading kept.

## Scoring

`textspot::score` scores a predictions file (what `read_dataset` writes)
against the truth split of the dataset. Predictions are matched one to one to
truth objects, greedily by descending score at the IoU threshold; it reports
detection recall and precision, mAP50, and the end-to-end recall (the share of
truth objects with text whose match reads it exactly, after uppercasing and
dropping spaces, `-` and `.`), overall and per `meta.region`, with every miss
and misread listed and each timing stage's percentiles.

## Verification

- `textspot/tests/reader.rs::a_detector_and_a_recognizer_read_an_image_together`
  - a detector and a recognizer load onto one device and read an image end to
  end, one reading per detection with box, scores and text, under a grammar
  when one is given, every stage timed.
- `textspot/tests/reader.rs::an_ensemble_keeps_the_best_members_reading_per_plate`
  - with several recognizers the kept reading is chosen per plate.
- `textspot/tests/score.rs` - the scorer's spec: perfect predictions score
  perfectly after text normalisation, missing predictions are misses,
  failures are classified, the IoU threshold decides matches, mAP50 uses
  101-point interpolation, bad predictions are errors and other splits are
  ignored.

Run on a card with `cargo test -p brain-textspot --test reader -- --device
gpu0 --backend cuda` (the CPU without a device).
