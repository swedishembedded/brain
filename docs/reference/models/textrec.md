<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
-->

# Text-line recognition (textrec)

Reads the text of a cropped line - a number plate, a label, a meter, a serial
number - with a compact fully convolutional network trained with connectionist
temporal classification (CTC). There is no released checkpoint to import: a
recognizer is trained in brain on the text lines of your own
`vision.dataset/v1` directory, then served, fine-tuned and evaluated by the
same architecture. Three families share one training loop, so the size and
speed of the reader is a flag:

| `--arch` | Trunk |
|---|---|
| `crnn` (default) | VGG-style dense 3x3 conv stacks (CRNN's trunk without the recurrent layer) |
| `mixer` | ConvNeXt-style mixing: a patch stem, then 7x7 depthwise, LayerNorm and inverted-bottleneck residual blocks |
| `lcnet` | depthwise-separable blocks with hard-swish: the smallest and cheapest |

Each family keeps width resolution (one CTC frame per four input columns),
pools the height away and ends in a 1x1 classifier. Its detector sibling for
whole images is [`textspot`](textspot.md), which pairs a detector with a
recognizer.

## Support

| Capability | Supported |
|---|---|
| Inference               | [x] |
| Training from scratch   | [x] |
| Fine-tuning             | [x] |
| CLI                     | [x] |
| Served training         | [x] |
| Constrained decoding    | [x] (library; `textspot` exposes it as `--grammar`) |

## Getting the weights

There is nothing to download: `train` writes the checkpoint, a `.safetensors`
file whose header carries the recognizer's config (family, input geometry,
alphabet). Any such file in the model store satisfies the `weights` role and
is found by scanning; `--weights FILE` names one outright for a one-shot
command, and `brain serve --pin textrec.weights=FILE` pins it for the server.
`train` needs no checkpoint.

## Running it

```bash
brain caps textrec

# train from fresh weights on the text lines of a dataset
brain textrec train --data lines/ --save out/rec.safetensors --arch lcnet --seed $RANDOM

# continue training a checkpoint; its family, geometry and alphabet are kept
brain textrec finetune --weights out/rec.safetensors --data more/ --save out/tuned.safetensors

# exact-match accuracy and character error rate on a split
brain textrec eval --weights out/rec.safetensors --data lines/ --split val

# read an image
brain textrec recognize --weights out/rec.safetensors --in image=plate.png --json
```

- **`recognize`** - required `image` input; optional `regions`, `beam`.
  Returns, per region in order, `{text, confidence, char_conf}`; `confidence`
  is the least confident character. `regions` is a JSON array of boxes
  `[x, y, w, h]` or four corners `[[x,y],...]` clockwise from the top-left
  (at most 256); each region is rectified to the recognizer's input. Empty
  `regions` reads the whole image as one line.
- **`train`** - from fresh weights. Required `data` and `save`. Streams
  progress, is cancellable and keeps the checkpoint with the best validation
  exact-match accuracy (lowest character error rate on ties) of the dataset's
  `val` split.
- **`finetune`** - the same parameters except `arch`, `height`, `width` and
  `charset`, which are the checkpoint's own.
- **`eval`** - reads every text line of a split and scores exact-match
  accuracy and character error rate; the `readings` output is JSONL (sample,
  object, truth, predicted, confidence).

`train` and `finetune` take `--activations keep|recompute`: `recompute` keeps
only each unit's input and rebuilds its intermediates in the backward, for the
same gradients at lower memory. The same training is reachable as a served
job (see [Served training](../../guides/training/served-training.md)).

## Options

| Param | Applies to | Effect |
|---|---|---|
| `beam` | `recognize`, `eval` | prefix beam width, 1 to 64; 1 is greedy |
| `regions` | `recognize` | boxes or quads to read (default: the whole image) |
| `arch` | `train` | `crnn`, `mixer` or `lcnet` |
| `height`, `width` | `train` | input size, multiples of four (frames = width / 4) |
| `charset` | `train` | the alphabet; empty uses every character of the training lines |
| `steps`, `batch`, `lr`, `wd`, `warmup` | `train`, `finetune` | AdamW with linear warm-up and cosine decay |
| `eval_every` | `train`, `finetune` | steps between validations; 0 validates at the end only |
| `augment`, `workers`, `seed` | `train`, `finetune` | augmentation, decode threads, seed |
| `split`, `batch`, `misread_dir` | `eval` | the split, lines per forward, where to write each misread line as the recognizer saw it |

`dataset`, `save` and `misread_dir` paths are on the serving machine.

## Constrained decoding

A positional grammar - alternatives of `L` (letter), `N` (digit) and `A`
(either), separated by `|`, for example `LLLNNNN|LLLNLNN` for a grey or
Mercosur plate - restricts the CTC beam search so that a class is allowed
only while some alternative still fits and a reading is accepted only when it
fits one whole. It is part of the library (`textrec::grammar`) and is passed
by [`textspot`](textspot.md) as `--grammar`.

## Readout editing

`textrec::edit` builds the readout rows of a set of lines (a preserved line
gives each frame's readout input; an edited line also gives the class each
frame should emit, from the best CTC alignment to its true label) that the
model-independent readout edit of `modelopt` solves for a new 1x1 classifier
weight. Only that weight changes.

## Verification

- `textrec/tests/parity.rs::every_family_steps_like_the_cpu_at_its_training_geometry`
  - a training step on the accelerator gives the same loss and the same
  gradient of every parameter as the CPU reference for each family at its
  training geometry.
- `textrec/tests/learn.rs::every_architecture_overfits_a_few_lines_and_keeps_its_best_checkpoint`
  - every family overfits a few synthetic lines, keeps its best checkpoint and
  reads the lines back after a reload.
- `textrec/src/caps.rs` unit tests - region parsing and the manifest's four
  actions.

Run them on a card with `cargo test -p brain-textrec --test parity -- --device
gpu0 --backend cuda` (the CPU without a device). `tests/perf.rs` is an
ignored profiling harness, not a check.
