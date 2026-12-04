<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# yolov8 - roadmap

Scope: YOLOv8 detector (`crates/yolov8`).

From-scratch anchor-free YOLO detector (CSP backbone, PAN-FPN neck, decoupled
DFL head), byte-compatible with the canonical yolov8n checkpoint format, with
the full serving contract (capability, residency, batching, D-Bus, example)
implemented.

## Status

Int8 forward on CUDA (opt-in). `Yolo::enable_int8(yolov8::calib::calibrate_int8(..))`: the eval forward's conv units run a dp4a implicit GEMM over
per-output-channel int8 weights (BatchNorm folded) and per-tensor int8 activations, int32 sums dequantised and
activated in the epilogue (`cu/conv2d_i8.cu`, gated by `gpu-core/tests/conv2d_i8_native.rs`). fp32 stays the
default; the stem and the head's final 1x1 projections stay fp32. Measured on a P40 (batch 1, 640x640 input):
the 56 served convolutions take 2.7 ms against 5.1 ms fp32 (`tests/conv_yolov8n_bench.rs`), and with the per-unit
activation quantiser 3.4 ms. Accuracy is reported by `tests/int8_accuracy.rs`; calibration to the 99.9999th
percentile averaged over the images beats the extremes over the set (box IoU against the fp32 detections 0.980
against 0.956 on held-out plate photos).

`--freeze-backbone` freezes the backbone and neck (`Yolo::freeze_backbone`: no gradients, BatchNorm running
statistics held), tested in `finetune.rs`.

## Needs a GPU run or hardware

- A representative, full-resolution calibration set for NPU INT8 quantization (the default set is synthetic and
  low-resolution).
- Reference-framework parity and live NPU hardware tests running by default instead of opt-in only: the
  environment that gates this project has no reference framework, GPU or NPU by default.

## Not started (outside this release)

- Quantise in the producer's epilogue instead of a pass per consumer, and concatenate in int8: a unit's output is
  written once as the int8 words each consumer reads (its own scale), removing the quantiser launch and the f32
  round trip of every unit whose consumers are all int8 (about 0.5 ms of the forward).
- The conv kernel reaches about 15 % of the dp4a roof on the big maps: early layers are bound by the f32 output
  they write, the head's 3x3 units by the 128 x 80 channel tile that wastes 37 % at Cout = 80.
- The head's final projections (6 units, 0.26 ms) and the stem (0.15 ms) on int8, once their accuracy cost is
  measured separately.
- `Yolo::enable_int8` snapshots each unit's weights at its first eval forward, so a weight changed afterwards needs
  int8 enabled again; refresh it on a weight write instead.
