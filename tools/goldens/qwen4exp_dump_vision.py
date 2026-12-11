#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for proving that a served vision-language model reads pictures and video
# exactly as its official implementation does, on the real released weights, for its clients. If your team needs
# expertise in multimodal preprocessing, vision towers and rotary position parity then you can procure our services by
# sending an email to info@swedishembedded.com.

"""Reference goldens for the vision path of Qwen/Qwen4-35B-A3B, on the real weights, in fp32 on the CPU.

One picture and one short clip (deterministic synthetic fixtures, written under `--fixtures` and read back from the
PNG files so the reference and the Rust test decode the same bytes) go through the release's own processor
(`hf-qwen4/processing_qwen4.py` with the image and video processors of the pinned Transformers) and the reference
vision tower (`Qwen4MoeVisionModel` on the `model.visual.*` tensors `qwen4exp_fetch_vision.py` fetched). Per case the
dump holds:

  * the processor's patches and `grid_thw`;
  * the tower's tap after every block (`blocks.<i>.out`) and the merger's rows (`merger.out`, the decoder-width rows spliced into the text);
  * the chat prompt's ids with one placeholder per visual, the processor's expanded ids (the video timestamps and
    per-frame markers included), `mm_token_type_ids` and the reference's three-axis rotary positions;
  * the first four layers of the real text model (the slice `qwen4exp_dump_real_slice.py` fetched) run on the
    spliced embeddings with those positions: every tap `qwen4exp_dump_real.py` records, the mixer read of every row
    and the logits of the last `LOGIT_ROWS` rows.

The slice's sparse PLE table holds only the rows the earlier prompts hash to; the rows the new prompts hash to are
fetched into it by range request first (the PLE hash reads the placeholder token ids, as the reference does).

Run in the golden venv on the CPU; torchvision and Pillow (not part of the venv) are read from `--extra-site`:

    python -I tools/goldens/qwen4exp_dump_vision.py --ref <qwen4exp resources dir> --extra-site <dir with torchvision, PIL>
        [--vision <dir>] [--slice <dir>] [--out testdata/golden/qwen4exp/vision] [--fixtures <dir>]
"""

import argparse
import concurrent.futures
import importlib.util
import json
import os
import sys
import time
import types
from unittest import mock

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EXTRA_SITE = sys.argv[sys.argv.index("--extra-site") + 1] if "--extra-site" in sys.argv else None
if EXTRA_SITE:
    sys.path.append(EXTRA_SITE)

import numpy as np  # noqa: E402
import safetensors  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
import transformers.dynamic_module_utils as dynamic_modules  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoProcessor  # noqa: E402
from transformers.models.qwen4_moe import modeling_qwen4_moe as ref  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig  # noqa: E402

import qwen4exp_dump_real as real  # noqa: E402
import qwen4exp_dump_real_slice as S  # noqa: E402
from golden_source import sha256_of, source_block  # noqa: E402

VISION_PREFIX = "model.visual."
LOGIT_ROWS = 24
VIDEO_FPS = 2.0
VIDEO_FRAMES = 7  # odd on purpose: the last frame is repeated to fill the final temporal patch
IMAGE_SIZE = (120, 90)  # (width, height)
FRAME_SIZE = (80, 56)
QUESTIONS = {"image": "What is shown in the picture?", "video": "What happens in the clip?"}


def pattern(width, height, seed):
    """A deterministic RGB test card: gradients, a high-frequency stripe field and a disc that moves with `seed`."""
    y, x = np.mgrid[0:height, 0:width]
    red = (x * 255 // max(width - 1, 1) + seed * 7) % 256
    green = (y * 255 // max(height - 1, 1)) % 256
    blue = ((x * 3 + y * 5 + seed * 31) % 97) * 255 // 96
    img = np.stack([red, green, blue], -1).astype(np.uint8)
    cx, cy, radius = width // 3 + seed * 5, height // 2, min(width, height) // 4
    img[(x - cx) ** 2 + (y - cy) ** 2 < radius * radius] = [230, 40 + seed * 10, 40]
    return img


def write_fixtures(directory):
    os.makedirs(directory, exist_ok=True)
    Image.fromarray(pattern(*IMAGE_SIZE, 0)).save(os.path.join(directory, "image.png"))
    for i in range(VIDEO_FRAMES):
        Image.fromarray(pattern(*FRAME_SIZE, i)).save(os.path.join(directory, f"frame_{i}.png"))


def load_processor(ref_dir):
    # The release's tokenizer module imports `xgrammar` inside a method that nothing here calls; the dynamic-module
    # import scan would still refuse the file for it.
    with mock.patch.object(dynamic_modules, "check_imports", lambda _file: []):
        return AutoProcessor.from_pretrained(os.path.join(ref_dir, "hf-qwen4"), trust_remote_code=True)


def load_tower(vision_dir):
    config = Qwen4MoeConfig.from_pretrained(vision_dir).vision_config
    config._attn_implementation = "eager"
    with torch.device("meta"):
        tower = ref.Qwen4MoeVisionModel(config)
    tower.to_empty(device="cpu")
    tower.rotary_emb = ref.Qwen4MoeVisionRotaryEmbedding(config)  # a non-persistent buffer: not in the checkpoint
    tower.requires_grad_(False)
    state = {}
    with safe_open(os.path.join(vision_dir, "model.safetensors"), framework="pt", device="cpu") as f:
        for name in f.keys():
            assert name.startswith(VISION_PREFIX), name
            state[name[len(VISION_PREFIX):]] = f.get_tensor(name).float()
    result = tower.load_state_dict(state, strict=False)
    assert not result.missing_keys and not result.unexpected_keys, result
    return tower.float().eval(), config


class TowerTaps:
    """Records the tower's intermediate tensors while the hooks are installed (`close` removes them)."""

    def __init__(self, tower):
        self.taps = {}
        self.handles = [tower.merger.register_forward_hook(lambda _m, _i, out: self.put("merger.out", out))]
        for i, block in enumerate(tower.blocks):
            self.handles.append(block.register_forward_hook(lambda _m, _i, out, i=i: self.put(f"blocks.{i}.out", out)))

    def put(self, name, tensor):
        self.taps[name] = tensor.detach().float().clone().contiguous()

    def close(self):
        for handle in self.handles:
            handle.remove()


def run_tower(tower, pixels, grid_thw):
    taps = TowerTaps(tower)
    try:
        with torch.no_grad():
            out = tower(pixels.float(), grid_thw=grid_thw)
    finally:
        taps.close()
    assert torch.equal(out.pooler_output, taps.taps["merger.out"])
    return taps.taps


def rope_positions(vision_config, input_ids, mm_token_type_ids, image_grid_thw, video_grid_thw):
    """The reference's `Qwen4MoeModel.get_rope_index`, called on a stand-in carrying the two members it reads."""
    stand_in = types.SimpleNamespace(
        config=types.SimpleNamespace(vision_config=vision_config),
        get_vision_position_ids=lambda *a, **k: ref.Qwen4MoeModel.get_vision_position_ids(None, *a, **k),
    )
    positions, _ = ref.Qwen4MoeModel.get_rope_index(stand_in, input_ids, mm_token_type_ids, image_grid_thw, None if video_grid_thw is None else video_grid_thw.clone())
    return positions


def extend_ple_rows(ref_dir, slice_dir, token_lists):
    """Fetch into the slice's sparse PLE table the rows `token_lists` hash to that it does not hold yet."""
    ids, _, padded_rows = S.hashed_ids(ref_dir, token_lists)
    meta_path = os.path.join(slice_dir, "ple-rows.json")
    meta = json.load(open(meta_path))
    have = set(meta["rows"])
    missing = sorted({r for per_prompt in ids.values() for token in per_prompt for r in token} - have)
    if not missing:
        return 0
    manifest = json.load(open(os.path.join(ref_dir, "manifest", "safetensors-tensors.json")))
    table = sorted((t for t in manifest["tensors"] if ".ngram_embedding.shard_" in t["name"] and t["name"].startswith("model.language_model.layers.1.")), key=lambda t: int(t["name"].split("shard_")[1].split(".")[0]))
    assert len(table) == 128
    hub = S.Hub()
    shard_rows, row_bytes = meta["shard_rows"], meta["row_bytes"]
    starts = {f: hub.header(f)[0] for f in sorted({t["shard"] for t in table})}
    path = os.path.join(slice_dir, S.TABLE_FILE)
    with open(path, "rb") as f:
        (n,) = np.frombuffer(f.read(8), dtype="<u8")
    data_start = 8 + int(n)
    shard_bytes = table[0]["data_offsets"][1] - table[0]["data_offsets"][0]
    jobs = []
    for r in missing:
        k, row = divmod(r, shard_rows)
        t = table[k]
        jobs.append((t["shard"], starts[t["shard"]] + t["data_offsets"][0] + row * row_bytes, row_bytes, data_start + k * shard_bytes + row * row_bytes))
    fd = os.open(path, os.O_WRONLY)
    with concurrent.futures.ThreadPoolExecutor(S.WORKERS) as pool:
        for job, data in zip(jobs, pool.map(lambda j: hub.read(j[0], j[1], j[2]), jobs)):
            os.pwrite(fd, data, job[3])
    os.close(fd)
    meta["rows"] = sorted(have | set(missing))
    json.dump(meta, open(meta_path, "w"))
    return len(missing)


class SplicedRun(real.Dump):
    """The slice's text model on `inputs_embeds` and explicit positions, the PLE hash reading the placeholder ids."""

    def run_spliced(self, name, ids, embeds, positions):
        self.phase = name
        self.put("tokens", torch.tensor([ids]))
        self.put("embed_tokens.out", embeds)
        with torch.no_grad():
            hidden = self.model(inputs_embeds=embeds, position_ids=positions, ple_input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state
            head = self.dense.get_tensor("lm_head.weight").float()
            logits = hidden @ head.T
            del head
        self.put("logits", logits[:, -LOGIT_ROWS:])
        self.phase = None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", required=True, help="qwen4exp resources dir (reference/, hf-qwen4/, slice4/, vision/)")
    ap.add_argument("--extra-site", help="a directory holding torchvision and Pillow")
    ap.add_argument("--vision", help="the fetched vision directory (default <ref>/vision)")
    ap.add_argument("--slice", help="the text slice directory (default <ref>/slice4)")
    ap.add_argument("--out", default=os.path.join("testdata", "golden", "qwen4exp", "vision"))
    ap.add_argument("--fixtures", default=os.path.join("crates", "qwen4exp", "tests", "fixtures", "vision"))
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    vision_dir = args.vision or os.path.join(args.ref, "vision")
    slice_dir = args.slice or os.path.join(args.ref, "slice4")
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    write_fixtures(args.fixtures)
    image = Image.open(os.path.join(args.fixtures, "image.png")).convert("RGB")
    frames = np.stack([np.asarray(Image.open(os.path.join(args.fixtures, f"frame_{i}.png")).convert("RGB")) for i in range(VIDEO_FRAMES)])
    clip = torch.from_numpy(frames).permute(0, 3, 1, 2)

    processor = load_processor(args.ref)
    tower, vision_config = load_tower(vision_dir)
    vcfg = Qwen4MoeConfig.from_pretrained(vision_dir)

    cases = {}
    for kind, visual_type in (("image", "image"), ("video", "video")):
        messages = [{"role": "user", "content": [{"type": visual_type}, {"type": "text", "text": QUESTIONS[kind]}]}]
        single = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        single = single["input_ids"] if hasattr(single, "keys") else single
        if kind == "image":
            batch = processor(input_ids=single, images=[image], return_tensors="pt")
            pixels, grid = batch["pixel_values"], batch["image_grid_thw"]
            image_grid, video_grid = grid, None
        else:
            metadata = transformers.video_utils.VideoMetadata(total_num_frames=VIDEO_FRAMES, fps=VIDEO_FPS, frames_indices=list(range(VIDEO_FRAMES)))
            batch = processor(input_ids=single, videos=[clip], video_metadata=[metadata], do_sample_frames=False, return_tensors="pt")
            pixels, grid = batch["pixel_values_videos"], batch["video_grid_thw"]
            image_grid, video_grid = None, grid
        expanded = batch["input_ids"]
        mm_types = batch["mm_token_type_ids"]
        assert int(grid[0].prod()) == pixels.shape[0]
        t1 = time.time()
        taps = run_tower(tower, pixels, grid)
        print(f"{kind}: grid {grid.tolist()}, {pixels.shape[0]} patches, {expanded.shape[1]} prompt tokens, tower {time.time() - t1:.1f} s")
        positions = rope_positions(vcfg.vision_config, expanded, mm_types, image_grid, video_grid)
        cases[kind] = {"pixels": pixels, "grid": grid, "taps": taps, "single": single, "expanded": expanded, "mm_types": mm_types, "positions": positions, "text": processor.tokenizer.decode(expanded[0].tolist())}

    # The slice's PLE rows for the spliced prompts.
    fetched = extend_ple_rows(args.ref, slice_dir, {k: c["expanded"][0].tolist() for k, c in cases.items()})
    print(f"PLE rows fetched into the slice: {fetched}")

    dump = SplicedRun(args.ref, slice_dir, args.threads)
    embedding = dump.model.embed_tokens
    dump.materialise(embedding, real.PREFIX + "embed_tokens.")
    out = {}
    for kind, c in cases.items():
        ids = c["expanded"][0].tolist()
        merged = c["taps"]["merger.out"]
        placeholder = vcfg.image_token_id if kind == "image" else vcfg.video_token_id
        with torch.no_grad():
            embeds = embedding(c["expanded"])
        mask = (c["expanded"] == placeholder).unsqueeze(-1).expand_as(embeds)
        assert int(mask.sum()) == merged.numel(), (int(mask.sum()), merged.numel())
        embeds = embeds.masked_scatter(mask, merged)
        dump.run_spliced(kind, ids, embeds, c["positions"])
        for name, tensor in c["taps"].items():
            out[f"{kind}/{name}"] = tensor
        out[f"{kind}/pixels"] = c["pixels"].float()
        out[f"{kind}/grid_thw"] = c["grid"].float()
        out[f"{kind}/ids_single"] = torch.tensor(c["single"]).float()
        out[f"{kind}/ids"] = c["expanded"][0].float()
        out[f"{kind}/mm_token_type_ids"] = c["mm_types"][0].float()
        out[f"{kind}/position_ids"] = c["positions"][:, 0, :].float()
    for key, tensor in dump.taps.items():
        kind, stage = key.split("/", 1)
        if tensor.is_floating_point():
            out[f"{kind}/spliced/{stage}"] = tensor
        elif int(tensor.abs().max()) < real.F32_EXACT:
            out[f"{kind}/spliced/{stage}"] = tensor.float()  # exact in f32
        else:
            # Hashed row ids reach 1.6e8, past f32's exact integers: two exact halves, as the slice dump writes them.
            assert int(tensor.min()) >= 0, key
            out[f"{kind}/spliced/{stage}.hi"] = (tensor >> 24).float()
            out[f"{kind}/spliced/{stage}.lo"] = (tensor & 0xFFFFFF).float()

    out = {k: v.contiguous() for k, v in out.items()}
    path = os.path.join(args.out, "qwen4exp_vision.safetensors")
    save_file(out, path)
    manifest = {
        "tensors": {k: list(v.shape) for k, v in sorted(out.items())},
        "cases": {
            "image": {"fixture": "image.png", "questions": QUESTIONS["image"], "text": cases["image"]["text"]},
            "video": {"fixtures": [f"frame_{i}.png" for i in range(VIDEO_FRAMES)], "fps": VIDEO_FPS, "frames_indices": list(range(VIDEO_FRAMES)), "sampling": "none (the frames are given; sampling at two frames per second is the processor's)", "questions": QUESTIONS["video"], "text": cases["video"]["text"]},
        },
        "logit_rows": LOGIT_ROWS,
        "run": {"threads": args.threads, "dtype": "float32", "seconds": round(time.time() - t0), "attn_implementation": "eager"},
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__, "safetensors": safetensors.__version__, "numpy": np.__version__},
        "reference_sha256": sha256_of(os.path.join(args.ref, "reference", "transformers-v5.26.0", "modeling_qwen4_moe.py")),
        "tap_file": {"sha256": sha256_of(path)},
        "source": source_block(
            checkpoint=f"{S.REPO}@{S.REVISION} (the vision tower, plus the first {S.LAYERS} text layers, embeddings and lm_head for the spliced runs)",
            files=[os.path.join(vision_dir, "model.safetensors")],
            identity={
                "depth": vision_config.depth,
                "hidden_size": vision_config.hidden_size,
                "intermediate_size": vision_config.intermediate_size,
                "num_heads": vision_config.num_heads,
                "patch_size": vision_config.patch_size,
                "temporal_patch_size": vision_config.temporal_patch_size,
                "spatial_merge_size": vision_config.spatial_merge_size,
                "num_position_embeddings": vision_config.num_position_embeddings,
                "out_hidden_size": vision_config.out_hidden_size,
            },
        ),
    }
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=2)
    print(f"wrote {path} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
