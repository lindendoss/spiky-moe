#!/usr/bin/env python3
"""Offline A4g64 (affine 4-bit, group_size=64) packer for Sushi Cooler DFlash2 drafters.

Converts dense BF16/FP16 DFlash2 drafter checkpoints (e.g. TensorFold/NemoChonk-Nano-95B-A7B-DFlash2
or incoai/Qwen4-35B-A3B-DFlash2) into compact A4g64 weights compatible with Sushi Cooler's
precompiled `sushi_dflash_a4_wide` Metal kernel (~2.5x smaller on disk, ~1.7x faster draft_ms,
100% lossless target verification).

Usage:
    uv run --with mlx --with safetensors python3 scripts/pack_dflash2_a4g64.py \
        --src /path/to/DFlash2-BF16 \
        --dst /path/to/DFlash2-A4g64
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import mlx.core as mx


def should_quantize(name: str, arr: mx.array) -> bool:
    if arr.ndim != 2:
        return False
    if arr.shape[1] % 64 != 0 or arr.shape[0] < 64:
        return False
    low = name.lower()
    if any(skip in low for skip in ("norm", "embed", "lm_head", "conv", "bias")):
        return False
    return name.endswith(".weight")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=64)
    args = ap.parse_args()

    args.dst.mkdir(parents=True, exist_ok=True)
    for f in args.src.iterdir():
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy2(f, args.dst / f.name)

    shards = sorted(args.src.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"No .safetensors files found in {args.src}")

    q_count = 0
    for shard in shards:
        weights = mx.load(str(shard))
        out: dict[str, mx.array] = {}
        for k, v in weights.items():
            if should_quantize(k, v):
                qw, scales, biases = mx.quantize(v, group_size=args.group_size, bits=args.bits)
                base = k[: -len(".weight")]
                out[f"{base}.weight"] = qw
                out[f"{base}.scales"] = scales
                out[f"{base}.biases"] = biases
                q_count += 1
            else:
                out[k] = v
        mx.save_safetensors(str(args.dst / shard.name), out)

    cfg_path = args.dst / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        cfg["quantization"] = {"bits": args.bits, "group_size": args.group_size, "mode": "affine"}
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    print(f"Packed {q_count} linear layers to A{args.bits}g{args.group_size} in {args.dst}")


if __name__ == "__main__":
    main()
