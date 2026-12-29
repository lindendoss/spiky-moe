#!/usr/bin/env python3
"""Build DeepSeek-V4.1-Flash-1214-Uncensored-Sushi-STQ-2.7bpw (v2) OBD-288 + 7:7:4 TP3 Ranks.

Pipeline (read-only on source checkpoint, safe alongside live serving):
  1. Stage 1 (OpenUncensored 6-bit Trunk Bake):
     Applies OpenUncensored's rank-2 projection edit (edit.safetensors + bake_report.json)
     directly onto v2's 6-bit spec1-w15 trunk tensors via native Metal `bento dequant/quant`,
     preserving v2's full 6-bit trunk KLD upgrade and 100% of untouched tensor bytes.
  2. Stage 2 (Yann LeCun OBD-288 Prune + Asymmetric 7:7:4 TP3 Preslice):
     Uses exact SHA-256 BF16 router fingerprint bijection from obd_v2_cluster_plan.json to prune
     384 -> 288 experts/layer (rescuing late-layer super-experts), permutes gate.{weight,bias,bias_vl}
     deterministically, and preslices routed experts into 7:7:4 (18 grains) with 16 KiB trellis_pm
     Metal mmap alignment for 3-Mac asymmetric clusters (e.g., 64 + 64 + 48 GB).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC_V2 = Path.home() / "models/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw-v2"
EDIT_DIR = Path.home() / "models/uncensor_1214"
OBD_PLAN = Path.home() / "models/obd_v2_cluster_plan.json"
UNC_TRUNKS_DIR = Path.home() / "models/obd_v2_unc_trunks"
OUT_ROOT = Path.home() / "models/obd_v2_tp3"
BENTO_BIN = Path(shutil.which("bento") or (Path.home() / ".local/share/sushi-v1.11.2-combo/bento"))

PAGE = 16384
GRAINS = 18
RANK_SPLITS = {
    0: (0, 7),
    1: (7, 14),
    2: (14, 18),
}

TORCH_DTYPES = {
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "U16": torch.uint16,
    "U8": torch.uint8,
    "I16": torch.int16,
    "I32": torch.int32,
}
NP_DTYPES = {
    "U8": np.uint8,
    "U16": np.uint16,
    "I16": np.int16,
    "F16": np.float16,
    "BF16": np.uint16,
    "F32": np.float32,
    "U32": np.uint32,
    "I32": np.int32,
}


def read_st_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hl).decode("utf-8"))
    return hdr, 8 + hl


def read_tensor_bytes(path: Path, data_start: int, info: dict) -> bytes:
    o0, o1 = info["data_offsets"]
    with path.open("rb") as f:
        f.seek(data_start + o0)
        return f.read(o1 - o0)


def bytes_to_tensor(raw: bytes, info: dict) -> torch.Tensor:
    return torch.frombuffer(bytearray(raw), dtype=TORCH_DTYPES[info["dtype"]]).reshape(info["shape"]).clone()


def router_fps(trunk_path: Path, li: int) -> tuple[list[str], bytes]:
    raw = trunk_path.read_bytes()
    hl = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8 + hl])
    off = 8 + hl
    k = f"layers.{li}.ffn.gate.weight"
    s0, s1 = hdr[k]["data_offsets"]
    n_e = hdr[k]["shape"][0]
    graw = raw[off + s0:off + s1]
    rb = (s1 - s0) // n_e
    fps = [hashlib.sha256(graw[e * rb:(e + 1) * rb]).hexdigest()[:16] for e in range(n_e)]
    return fps, raw


def parse_groups(hdr: dict, li: int, expected_experts: int) -> list[dict]:
    prefix = f"model.layers.{li}.mlp.switch_mlp."
    gids = sorted({
        int(k[len(prefix):].split(".")[1][1:])
        for k in hdr
        if k.startswith(prefix) and k.endswith(".trellis_pm") and k[len(prefix):].split(".")[1].startswith("g")
    })
    groups = []
    base = 0
    for g in gids:
        projs = {}
        cnt = None
        rates = []
        for proj in ("gate_proj", "up_proj", "down_proj"):
            pinfo = {}
            for part in ("trellis_pm", "suh", "svh"):
                meta = hdr[f"{prefix}{proj}.g{g}.{part}"]
                sh = meta["shape"]
                s0, s1 = meta["data_offsets"]
                cnt = sh[0] if cnt is None else cnt
                pinfo[part] = {
                    "dtype": meta["dtype"],
                    "shape": sh,
                    "s0": s0,
                    "s1": s1,
                    "per_e": (s1 - s0) // cnt,
                }
                if part == "trellis_pm":
                    rates.append(sh[-1])
            projs[proj] = pinfo
        groups.append({"g": g, "base": base, "count": cnt, "rates": tuple(rates), "projs": projs})
        base += cnt
    assert base == expected_experts, f"L{li}: group sum {base} != {expected_experts}"
    return groups


def locate_expert(groups: list[dict], eid: int) -> tuple[dict, int]:
    for g in groups:
        if g["base"] <= eid < g["base"] + g["count"]:
            return g, eid - g["base"]
    raise ValueError(eid)


def slice_axis_for_key(key: str) -> int | None:
    """Exact replica of sushi src/expert_store.zig (pair_major=True)."""
    if ".down_proj." in key:
        if key.endswith(".trellis_pm"):
            return 2
        if key.endswith(".suh"):
            return 1
        return None
    if ".gate_proj." in key or ".up_proj." in key:
        if key.endswith(".trellis_pm"):
            return 1
        if key.endswith(".svh"):
            return 1
        return None
    return None


def write_aligned_safetensors(
    out_path: Path,
    meta: dict,
    tensors: list[tuple[str, str, list[int], bytes, bool]],
    li: int,
) -> None:
    data_start = PAGE
    for _ in range(8):
        out_hdr: dict = {"__metadata__": meta}
        chunks: list[bytes] = []
        cur = 0
        pad_i = 0
        for k, dt, sh, payload, align_page in tensors:
            if align_page:
                rem = (data_start + cur) % PAGE
                if rem != 0:
                    pad_n = PAGE - rem
                    out_hdr[f"__pad__.model-layer-{li:02d}.{pad_i}"] = {
                        "dtype": "U8",
                        "shape": [pad_n],
                        "data_offsets": [cur, cur + pad_n],
                    }
                    chunks.append(b"\x00" * pad_n)
                    cur += pad_n
                    pad_i += 1
            out_hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [cur, cur + len(payload)]}
            chunks.append(payload)
            cur += len(payload)
        hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
        min_start = 8 + len(hdr_bytes)
        target_start = ((min_start + PAGE - 1) // PAGE) * PAGE
        if target_start == data_start:
            hdr_bytes = hdr_bytes + b" " * (target_start - 8 - len(hdr_bytes))
            break
        data_start = target_start
    else:
        raise RuntimeError(f"L{li}: 16 KiB alignment failed to converge")

    for k, info in out_hdr.items():
        if k.endswith(".trellis_pm"):
            assert (data_start + info["data_offsets"][0]) % PAGE == 0, f"Unaligned {k}"

    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)
    tmp.replace(out_path)


def stage1_bake_uncensored_trunks() -> None:
    t0 = time.monotonic()
    UNC_TRUNKS_DIR.mkdir(parents=True, exist_ok=True)
    bake_report = json.loads((EDIT_DIR / "bake_report.json").read_text(encoding="utf-8"))
    by_layer: dict[int, list[dict]] = collections.defaultdict(list)
    for item in bake_report:
        parts = item["tensor"].split(".")
        assert parts[0] == "layers" and parts[-1] == "weight"
        by_layer[int(parts[1])].append({"base": ".".join(parts[:-1]), "s": float(item["s"]), "np": bool(item["np"])})

    bases: dict[int, np.ndarray] = {}
    with safe_open(str(EDIT_DIR / "edit.safetensors"), framework="pt") as ef:
        for li in by_layer:
            B = ef.get_tensor(f"basis.layer{li}").float().numpy()
            assert B.shape[0] == 5120
            bases[li] = B

    # Copy/hardlink untouched trunk shards directly
    for li in range(40):
        fn = f"model-trunk-{li:02d}.safetensors"
        src = SRC_V2 / fn
        dst = UNC_TRUNKS_DIR / fn
        if li not in by_layer:
            if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)

    total_edited = 0
    for idx_i, li in enumerate(sorted(by_layer), 1):
        fn = f"model-trunk-{li:02d}.safetensors"
        src = SRC_V2 / fn
        dst = UNC_TRUNKS_DIR / fn
        if dst.is_file() and dst.stat().st_size == src.stat().st_size:
            total_edited += len(by_layer[li])
            print(f"  [stage1 {idx_i:2d}/{len(by_layer)}] {fn}: already baked, skipping", flush=True)
            continue

        lt0 = time.monotonic()
        hdr, data_start = read_st_header(src)
        edits = by_layer[li]
        B = bases[li]

        with tempfile.TemporaryDirectory(prefix=f"bake_v2_l{li:02d}_") as td:
            td_p = Path(td)
            wrap_tensors: dict[str, torch.Tensor] = {}
            stq_meta: dict[str, dict] = {}
            bits_set = set()
            order_set = set()

            for ed in edits:
                base = ed["base"]
                suh_info = hdr[f"{base}.suh"]
                svh_info = hdr[f"{base}.svh"]
                tr_suf = "trellis" if f"{base}.trellis" in hdr else "trellis_pm"
                tr_info = hdr[f"{base}.{tr_suf}"]
                in_d, out_d = int(suh_info["shape"][0]), int(svh_info["shape"][0])
                # In STQ pack format each 16x16 tile holds 256 weights -> 16*k U16 words (so k=6 -> 96 U16 words).
                last_dim = int(tr_info["shape"][-1])
                if tr_suf == "trellis" and last_dim % 16 == 0 and last_dim >= 16:
                    n_bits = last_dim // 16
                else:
                    n_bits = int(round(float((hdr.get("__metadata__") or {}).get("k", 6))))
                assert out_d == 5120, f"{base}: out_d={out_d}"
                tile_order = "pack" if tr_suf == "trellis" else "pair-major"
                bits_set.add(n_bits)
                order_set.add(tile_order)
                wrap_tensors[f"{base}.suh"] = bytes_to_tensor(read_tensor_bytes(src, data_start, suh_info), suh_info)
                wrap_tensors[f"{base}.svh"] = bytes_to_tensor(read_tensor_bytes(src, data_start, svh_info), svh_info)
                wrap_tensors[f"{base}.{tr_suf}"] = bytes_to_tensor(read_tensor_bytes(src, data_start, tr_info), tr_info)
                stq_meta[base] = {
                    "orig_shape": [out_d, in_d],
                    "padded_in": in_d,
                    "padded_out": out_d,
                    "n": last_dim,
                    "codebook": "spec1",
                    "table": "spec1-w15",
                    "window": 15,
                    "tile_order": "pack" if tr_suf == "trellis" else "pair_major",
                    "transposed": True,
                }

            assert len(bits_set) == 1 and len(order_set) == 1, f"Mixed trunk bits/order in L{li}: {bits_set} {order_set}"
            k_bits = next(iter(bits_set))
            t_order = next(iter(order_set))
            tr_suf = "trellis" if t_order == "pack" else "trellis_pm"

            wrapped_p = td_p / "wrapped.safetensors"
            deq_p = td_p / "deq.safetensors"
            edited_p = td_p / "edited.safetensors"
            reenc_p = td_p / "reenc.safetensors"

            save_file(wrap_tensors, str(wrapped_p), metadata={"stq_tensors": json.dumps(stq_meta)})
            r1 = subprocess.run(
                [str(BENTO_BIN), "dequant", "--in", str(wrapped_p), "--out", str(deq_p), "--dtype", "f32"],
                capture_output=True, text=True,
            )
            if r1.returncode != 0:
                raise RuntimeError(f"bento dequant failed L{li}:\n{r1.stderr or r1.stdout}")

            edited_tensors: dict[str, torch.Tensor] = {}
            rel_deltas = []
            with safe_open(str(deq_p), framework="pt") as df:
                for ed in edits:
                    base = ed["base"]
                    W = df.get_tensor(base).double().numpy()
                    B64 = B.astype(np.float64)
                    assert W.shape[0] == 5120
                    W_new = W - float(ed["s"]) * (B64 @ (B64.T @ W))
                    if ed["np"]:
                        n0 = np.linalg.norm(W, axis=1, keepdims=True)
                        n1 = np.linalg.norm(W_new, axis=1, keepdims=True) + 1e-12
                        W_new = W_new * (n0 / n1)
                    rel = float(np.linalg.norm(W_new - W) / (np.linalg.norm(W) + 1e-12))
                    rel_deltas.append(f"{base.split('.')[-1]}:{rel:.4f}")
                    edited_tensors[base] = torch.from_numpy(W_new.astype(np.float32))

            save_file(edited_tensors, str(edited_p))
            r2 = subprocess.run(
                [
                    str(BENTO_BIN), "quant",
                    "--in", str(edited_p), "--out", str(reenc_p),
                    "--k", str(k_bits), "--codebook", "spec1", "--codebook-table", "spec1-w15",
                    "--window", "15", "--tile-order", t_order,
                ],
                capture_output=True, text=True,
            )
            if r2.returncode != 0:
                raise RuntimeError(f"bento quant failed L{li}:\n{r2.stderr or r2.stdout}")

            re_hdr, re_start = read_st_header(reenc_p)
            tmp_out = UNC_TRUNKS_DIR / f".{fn}.tmp"
            shutil.copy2(src, tmp_out)
            with tmp_out.open("r+b") as out_f:
                for ed in edits:
                    base = ed["base"]
                    for suf in ("suh", "svh", tr_suf):
                        k = f"{base}.{suf}"
                        old_info = hdr[k]
                        new_info = re_hdr[k]
                        assert new_info["shape"] == old_info["shape"] and new_info["dtype"] == old_info["dtype"], (
                            f"Mismatch {k}: new={new_info['shape']}/{new_info['dtype']} old={old_info['shape']}/{old_info['dtype']}"
                        )
                        nb = read_tensor_bytes(reenc_p, re_start, new_info)
                        o0, o1 = old_info["data_offsets"]
                        assert len(nb) == (o1 - o0), f"Len mismatch {k}: {len(nb)} vs {o1-o0}"
                        out_f.seek(data_start + o0)
                        out_f.write(nb)
            os.replace(tmp_out, dst)
            total_edited += len(edits)
            print(
                f"  [stage1 {idx_i:2d}/{len(by_layer)}] {fn} k={k_bits} ({', '.join(rel_deltas)}) in {time.monotonic()-lt0:.1f}s",
                flush=True,
            )
    print(f"[STAGE 1 COMPLETE] Baked {total_edited} uncensored 6-bit trunk tensors in {time.monotonic()-t0:.1f}s", flush=True)


def stage2_obd288_and_preslice_tp3() -> None:
    t0 = time.monotonic()
    plan = json.loads(OBD_PLAN.read_text(encoding="utf-8"))
    rdirs = {
        0: OUT_ROOT / "rank0" / "DeepSeek-V4.1-Flash-1214-Uncensored-Sushi-STQ-2.7bpw",
        1: OUT_ROOT / "rank1",
        2: OUT_ROOT / "rank2",
    }
    for rd in rdirs.values():
        rd.mkdir(parents=True, exist_ok=True)

    # Copy shared static files (globals, MTP, tokenizer, chat_template, LICENSE, README; skip vision since --no-vision)
    skip_exact = {"config.json", "expert_usage.json", "model.safetensors.index.json"}
    shared_files = [
        p for p in sorted(SRC_V2.iterdir())
        if p.is_file()
        and not p.name.startswith(".")
        and not p.name.startswith("model-layer-")
        and not p.name.startswith("model-trunk-")
        and not p.name.startswith("model-vision")
        and "engram" not in p.name.lower()
        and p.name not in skip_exact
    ]
    for p in shared_files:
        for rk, rd in rdirs.items():
            dst = rd / p.name
            if not dst.exists():
                os.link(p, dst)
    print(f"[stage2] Hardlinked {len(shared_files)} shared files (globals, MTP, tokenizer) into rank0/1/2", flush=True)

    cfg = json.loads((SRC_V2 / "config.json").read_text(encoding="utf-8"))
    cfg["text_config"]["n_routed_experts"] = 288
    cfg["expert_quant"]["k"] = 4

    base_idx = json.loads((SRC_V2 / "model.safetensors.index.json").read_text(encoding="utf-8"))
    new_wm = {
        k: v for k, v in base_idx["weight_map"].items()
        if not v.startswith("model-layer-") and not v.startswith("model-vision")
    }

    h0, _ = read_st_header(SRC_V2 / "model-layer-00.safetensors")
    meta_tpl = dict(h0.get("__metadata__", {}))
    meta_tpl["spiky_moe_version"] = "v2_domain_obd_lecun1989_stq_v2"

    usage_layers: list[list[int]] = []
    tot_bytes = {0: 0, 1: 0, 2: 0}

    for li in range(40):
        tl0 = time.monotonic()
        selected = plan["layers"][li]["selected"]
        assert len(selected) == 288, f"L{li}: plan selected {len(selected)} != 288"

        trunk_path = UNC_TRUNKS_DIR / f"model-trunk-{li:02d}.safetensors"
        v2_fps, trunk_raw = router_fps(trunk_path, li)
        fp_to_id = {fp: i for i, fp in enumerate(v2_fps)}
        assert len(v2_fps) == 384, f"L{li}: v2 router rows {len(v2_fps)} != 384"

        hl_l, off_l = read_st_header(SRC_V2 / f"model-layer-{li:02d}.safetensors")
        groups = parse_groups(hl_l, li, 384)

        by_rate = defaultdict(list)
        missing = 0
        for fp, _src_tag, score in selected:
            if fp not in fp_to_id:
                missing += 1
                continue
            eid = fp_to_id[fp]
            grp, slot = locate_expert(groups, eid)
            by_rate[grp["rates"]].append((fp, eid, grp, slot, float(score)))
        assert missing == 0, f"L{li}: {missing} OBD router fingerprints missing in v2!"

        ordered_rates = sorted(by_rate.keys(), key=lambda r: (-sum(r), -r[2], -r[0]))
        assert len(ordered_rates) <= 32, f"L{li}: {len(ordered_rates)} rate groups > 32"

        ordered_eids: list[int] = []
        ordered_scores: list[float] = []
        grouped = []
        for gi, rates in enumerate(ordered_rates):
            members = sorted(by_rate[rates], key=lambda m: (-m[4], m[0]))
            grouped.append((gi, rates, members))
            for m in members:
                ordered_eids.append(m[1])
                ordered_scores.append(m[4])
        assert len(ordered_eids) == 288

        # 1. Write 288-row subsetted & permuted uncensored trunk identically to all 3 ranks
        hl_t = struct.unpack("<Q", trunk_raw[:8])[0]
        hdr_t = json.loads(trunk_raw[8:8 + hl_t])
        off_t = 8 + hl_t
        gate_keys = {
            f"layers.{li}.ffn.gate.weight",
            f"layers.{li}.ffn.gate.bias",
            f"layers.{li}.ffn.gate.bias_vl",
        }
        out_thdr: dict = {}
        if "__metadata__" in hdr_t:
            out_thdr["__metadata__"] = hdr_t["__metadata__"]
        tchunks: list[bytes] = []
        tcur = 0
        for k, meta in hdr_t.items():
            if k == "__metadata__":
                continue
            s0, s1 = meta["data_offsets"]
            raw = trunk_raw[off_t + s0:off_t + s1]
            sh = list(meta["shape"])
            if k in gate_keys:
                assert sh[0] == 384
                rb = (s1 - s0) // 384
                payload = b"".join(raw[e * rb:(e + 1) * rb] for e in ordered_eids)
                sh[0] = 288
            else:
                payload = raw
            out_thdr[k] = {"dtype": meta["dtype"], "shape": sh, "data_offsets": [tcur, tcur + len(payload)]}
            tchunks.append(payload)
            tcur += len(payload)
        hb_t = json.dumps(out_thdr, separators=(",", ":")).encode("utf-8")
        rem = (8 + len(hb_t)) % 8
        if rem:
            hb_t += b" " * (8 - rem)
        trunk_out_bytes = struct.pack("<Q", len(hb_t)) + hb_t + b"".join(tchunks)
        t_fn = f"model-trunk-{li:02d}.safetensors"
        (rdirs[0] / t_fn).write_bytes(trunk_out_bytes)
        for rk in (1, 2):
            dst_t = rdirs[rk] / t_fn
            if dst_t.exists():
                dst_t.unlink()
            os.link(rdirs[0] / t_fn, dst_t)

        # 2. Gather 288 selected v2 experts and preslice 7:7:4 (18 grains) per rank!
        prefix = f"model.layers.{li}.mlp.switch_mlp."
        per_rank_tensors: dict[int, list[tuple[str, str, list[int], bytes, bool]]] = {0: [], 1: [], 2: []}
        with (SRC_V2 / f"model-layer-{li:02d}.safetensors").open("rb") as fl:
            for gi, rates, members in grouped:
                cnt = len(members)
                for proj in ("down_proj", "gate_proj", "up_proj"):
                    for part in ("suh", "svh", "trellis_pm"):
                        key = f"{prefix}{proj}.g{gi}.{part}"
                        new_wm[key] = f"model-layer-{li:02d}.safetensors"
                        chunks = []
                        dt_s = None
                        sub_sh = None
                        for _fp, _eid, grp, slot, _sc in members:
                            pinfo = grp["projs"][proj][part]
                            dt_s = pinfo["dtype"]
                            sub_sh = pinfo["shape"][1:]
                            fl.seek(off_l + pinfo["s0"] + slot * pinfo["per_e"])
                            chunks.append(fl.read(pinfo["per_e"]))
                        full_raw = b"".join(chunks)
                        full_sh = [cnt] + list(sub_sh)
                        ax = slice_axis_for_key(key)
                        align_p = (part == "trellis_pm")
                        if ax is None:
                            for rk in (0, 1, 2):
                                per_rank_tensors[rk].append((key, dt_s, full_sh, full_raw, align_p))
                        else:
                            arr = np.frombuffer(full_raw, dtype=NP_DTYPES[dt_s]).reshape(full_sh)
                            dim = full_sh[ax]
                            assert dim % GRAINS == 0, f"{key}: dim {dim} % {GRAINS} != 0"
                            unit = dim // GRAINS
                            for rk, (lo, hi) in RANK_SPLITS.items():
                                sl = [slice(None)] * len(full_sh)
                                sl[ax] = slice(lo * unit, hi * unit)
                                sub = np.ascontiguousarray(arr[tuple(sl)])
                                per_rank_tensors[rk].append((key, dt_s, list(sub.shape), sub.tobytes(), align_p))

        for rk in (0, 1, 2):
            lpath = rdirs[rk] / f"model-layer-{li:02d}.safetensors"
            write_aligned_safetensors(lpath, meta_tpl, per_rank_tensors[rk], li)
            tot_bytes[rk] += lpath.stat().st_size

        s_sum = max(sum(ordered_scores), 1e-12)
        usage_layers.append([max(1, int(round(s / s_sum * 1_000_000))) for s in ordered_scores])

        if (li + 1) % 5 == 0 or li == 39:
            print(
                f"  [stage2 L{li+1:2d}/40] groups={len(ordered_rates):2d} "
                f"r0={tot_bytes[0]/1e9:.1f}G r1={tot_bytes[1]/1e9:.1f}G r2={tot_bytes[2]/1e9:.1f}G "
                f"({time.monotonic()-tl0:.2f}s)",
                flush=True,
            )

    cfg_txt = json.dumps(cfg, indent=2)
    usage_txt = json.dumps({"layers": usage_layers})
    idx_txt = json.dumps({"metadata": base_idx.get("metadata", {}), "weight_map": new_wm})
    for rk, rd in rdirs.items():
        (rd / "config.json").write_text(cfg_txt, encoding="utf-8")
        (rd / "expert_usage.json").write_text(usage_txt, encoding="utf-8")
        (rd / "model.safetensors.index.json").write_text(idx_txt, encoding="utf-8")

    print(
        f"[STAGE 2 COMPLETE] OBD-288 + 7:7:4 TP3 ready in {time.monotonic()-t0:.1f}s "
        f"(rank0={tot_bytes[0]/1e9:.2f}G, rank1={tot_bytes[1]/1e9:.2f}G, rank2={tot_bytes[2]/1e9:.2f}G)",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Bake OpenUncensored 6-bit trunks onto DeepSeek-V4.1 STQ 2.7bpw v2, OBD-288 prune, and 7:7:4 TP3 preslice."
    )
    ap.add_argument("--src-v2", type=Path, default=SRC_V2, help="Path to Sushi STQ 2.7bpw v2 checkpoint")
    ap.add_argument("--edit-dir", type=Path, default=EDIT_DIR, help="Directory holding edit.safetensors + bake_report.json")
    ap.add_argument("--obd-plan", type=Path, default=OBD_PLAN, help="Path to obd_v2_cluster_plan.json")
    ap.add_argument("--trunks-dir", type=Path, default=UNC_TRUNKS_DIR, help="Scratch directory for baked uncensored trunks")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT, help="Output directory for rank0/rank1/rank2")
    ap.add_argument("--bento", type=Path, default=BENTO_BIN, help="Path to bento encoder binary")
    ap.add_argument("--skip-stage1", action="store_true", help="Skip trunk baking and run Stage 2 only")
    ap.add_argument("--skip-stage2", action="store_true", help="Run Stage 1 trunk baking only")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    SRC_V2 = args.src_v2.expanduser()
    EDIT_DIR = args.edit_dir.expanduser()
    OBD_PLAN = args.obd_plan.expanduser()
    UNC_TRUNKS_DIR = args.trunks_dir.expanduser()
    OUT_ROOT = args.out_root.expanduser()
    BENTO_BIN = args.bento.expanduser()
    if not args.skip_stage1:
        stage1_bake_uncensored_trunks()
    if not args.skip_stage2:
        stage2_obd288_and_preslice_tp3()
