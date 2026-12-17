"""Zero-bloat HTTP-Range fetcher, 4.00 bpw bare-model bento encoder, and 3-tier pair_major STQ splicer.

Supports:
  - Standard portable un-sliced output (works on any 192 GB / 256 GB / 512 GB Mac Studio or multi-Mac TP)
  - Optional TP pre-slicing (`--tp-split 7:7:4`, 18 grains) for heterogeneous Apple Silicon RDMA clusters
  - Local donor directories OR zero-bloat direct HTTP Range fetching from HuggingFace!
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import struct
import subprocess
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any
import numpy as np

PAGE = 16384
GRAINS = 18
UA = {"User-Agent": "SpikyMoEBuilder/0.1"}

DEFAULT_BASE_MXFP4_REPO = "OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored"
DEFAULT_SRC27_REPO = "beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw"
DEFAULT_SRC175_REPO = "beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw"

E2M1 = np.array([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=np.float32)


def decode_mxfp4(w_bytes: bytes, s_bytes: bytes, out_rows: int, in_cols: int) -> np.ndarray:
    w = np.frombuffer(w_bytes, dtype=np.uint8).reshape(out_rows, in_cols // 2)
    vals = np.empty((out_rows, in_cols), dtype=np.float32)
    vals[:, 0::2] = E2M1[w & 0xF]
    vals[:, 1::2] = E2M1[(w >> 4) & 0xF]
    sc_u8 = np.frombuffer(s_bytes, dtype=np.uint8).reshape(out_rows, in_cols // 32)
    sc = (sc_u8.astype(np.uint32) << 23).view(np.float32)
    return (vals.reshape(out_rows, in_cols // 32, 32) * sc[:, :, None]).reshape(out_rows, in_cols)


def http_range(url: str, start: int, end: int, token: str | None = None, retries: int = 4) -> bytes:
    headers = {**UA, "Range": f"bytes={start}-{end}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
            raise RuntimeError(f"Short range read: {len(data)} != {end - start + 1}")
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError("unreachable")


class ShardReader:
    """Unified byte-range reader for either a local directory or a HuggingFace repo (zero full download!)."""

    def __init__(self, source: str, cache_dir: Path, hf_token: str | None = None):
        self.source = source
        self.is_local = Path(source).exists()
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hf_token = hf_token or os.environ.get("HF_TOKEN")
        self._hdr_cache: dict[str, tuple[dict[str, Any], int]] = {}
        self._weight_map: dict[str, str] | None = None

    def _url(self, rel_path: str) -> str:
        return f"https://huggingface.co/{self.source}/resolve/main/{rel_path}"

    def read_file(self, rel_path: str) -> bytes:
        if self.is_local:
            return (Path(self.source) / rel_path).read_bytes()
        cache_f = self.cache_dir / rel_path.replace("/", "_")
        if cache_f.exists():
            return cache_f.read_bytes()
        headers = dict(UA)
        if self.hf_token:
            headers["Authorization"] = f"Bearer {self.hf_token}"
        with urllib.request.urlopen(urllib.request.Request(self._url(rel_path), headers=headers), timeout=60) as r:
            data = r.read()
        cache_f.write_bytes(data)
        return data

    def weight_map(self) -> dict[str, str]:
        if self._weight_map is None:
            idx = json.loads(self.read_file("model.safetensors.index.json"))
            self._weight_map = idx["weight_map"]
        return self._weight_map

    def st_header(self, rel_path: str) -> tuple[dict[str, Any], int]:
        if rel_path in self._hdr_cache:
            return self._hdr_cache[rel_path]
        if self.is_local:
            with open(Path(self.source) / rel_path, "rb") as f:
                hl = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hl))
            res = (hdr, 8 + hl)
        else:
            url = self._url(rel_path)
            buf = http_range(url, 0, 524287, self.hf_token)
            hl = struct.unpack("<Q", buf[:8])[0]
            if 8 + hl > len(buf):
                buf = http_range(url, 0, 8 + hl - 1, self.hf_token)
            hdr = json.loads(buf[8:8 + hl])
            res = (hdr, 8 + hl)
        self._hdr_cache[rel_path] = res
        return res

    def read_span(self, rel_path: str, abs_start: int, nbytes: int) -> bytes:
        if self.is_local:
            with open(Path(self.source) / rel_path, "rb") as f:
                f.seek(abs_start)
                return f.read(nbytes)
        return http_range(self._url(rel_path), abs_start, abs_start + nbytes - 1, self.hf_token)

    def read_tensor(self, tensor_key: str, shard_override: str | None = None) -> bytes:
        sh = shard_override or self.weight_map()[tensor_key]
        hdr, off = self.st_header(sh)
        s0, s1 = hdr[tensor_key]["data_offsets"]
        return self.read_span(sh, off + s0, s1 - s0)

    def router_fingerprints(self, li: int, shard_override: str | None = None) -> list[str]:
        raw = self.read_tensor(f"layers.{li}.ffn.gate.weight", shard_override=shard_override)
        assert len(raw) == 384 * 10240, f"Unexpected gate.weight len {len(raw)}"
        return [hashlib.sha256(raw[i * 10240:(i + 1) * 10240]).hexdigest()[:16] for i in range(384)]


def parse_layer_groups(hdr: dict[str, Any], li: int) -> list[dict[str, Any]]:
    prefix = f"model.layers.{li}.mlp.switch_mlp."
    gids = {
        int(k[len(prefix):].split(".")[1][1:])
        for k in hdr
        if k.startswith(prefix) and ".trellis_pm" in k and k[len(prefix):].split(".")[1].startswith("g")
    }
    groups = []
    base = 0
    for g in sorted(gids):
        projs = {}
        cnt = None
        rates = []
        exp_b = 0
        for proj in ("gate_proj", "up_proj", "down_proj"):
            pinfo = {}
            for part in ("trellis_pm", "suh", "svh"):
                meta = hdr[f"{prefix}{proj}.g{g}.{part}"]
                sh = meta["shape"]
                s0, s1 = meta["data_offsets"]
                cnt = sh[0] if cnt is None else cnt
                per_e = (s1 - s0) // cnt
                exp_b += per_e
                pinfo[part] = {"dtype": meta["dtype"], "shape": sh, "s0": s0, "s1": s1, "per_e": per_e}
                if part == "trellis_pm":
                    rates.append(sh[-1])
            projs[proj] = pinfo
        groups.append({"g": g, "base": base, "count": cnt, "rates": tuple(rates), "bytes": exp_b, "projs": projs})
        base += cnt
    assert base == 384
    return groups


def locate_expert(groups: list[dict[str, Any]], eid: int) -> tuple[dict[str, Any], int]:
    for g in groups:
        if g["base"] <= eid < g["base"] + g["count"]:
            return g, eid - g["base"]
    raise ValueError(eid)


def slice_axis_for(proj: str, part: str) -> int | None:
    if proj in ("gate_proj", "up_proj"):
        return 1 if part in ("trellis_pm", "svh") else None
    if proj == "down_proj":
        return 2 if part == "trellis_pm" else (1 if part == "suh" else None)
    return None


def extract_and_slice(raw: bytes, full_shape: list[int], proj: str, part: str, lo: int, hi: int) -> tuple[bytes, list[int]]:
    sh = list(full_shape[1:])
    if lo == 0 and hi == GRAINS:
        return raw, sh
    ax_full = slice_axis_for(proj, part)
    if ax_full is None:
        return raw, sh
    ax = ax_full - 1
    ax_dim = sh[ax]
    assert ax_dim % GRAINS == 0
    outer = 1
    for d in sh[:ax]:
        outer *= d
    inner = 2
    for d in sh[ax + 1:]:
        inner *= d
    stride = ax_dim * inner
    g_bytes = stride // GRAINS
    piece_off = lo * g_bytes
    piece_len = (hi - lo) * g_bytes
    new_sh = list(sh)
    new_sh[ax] = (ax_dim // GRAINS) * (hi - lo)
    mv = memoryview(raw)
    out = bytearray(outer * piece_len)
    dst = memoryview(out)
    for o in range(outer):
        dst[o * piece_len:(o + 1) * piece_len] = mv[o * stride + piece_off:o * stride + piece_off + piece_len]
    return bytes(out), new_sh


def write_aligned_safetensors(
    out_path: Path,
    meta: dict[str, Any],
    tensors: list[tuple[str, str, list[int], bytes, bool]],
    li: int,
) -> None:
    data_start = PAGE
    for _ in range(6):
        out_hdr: dict[str, Any] = {"__metadata__": meta}
        chunks = []
        cur = 0
        pad_i = 0
        for k, dt, sh, payload, align_page in tensors:
            if align_page:
                rem = (data_start + cur) % PAGE
                if rem != 0:
                    pad_n = PAGE - rem
                    out_hdr[f"__pad__.model-layer-{li:02d}.{pad_i}"] = {
                        "dtype": "U8", "shape": [pad_n], "data_offsets": [cur, cur + pad_n]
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
        raise RuntimeError(f"Layer {li} alignment failed to converge")
    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)
    tmp.rename(out_path)


def permute_trunk_bytes(trunk_bytes: bytes, li: int, new_order: list[int]) -> bytes:
    hl = struct.unpack("<Q", trunk_bytes[:8])[0]
    hdr = json.loads(trunk_bytes[8:8 + hl])
    off = 8 + hl
    buf = bytearray(trunk_bytes)
    for suffix in ("weight", "bias", "bias_vl"):
        key = f"layers.{li}.ffn.gate.{suffix}"
        if key not in hdr:
            continue
        s0, s1 = hdr[key]["data_offsets"]
        raw = trunk_bytes[off + s0:off + s1]
        row_b = (s1 - s0) // 384
        perm = b"".join(raw[e * row_b:(e + 1) * row_b] for e in new_order)
        buf[off + s0:off + s1] = perm
    return bytes(buf)


def encode_layer_4bpw(
    base_reader: ShardReader,
    li: int,
    canonical_eids: list[int],
    bento_bin: str,
    metallib: str | None,
    work_dir: Path,
    workers: int = 8,
) -> Path:
    """HTTP Range-fetch ONLY the chosen bare MXFP4 experts for layer `li` and GPU-encode to 4.00 bpw STQ."""
    out_st = work_dir / f"layer_{li:02d}_4bpw.safetensors"
    if out_st.exists():
        return out_st

    def fetch_one(pair: tuple[int, int]):
        idx, eo = pair
        res = {}
        for role, wn, (r, c) in [("gate_proj", "w1", (2304, 5120)), ("up_proj", "w3", (2304, 5120)), ("down_proj", "w2", (5120, 2304))]:
            wb = base_reader.read_tensor(f"layers.{li}.ffn.experts.{eo}.{wn}.weight")
            sb = base_reader.read_tensor(f"layers.{li}.ffn.experts.{eo}.{wn}.scale")
            res[role] = decode_mxfp4(wb, sb, r, c)
        return idx, res

    K = len(canonical_eids)
    gate_arr = np.empty((K, 2304, 5120), dtype=np.float32)
    up_arr = np.empty((K, 2304, 5120), dtype=np.float32)
    down_arr = np.empty((K, 5120, 2304), dtype=np.float32)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, d in ex.map(fetch_one, enumerate(canonical_eids)):
            gate_arr[idx] = d["gate_proj"]
            up_arr[idx] = d["up_proj"]
            down_arr[idx] = d["down_proj"]

    in_st = work_dir / f"_tmp_in_L{li:02d}.safetensors"
    tmp_out = work_dir / f"_tmp_out_L{li:02d}.safetensors"
    hdr = {}
    pos = 0
    arrs = [
        (f"model.layers.{li}.mlp.switch_mlp.gate_proj", gate_arr),
        (f"model.layers.{li}.mlp.switch_mlp.up_proj", up_arr),
        (f"model.layers.{li}.mlp.switch_mlp.down_proj", down_arr),
    ]
    for name, a in arrs:
        hdr[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [pos, pos + a.nbytes]}
        pos += a.nbytes
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    with open(in_st, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, a in arrs:
            f.write(a.tobytes())
    del gate_arr, up_arr, down_arr

    env = dict(os.environ)
    if metallib:
        env["SUSHI_METALLIB"] = metallib
    r = subprocess.run([
        bento_bin, "quant",
        "--in", str(in_st),
        "--out", str(tmp_out),
        "--k", "4",
        "--codebook", "pair1",
        "--codebook-table", "pair1-w16-v1",
        "--window", "16",
        "--tile-order", "pair-major",
    ], capture_output=True, text=True, env=env)
    in_st.unlink(missing_ok=True)
    if r.returncode != 0:
        raise RuntimeError(f"bento quant L{li} failed:\n{r.stdout}\n{r.stderr}")
    tmp_out.rename(out_st)
    return out_st


def build_spiky_pack(
    plan: dict[str, Any],
    out_dir: str | Path,
    base_mxfp4: str = DEFAULT_BASE_MXFP4_REPO,
    src27: str = DEFAULT_SRC27_REPO,
    src175: str = DEFAULT_SRC175_REPO,
    bento_bin: str = "bento",
    metallib: str | None = None,
    tp_split: str | None = None,
    workers: int = 8,
) -> None:
    """Build a complete ready-to-serve Spiky-MoE pack (portable un-sliced OR `--tp-split 7:7:4`)."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    work_dir = out_root / ".spiky_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Parse TP split
    if tp_split:
        parts = [int(x) for x in tp_split.split(":")]
        assert sum(parts) == GRAINS, f"--tp-split parts must sum to {GRAINS} (got {parts})"
        ranks = []
        lo = 0
        for ri, g in enumerate(parts):
            rdir = out_root / f"rank{ri}"
            rdir.mkdir(parents=True, exist_ok=True)
            ranks.append((f"rank{ri}", lo, lo + g, rdir))
            lo += g
    else:
        ranks = [("single", 0, GRAINS, out_root)]

    r_base = ShardReader(base_mxfp4, work_dir / "cache_base")
    r_27 = ShardReader(src27, work_dir / "cache_27")
    r_175 = ShardReader(src175, work_dir / "cache_175")

    # Copy/update base config.json (setting expert_quant.k = 4 so Sushi enables K4 pair1 kernels!)
    cfg = json.loads(r_27.read_file("config.json"))
    cfg["expert_quant"]["k"] = 4
    base_idx = json.loads(r_27.read_file("model.safetensors.index.json"))
    new_wm = {
        k: v for k, v in base_idx["weight_map"].items()
        if not v.startswith("model-layer-")
    }

    # Copy tokenizer + non-layer/non-trunk globals (model-globals, dspark/mtp shards) once
    extra_files = sorted({
        v for v in base_idx["weight_map"].values()
        if not v.startswith("model-layer-") and not v.startswith("model-trunk-") and not v.startswith("engram-model-")
    }) + ["tokenizer.json", "tokenizer_config.json", "generation_config.json"]
    for fn in extra_files:
        try:
            data = r_27.read_file(fn)
            for _, _, _, rdir in ranks:
                (rdir / fn).write_bytes(data)
        except Exception:
            pass

    h27_0, _ = r_27.st_header("model-layer-00.safetensors")
    meta_tpl = dict(h27_0.get("__metadata__", {}))
    meta_tpl["spiky_moe_specialty"] = plan.get("specialty_query", "custom")

    canon_fps = plan["canonical_router_sha256_16"]
    new_usage_layers = [None] * 40
    t_start = time.time()

    for li in range(40):
        tl0 = time.time()
        lplan = plan["layers"][li]
        tiers = lplan["tiers"]         # indexed by canonical expert ID 0..383
        imp = lplan["importance"]      # indexed by canonical expert ID 0..383

        # Map canonical IDs -> donor expert IDs via exact 384/384 BF16 router fingerprint bijection!
        fps_27 = r_27.router_fingerprints(li, shard_override=f"model-trunk-{li:02d}.safetensors")
        fps_175 = r_175.router_fingerprints(li, shard_override=f"model-trunk-{li:02d}.safetensors")
        map_fp_27 = {fp: e for e, fp in enumerate(fps_27)}
        map_fp_175 = {fp: e for e, fp in enumerate(fps_175)}
        canon_to_27 = [map_fp_27[fp] for fp in canon_fps[li]]
        canon_to_175 = [map_fp_175[fp] for fp in canon_fps[li]]

        # Encode Tier-1 (4.00 bpw) experts for this layer from bare MXFP4!
        t1_eids = [e for e in range(384) if tiers[e] == 2]
        enc_path = encode_layer_4bpw(r_base, li, t1_eids, bento_bin, metallib, work_dir / "enc4", workers=workers) if t1_eids else None
        e_to_4slot = {e: i for i, e in enumerate(t1_eids)}

        h27, off27 = r_27.st_header(f"model-layer-{li:02d}.safetensors")
        h175, off175 = r_175.st_header(f"model-layer-{li:02d}.safetensors")
        g27 = parse_layer_groups(h27, li)
        g175 = parse_layer_groups(h175, li)

        if enc_path is not None:
            with open(enc_path, "rb") as f4_h:
                hl4 = struct.unpack("<Q", f4_h.read(8))[0]
                h4 = json.loads(f4_h.read(hl4))
                off4 = 8 + hl4
            pfx = f"model.layers.{li}.mlp.switch_mlp."
            g4_projs = {}
            for proj in ("gate_proj", "up_proj", "down_proj"):
                g4_projs[proj] = {}
                for part in ("trellis_pm", "suh", "svh"):
                    m = h4[f"{pfx}{proj}.{part}"]
                    s0, s1 = m["data_offsets"]
                    g4_projs[proj][part] = {"dtype": m["dtype"], "shape": m["shape"], "s0": s0, "s1": s1, "per_e": (s1 - s0) // m["shape"][0]}
            g4 = {"projs": g4_projs, "rates": (64, 64, 64)}
        else:
            off4, g4 = 0, None

        by_rate = defaultdict(list)
        for ec in range(384):
            t = tiers[ec]
            if t == 2:
                by_rate[(64, 64, 64)].append((ec, "4", g4, e_to_4slot[ec]))
            elif t == 1:
                grp, slot = locate_expert(g27, canon_to_27[ec])
                by_rate[grp["rates"]].append((ec, "27", grp, slot))
            else:
                grp, slot = locate_expert(g175, canon_to_175[ec])
                by_rate[grp["rates"]].append((ec, "175", grp, slot))

        ordered_rates = sorted(by_rate.keys(), key=lambda r: (-sum(r), -r[2], -r[0]))
        assert len(ordered_rates) <= 32

        # Build new expert order (in src27's trunk indexing so we permute src27's trunk cleanly!)
        new_order_src27 = []
        new_order_canon = []
        grouped = []
        for gi, rates in enumerate(ordered_rates):
            members = sorted(by_rate[rates], key=lambda m: -imp[m[0]])
            grouped.append((gi, rates, members))
            for m in members:
                new_order_canon.append(m[0])
                new_order_src27.append(canon_to_27[m[0]])

        new_usage_layers[li] = [int(round(imp[ec] * 1_000_000)) for ec in new_order_canon]
        trunk_raw = r_27.read_file(f"model-trunk-{li:02d}.safetensors")
        trunk_perm = permute_trunk_bytes(trunk_raw, li, new_order_src27)

        prefix = f"model.layers.{li}.mlp.switch_mlp."
        rank_tensors = {rn: [] for rn, _, _, _ in ranks}
        f4_obj = open(enc_path, "rb") if enc_path else None
        try:
            for gi, rates, members in grouped:
                cnt = len(members)
                for proj in ("down_proj", "gate_proj", "up_proj"):
                    for part in ("suh", "svh", "trellis_pm"):
                        key = f"{prefix}{proj}.g{gi}.{part}"
                        new_wm[key] = f"model-layer-{li:02d}.safetensors"
                        per_rank_chunks = {rn: [] for rn, _, _, _ in ranks}
                        per_rank_shape = {}
                        dt_out = None
                        for ec, tag, grp, slot in members:
                            pinfo = grp["projs"][proj][part]
                            dt_out = pinfo["dtype"]
                            if tag == "4":
                                f4_obj.seek(off4 + pinfo["s0"] + slot * pinfo["per_e"])
                                raw_e = f4_obj.read(pinfo["per_e"])
                            elif tag == "27":
                                raw_e = r_27.read_span(f"model-layer-{li:02d}.safetensors", off27 + pinfo["s0"] + slot * pinfo["per_e"], pinfo["per_e"])
                            else:
                                raw_e = r_175.read_span(f"model-layer-{li:02d}.safetensors", off175 + pinfo["s0"] + slot * pinfo["per_e"], pinfo["per_e"])
                            for rn, lo, hi, _ in ranks:
                                sb, sub_sh = extract_and_slice(raw_e, pinfo["shape"], proj, part, lo, hi)
                                per_rank_chunks[rn].append(sb)
                                per_rank_shape[rn] = [cnt] + sub_sh
                        for rn, _, _, _ in ranks:
                            rank_tensors[rn].append((key, dt_out, per_rank_shape[rn], b"".join(per_rank_chunks[rn]), part == "trellis_pm"))
        finally:
            if f4_obj:
                f4_obj.close()

        for rn, _, _, rdir in ranks:
            write_aligned_safetensors(rdir / f"model-layer-{li:02d}.safetensors", meta_tpl, rank_tensors[rn], li)
            (rdir / f"model-trunk-{li:02d}.safetensors").write_bytes(trunk_perm)

        print(f"  [L{li+1:2d}/40] 4bpw={len(t1_eids):2d} groups={len(ordered_rates):2d} ({time.time()-tl0:.1f}s, elapsed={(time.time()-t_start)/60:.1f}m)", flush=True)

    # Finalize config.json, expert_usage.json, model.safetensors.index.json
    usage_out = {"layers": new_usage_layers}
    idx_out = {"metadata": base_idx.get("metadata", {}), "weight_map": new_wm}
    for _, _, _, rdir in ranks:
        (rdir / "config.json").write_text(json.dumps(cfg, indent=2))
        (rdir / "expert_usage.json").write_text(json.dumps(usage_out))
        (rdir / "model.safetensors.index.json").write_text(json.dumps(idx_out))

    print(f"\nSpiky-MoE pack ready in {(time.time()-t_start)/60:.1f} min -> {out_root}")
