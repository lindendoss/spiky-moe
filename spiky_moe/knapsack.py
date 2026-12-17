"""Exact 3-Tier Convex Rate-Distortion Knapsack for Domain-Targeted Mixed-Bit MoE Quantization."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any
import numpy as np

# Exact per-expert byte size of 4.00 bpw (n=64) pair1-w16-v1 pair_major STQ for DeepSeek-V4.1-Flash (d=5120, d_ff=2304):
# gate_proj + up_proj + down_proj = 3 * 5,913,088 = 17,739,264 bytes
EXPERT_4BPW_BYTES = 17_739_264

# Typical per-expert byte sizes & rates when running pure Atlas planning without downloading headers:
DEFAULT_BYTES_175 = 7_785_800   # ~1.75 bpw avg (~119.59 GB / 15,360)
DEFAULT_BYTES_270 = 12_095_000  # ~2.70 bpw avg (~185.78 GB / 15,360)


def load_atlas(atlas_path: str | Path) -> dict[str, Any]:
    p = Path(atlas_path)
    if p.suffix == ".gz":
        with gzip.open(p, "rb") as f:
            return json.loads(f.read())
    return json.loads(p.read_text())


def default_atlas_path() -> Path:
    here = Path(__file__).resolve().parent.parent
    for fname in ("deepseek_v41_47domains.json.gz", "deepseek_v41_28domains.json.gz"):
        p = here / "atlas" / fname
        if p.exists():
            return p
    raise FileNotFoundError(f"Default atlas not found under {here / 'atlas'}. Pass --atlas explicitly.")


def distortion(bpw: float) -> float:
    """Empirical cosine distortion curve matching measured DeepSeek-V4.1 STQ vs native MXFP4:
    2.50 bpw -> 1-cos = 0.0275, 4.00 bpw -> 1-cos = 0.0024 (2^(-1.56 * bpw))."""
    return 2.0 ** (-1.56 * bpw)


def blend_atlas_importance(
    atlas: dict[str, Any],
    specialty_weights: dict[str, float],
    backbone_weight: float = 0.15,
    custom_profile: np.ndarray | None = None,
    custom_weight: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute [40, 384] normalized domain share, general backbone share, and blended importance."""
    n_layers = atlas["num_layers"]
    n_experts = atlas["num_experts"]
    specs = atlas["specialties"]

    dom = np.zeros((n_layers, n_experts), dtype=np.float64)
    w_tot = sum(specialty_weights.values())
    for name, wt in specialty_weights.items():
        if name not in specs:
            raise KeyError(f"Specialty '{name}' not in atlas (available: {sorted(specs)})")
        arr = np.array(specs[name], dtype=np.float64)
        # Normalize each layer defensively
        arr = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1e-12)
        dom += (wt / w_tot) * arr

    if custom_profile is not None:
        cp = custom_profile / np.maximum(custom_profile.sum(axis=1, keepdims=True), 1e-12)
        dom = (1.0 - custom_weight) * dom + custom_weight * cp

    dom = dom / np.maximum(dom.sum(axis=1, keepdims=True), 1e-12)

    gen = np.array(atlas["general_backbone"], dtype=np.float64)
    gen = gen / np.maximum(gen.sum(axis=1, keepdims=True), 1e-12)

    imp = (1.0 - backbone_weight) * dom + backbone_weight * gen
    imp = imp / np.maximum(imp.sum(axis=1, keepdims=True), 1e-12)
    return dom, gen, imp


def solve_3tier_knapsack(
    dom: np.ndarray,
    gen: np.ndarray,
    imp: np.ndarray,
    target_gb: float = 129.0,
    k4_boost: float = 2.0,
    b0_matrix: np.ndarray | None = None,
    b1_matrix: np.ndarray | None = None,
    bytes0_matrix: np.ndarray | None = None,
    bytes1_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve convex marginal-gain 3-tier knapsack across all (layer, expert) pairs.

    Tiers:
      0 = Cold tail (1.50-2.00 bpw STQ donor)
      1 = Warm tier (2.50-3.50 bpw STQ donor)
      2 = Spiky crown tier (4.00 bpw bare-model STQ encoded from native MXFP4)
    """
    n_layers, n_experts = imp.shape
    if b0_matrix is None:
        b0_matrix = np.full((n_layers, n_experts), 1.75, dtype=np.float64)
    if b1_matrix is None:
        b1_matrix = np.full((n_layers, n_experts), 2.70, dtype=np.float64)
    if bytes0_matrix is None:
        bytes0_matrix = np.full((n_layers, n_experts), DEFAULT_BYTES_175, dtype=np.int64)
    if bytes1_matrix is None:
        bytes1_matrix = np.full((n_layers, n_experts), DEFAULT_BYTES_270, dtype=np.int64)

    base_bytes = int(bytes0_matrix.sum())
    budget = int(target_gb * 1e9) - base_bytes
    if budget < 0:
        raise ValueError(
            f"target_gb={target_gb:.1f} GB is smaller than the pure 1.75bpw base ({base_bytes/1e9:.2f} GB)."
        )

    steps = []
    for li in range(n_layers):
        for ei in range(n_experts):
            b0 = float(b0_matrix[li, ei])
            b1 = float(b1_matrix[li, ei])
            b2 = 4.00
            by0 = int(bytes0_matrix[li, ei])
            by1 = int(bytes1_matrix[li, ei])
            by2 = EXPERT_4BPW_BYTES
            w = float(imp[li, ei])
            d0, d1, d2 = distortion(b0), distortion(b1), distortion(b2)
            db01 = max(1, by1 - by0)
            db12 = max(1, by2 - by1)
            g01 = w * max(0.0, d0 - d1)
            g12 = w * k4_boost * max(0.0, d1 - d2)
            s01 = g01 / db01
            s12 = g12 / db12
            if s12 >= s01:
                db02 = max(1, by2 - by0)
                steps.append(((g01 + g12) / db02, db02, li, ei, 2))
            else:
                steps.append((s01, db01, li, ei, 1))
                steps.append((s12, db12, li, ei, 2))

    steps.sort(key=lambda x: x[0], reverse=True)
    tiers = np.zeros((n_layers, n_experts), dtype=np.int8)
    used = 0
    for _, db, li, ei, new_tier in steps:
        if tiers[li, ei] >= new_tier:
            continue
        if used + db <= budget:
            tiers[li, ei] = new_tier
            used += db

    # Compute exact summary metrics
    bpw_sel = np.where(tiers == 2, 4.00, np.where(tiers == 1, b1_matrix, b0_matrix))
    n4 = int((tiers == 2).sum())
    n27 = int((tiers == 1).sum())
    n175 = int((tiers == 0).sum())
    dom_cov_4 = float(dom[tiers == 2].sum() / n_layers)
    dom_cov_27 = float(dom[tiers == 1].sum() / n_layers)
    dom_bpw = float((dom * bpw_sel).sum() / n_layers)
    gen_bpw = float((gen * bpw_sel).sum() / n_layers)
    avg_bpw = float(bpw_sel.mean())

    # Top-50 domain vs generic divergence diagnostic
    overlaps = []
    for li in range(n_layers):
        td = set(np.argsort(-dom[li])[:50].tolist())
        tg = set(np.argsort(-gen[li])[:50].tolist())
        overlaps.append(len(td & tg))

    stats = {
        "total_gb": round((base_bytes + used) / 1e9, 2),
        "base_175_gb": round(base_bytes / 1e9, 2),
        "n_tier1_4bpw": n4,
        "n_tier2_27bpw": n27,
        "n_tier3_175bpw": n175,
        "tier1_per_layer": round(n4 / n_layers, 1),
        "tier2_per_layer": round(n27 / n_layers, 1),
        "domain_cov_4bpw": round(dom_cov_4, 4),
        "domain_cov_27bpw": round(dom_cov_27, 4),
        "domain_cov_high_bit": round(dom_cov_4 + dom_cov_27, 4),
        "domain_weighted_bpw": round(dom_bpw, 3),
        "general_weighted_bpw": round(gen_bpw, 3),
        "unweighted_avg_bpw": round(avg_bpw, 3),
        "top50_domain_vs_generic_overlap": round(float(np.mean(overlaps)), 1),
    }
    return tiers, stats


def solve_pruned_3tier_knapsack(
    dom: np.ndarray,
    gen: np.ndarray,
    imp: np.ndarray,
    target_gb: float = 128.9,
    e_kept: int = 288,
    pin_general_top: int = 50,
    k4_boost: float = 2.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Backbone-safe pruned 3-tier knapsack (tiers: -1=PRUNED, 0=1.75bpw, 1=2.70bpw, 2=4.00bpw).

    ALWAYS pins the top `pin_general_top` general_backbone experts per layer (default 50) so
    Markdown-table, syntax, and general-English backbone experts are NEVER pruned.
    """
    n_layers, n_experts = imp.shape
    if e_kept >= n_experts:
        return solve_3tier_knapsack(dom, gen, imp, target_gb=target_gb, k4_boost=k4_boost)
    if e_kept % 8 != 0 or e_kept < max(64, pin_general_top):
        raise ValueError(f"e_kept={e_kept} must be a multiple of 8 and >= {max(64, pin_general_top)}")

    kept_mask = np.zeros((n_layers, n_experts), dtype=bool)
    gen_top50_pruned = 0
    for li in range(n_layers):
        # 1. Hard-pin top-K general backbone experts (prevents formatting/table collapse!)
        pinned = set(np.argsort(-gen[li])[:pin_general_top].tolist())
        # 2. Fill remaining e_kept slots by blended domain+general importance
        order = np.argsort(-imp[li]).tolist()
        chosen = list(pinned)
        for ei in order:
            if len(chosen) >= e_kept:
                break
            if ei not in pinned:
                chosen.append(ei)
        kept_mask[li, chosen[:e_kept]] = True
        top50 = set(np.argsort(-gen[li])[:50].tolist())
        gen_top50_pruned += len(top50 - set(chosen[:e_kept]))

    # Compute exact byte budget over ONLY kept experts
    n_kept_total = int(kept_mask.sum())
    base_bytes = n_kept_total * DEFAULT_BYTES_175
    budget = int(target_gb * 1e9) - base_bytes
    if budget < 0:
        raise ValueError(
            f"target_gb={target_gb:.1f} GB is smaller than {e_kept}/{n_experts} @ 1.75bpw ({base_bytes/1e9:.2f} GB)."
        )

    steps = []
    d0, d1, d2 = distortion(1.75), distortion(2.70), distortion(4.00)
    db01 = max(1, DEFAULT_BYTES_270 - DEFAULT_BYTES_175)
    db12 = max(1, EXPERT_4BPW_BYTES - DEFAULT_BYTES_270)
    db02 = max(1, EXPERT_4BPW_BYTES - DEFAULT_BYTES_175)
    for li in range(n_layers):
        for ei in range(n_experts):
            if not kept_mask[li, ei]:
                continue
            w = float(imp[li, ei])
            g01 = w * max(0.0, d0 - d1)
            g12 = w * k4_boost * max(0.0, d1 - d2)
            s01, s12 = g01 / db01, g12 / db12
            if s12 >= s01:
                steps.append(((g01 + g12) / db02, db02, li, ei, 2))
            else:
                steps.append((s01, db01, li, ei, 1))
                steps.append((s12, db12, li, ei, 2))

    steps.sort(key=lambda x: x[0], reverse=True)
    tiers = np.where(kept_mask, np.int8(0), np.int8(-1))
    used = 0
    for _, db, li, ei, new_tier in steps:
        if tiers[li, ei] >= new_tier:
            continue
        if used + db <= budget:
            tiers[li, ei] = new_tier
            used += db

    bpw_sel = np.where(tiers == 2, 4.00, np.where(tiers == 1, 2.70, np.where(tiers == 0, 1.75, 0.0)))
    n4 = int((tiers == 2).sum())
    n27 = int((tiers == 1).sum())
    n175 = int((tiers == 0).sum())
    n_pruned = int((tiers == -1).sum())

    dom_kept_mass = float(dom[kept_mask].sum() / n_layers)
    gen_kept_mass = float(gen[kept_mask].sum() / n_layers)
    dom_cov_4 = float(dom[tiers == 2].sum() / n_layers)
    dom_cov_27 = float(dom[tiers == 1].sum() / n_layers)
    dom_bpw = float((dom * bpw_sel).sum() / max(dom_kept_mass * n_layers, 1e-9))
    gen_bpw = float((gen * bpw_sel).sum() / max(gen_kept_mass * n_layers, 1e-9))

    overlaps = []
    for li in range(n_layers):
        td = set(np.argsort(-dom[li])[:50].tolist())
        tg = set(np.argsort(-gen[li])[:50].tolist())
        overlaps.append(len(td & tg))

    stats = {
        "e_kept": e_kept,
        "pin_general_top": pin_general_top,
        "gen_top50_pruned_per_layer": round(gen_top50_pruned / n_layers, 2),
        "total_gb": round((base_bytes + used) / 1e9, 2),
        "base_175_gb": round(base_bytes / 1e9, 2),
        "n_tier1_4bpw": n4,
        "n_tier2_27bpw": n27,
        "n_tier3_175bpw": n175,
        "n_pruned": n_pruned,
        "tier1_per_layer": round(n4 / n_layers, 1),
        "tier2_per_layer": round(n27 / n_layers, 1),
        "domain_kept_mass": round(dom_kept_mass, 4),
        "general_kept_mass": round(gen_kept_mass, 4),
        "domain_cov_4bpw": round(dom_cov_4, 4),
        "domain_cov_27bpw": round(dom_cov_27, 4),
        "domain_cov_high_bit": round(dom_cov_4 + dom_cov_27, 4),
        "domain_weighted_bpw": round(dom_bpw, 3),
        "general_weighted_bpw": round(gen_bpw, 3),
        "unweighted_avg_bpw": round(float(bpw_sel[kept_mask].mean()), 3),
        "top50_domain_vs_generic_overlap": round(float(np.mean(overlaps)), 1),
    }
    return tiers, stats

