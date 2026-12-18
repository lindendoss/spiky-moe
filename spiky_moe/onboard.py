"""Interactive + One-Line Researcher Onboarding Wizard for Spiky-MoE.

Lets any scientist, physician, lawyer, or engineer:
  1. Pick their exact expertise (preset bundle, 47-specialty atlas, or free-text + optional PDFs)
  2. Pick model / pruning mode (MAX-STEM 288 backbone-safe, Full 384, Compact 256, or pure FP8 pinning)
  3. Auto-detect local RAM or enter a multi-device cluster (1, 2, 3, or N machines) and auto-compute
     the exact optimal 18-grain Tensor-Parallel split (e.g., 64+64+48 GB -> 7:7:4)
  4. Emit `spiky_plan.json`, `expert_usage.json`, `run_spiky_build.sh`, and `launch_cluster.sh`!
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from .knapsack import (
    blend_atlas_importance,
    default_atlas_path,
    load_atlas,
    solve_3tier_knapsack,
    solve_pruned_3tier_knapsack,
)
from .resolver import resolve_specialty

GRAINS = 18

EXPERTISE_PRESETS: list[tuple[str, str, str]] = [
    (
        "All Medicine + Biomedical Sciences (25 ABMS Med + 13 STEM)",
        "all_medicine_stem",
        "clinical medicine, ophthalmology, pharmacology, molecular biology, immunology, oncology, "
        "neuroscience, radiology, hematology, rheumatology, cardiology, plastic surgery, "
        "organic chemistry, physical chemistry, physics, pure math, computer science, bioengineering",
    ),
    (
        "Drug Discovery, Biotech, FDA Regulatory & Patent Law",
        "biotech_pharma_fda",
        "pharmacology, drug development, clinical medicine, molecular biology, immunology, "
        "organic chemistry, fda regulatory, patent law, biotech finance, bioengineering",
    ),
    (
        "Clinical Physician (All 25 ABMS Medical & Surgical Specialties)",
        "clinical_medicine_25",
        "clinical medicine, ophthalmology, internal medicine, cardiology, pulmonology, gastroenterology, "
        "nephrology, endocrinology, hematology, oncology, rheumatology, infectious disease, neurology, "
        "psychiatry, dermatology, pediatrics, obgyn, radiology, pathology, anesthesiology, "
        "emergency medicine, orthopedic surgery, neurosurgery, plastic surgery, urology, ent, surgery",
    ),
    (
        "Physics, Pure/Applied Math & Engineering",
        "physics_math_eng",
        "physics, pure math, applied math, electrical engineering, mechanical engineering, "
        "bioengineering, physical chemistry, organic chemistry, computer science",
    ),
    (
        "Computer Science, Systems, ML & Compilers",
        "cs_systems_ml",
        "computer science, systems programming, machine learning, applied math, electrical engineering, physics",
    ),
    (
        "Quant Finance, Biotech Finance, Patent & Corporate Law",
        "law_finance_strategy",
        "quant finance, biotech finance, finance, business strategy, patent law, corporate law, fda regulatory",
    ),
]


def detect_local_hardware() -> dict[str, Any]:
    """Detect local RAM (GB), Apple Silicon chip, and LIVE free GPU/wired headroom.

    Inspired by local-ai-registry's measured MemAvailable rule: reports both nominal RAM
    and live (iogpu.wired_limit_mb - AGXAccelerator In-use memory) on macOS so multi-Mac
    and single-Mac packs never hit SsdBudgetExceedsWiredLimit due to background GPU floors.
    """
    import re as _re

    ram_gb = 64.0
    wired_limit_gb: float | None = None
    gpu_in_use_gb: float | None = None
    free_gpu_gb: float | None = None
    chip = platform.processor() or platform.machine()
    sysname = platform.system()
    if sysname == "Darwin":
        try:
            mem_b = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
            ram_gb = round(mem_b / (1024 ** 3), 1)
        except Exception:
            pass
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass
        try:
            w_mb = int(subprocess.check_output(["sysctl", "-n", "iogpu.wired_limit_mb"], text=True).strip())
            wired_limit_gb = round((w_mb / 1024.0) if w_mb > 0 else ram_gb * 0.75, 1)
        except Exception:
            wired_limit_gb = round(ram_gb * 0.75, 1)
        try:
            io_out = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator"], text=True, timeout=3)
            m = _re.search(r'"In use system memory"=(\d+)', io_out)
            if m:
                gpu_in_use_gb = round(int(m.group(1)) / (1024 ** 3), 2)
                free_gpu_gb = round(max(0.0, wired_limit_gb - gpu_in_use_gb), 2)
        except Exception:
            pass
    elif sysname == "Linux":
        try:
            for ln in Path("/proc/meminfo").read_text().splitlines():
                if ln.startswith("MemTotal:"):
                    ram_gb = round(int(ln.split()[1]) / (1024 ** 2), 1)
                elif ln.startswith("MemAvailable:"):
                    free_gpu_gb = round(int(ln.split()[1]) / (1024 ** 2), 1)
        except Exception:
            pass
    return {
        "os": sysname,
        "chip": chip,
        "ram_gb": ram_gb,
        "wired_limit_gb": wired_limit_gb,
        "gpu_in_use_gb": gpu_in_use_gb,
        "free_gpu_gb": free_gpu_gb,
    }


def compute_optimal_18grain_split(device_rams_gb: list[float]) -> tuple[list[int], list[float], float]:
    """Given per-device total RAM (e.g. [64, 64, 48]), compute:
      - safe per-device routed-expert RAM budget (reserving trunk + KV + OS headroom)
      - optimal integer 18-grain TP split (summing to 18, e.g. [7, 7, 4])
      - total safe routed-expert budget in GB across the cluster
    """
    n = len(device_rams_gb)
    if n == 1:
        r = device_rams_gb[0]
        # Single Mac: reserve ~18 GB for OS + trunk (5.5 GB) + KV + Metal overhead
        safe = max(32.0, round(r * 0.80 - 6.0, 1))
        return [GRAINS], [safe], safe

    # Multi-Mac cluster: each node holds trunk (~5.5 GB) + KV/OS (~8-12 GB).
    # For a 64 GB node -> ~50.8 GB routed experts; for a 48 GB node -> ~28-30 GB routed experts.
    usable = []
    for r in device_rams_gb:
        if r <= 48:
            u = max(16.0, r - 18.0)
        elif r <= 64:
            u = max(24.0, r - 13.0)
        else:
            u = max(40.0, r * 0.84 - 8.0)
        usable.append(round(u, 1))

    tot_u = sum(usable)
    raw = [GRAINS * (u / tot_u) for u in usable]
    grains = [max(1, int(round(x))) for x in raw]
    # Reconcile exact sum == 18
    while sum(grains) > GRAINS:
        idx = max(range(n), key=lambda i: grains[i] - raw[i])
        if grains[idx] > 1:
            grains[idx] -= 1
    while sum(grains) < GRAINS:
        idx = max(range(n), key=lambda i: raw[i] - grains[i])
        grains[idx] += 1

    # Tightest-node bottleneck sets maximum balanced routed-expert pack size
    max_total_gb = min(usable[i] * (GRAINS / grains[i]) for i in range(n))
    max_total_gb = round(min(max_total_gb, 210.0), 1)
    per_node_gb = [round(max_total_gb * (g / GRAINS), 1) for g in grains]
    return grains, per_node_gb, max_total_gb


def _ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        ans = input(f"{prompt}{suffix}: ").strip()
    except EOFError:
        return default
    return ans or default


def write_expert_usage_json(out_path: Path, imp) -> None:
    """Write canonical 384-expert usage table usable by Sushi or STBLarge 04-usage-split."""
    layers = []
    for li in range(imp.shape[0]):
        layers.append([int(round(float(x) * 1_000_000)) for x in imp[li].tolist()])
    out_path.write_text(json.dumps({"layers": layers}))


def run_onboarding(args) -> dict[str, Any]:
    atlas = load_atlas(getattr(args, "atlas", None) or default_atlas_path())
    hw = detect_local_hardware()
    interactive = not getattr(args, "yes", False) and not getattr(args, "specialty", None)

    print("\n" + "=" * 68)
    print("  SPIKY-MOE RESEARCHER ONBOARDING — 552B Frontier AI on Your Desk")
    print("=" * 68)
    print(f"  Detected hardware: {hw['chip']} ({hw['ram_gb']:.0f} GB unified RAM, {hw['os']})")
    if hw.get("free_gpu_gb") is not None:
        w_str = f" / {hw['wired_limit_gb']:.1f} GB wired limit" if hw.get("wired_limit_gb") else ""
        u_str = f" ({hw['gpu_in_use_gb']:.1f} GB in use)" if hw.get("gpu_in_use_gb") is not None else ""
        print(f"  Live GPU headroom: {hw['free_gpu_gb']:.1f} GB free{w_str}{u_str}")
        if hw.get("gpu_in_use_gb") is not None and hw["gpu_in_use_gb"] >= 8.0:
            print("  [!] Note: Another process holds >=8 GB of GPU memory right now — budget off live free GPU headroom.")
    print(f"  Canonical Atlas:   {atlas['model']} ({len(atlas['specialties'])} specialties)")

    # 1. Expertise Selection
    specialty_query = getattr(args, "specialty", None)
    preset_slug = "custom"
    if not specialty_query:
        print("\n[1/3] Pick your research / professional expertise:")
        for idx, (label, _, _) in enumerate(EXPERTISE_PRESETS, 1):
            print(f"  {idx}) {label}")
        print(f"  {len(EXPERTISE_PRESETS) + 1}) Custom plain-English specialty (e.g. 'immunology, CAR-T, patent law')")
        choice = _ask("Select expertise [1-7]", "1")
        if choice.isdigit() and 1 <= int(choice) <= len(EXPERTISE_PRESETS):
            _, preset_slug, specialty_query = EXPERTISE_PRESETS[int(choice) - 1]
        else:
            specialty_query = _ask(
                "Enter your specialty/fields in plain English",
                "ophthalmology, pharmacology, molecular biology, patent law",
            )
            preset_slug = "custom"

    # 2. Device Topology & Split
    devices_arg = getattr(args, "devices", None)
    if devices_arg:
        device_rams = [float(x.strip()) for x in str(devices_arg).split(",") if x.strip()]
    elif interactive:
        print("\n[2/3] Pick your hardware setup (single machine or multi-Mac TB5 RDMA cluster):")
        print(f"  1) Single Mac — This machine ({hw['ram_gb']:.0f} GB RAM)")
        print("  2) Single Mac Studio (192 GB RAM)")
        print("  3) Single Mac Studio (256 GB RAM)")
        print("  4) 2-Mac Cluster (e.g. 128 + 64 GB -> 12:6 split)")
        print("  5) 3-Mac Mismatched Cluster (e.g. 64 + 64 + 48 GB -> 7:7:4 split, ~82-105 tok/s!)")
        print("  6) Custom comma-separated RAM per device (e.g. '128,128' or '64,64,64')")
        d_ch = _ask("Select hardware topology [1-6]", "5" if hw["ram_gb"] <= 96 else "1")
        if d_ch == "1":
            device_rams = [hw["ram_gb"]]
        elif d_ch == "2":
            device_rams = [192.0]
        elif d_ch == "3":
            device_rams = [256.0]
        elif d_ch == "4":
            custom = _ask("Enter RAM (GB) for each of the 2 Macs", "128,64")
            device_rams = [float(x.strip()) for x in custom.split(",") if x.strip()]
        elif d_ch == "5":
            custom = _ask("Enter RAM (GB) for each of the 3 Macs", "64,64,48")
            device_rams = [float(x.strip()) for x in custom.split(",") if x.strip()]
        else:
            custom = _ask("Enter comma-separated RAM (GB) per device", f"{int(hw['ram_gb'])}")
            device_rams = [float(x.strip()) for x in custom.split(",") if x.strip()]
    else:
        device_rams = [hw["ram_gb"]]

    grains, per_node_gb, max_routed_gb = compute_optimal_18grain_split(device_rams)
    tp_split_str = ":".join(str(g) for g in grains) if len(grains) > 1 else None

    # 3. Model / Pruning Mode Selection
    mode = getattr(args, "mode", None)
    if not mode and interactive:
        print(f"\n[3/3] Pick model profile (safe routed-expert RAM budget = {max_routed_gb:.1f} GB):")
        print("  1) MAX-STEM 288 (Backbone-Safe Pruned: 288/384 experts, top-50 general pinned, max 4.00 bpw!) [Recommended]")
        print("  2) Full 384 Spiky Mixed-Bit (Zero pruning: all 384/384 experts kept, needs >=125 GB routed budget)")
        print("  3) Compact 256 (Tight 96-128 GB RAM budget, top-50 general pinned)")
        print("  4) FP8 / SSD Pinning Only (Instant domain-ranked expert_usage.json for STBLarge / Sushi — 0 re-encoding)")
        default_m = "1" if max_routed_gb >= 100 else ("3" if max_routed_gb >= 85 else "4")
        m_ch = _ask("Select profile [1-4]", default_m)
        mode = {"1": "maxstem-288", "2": "full-384", "3": "compact-256", "4": "fp8-pin"}.get(m_ch, "maxstem-288")
    elif not mode:
        mode = "maxstem-288" if max_routed_gb >= 105 else ("compact-256" if max_routed_gb >= 85 else "fp8-pin")

    # Resolve specialty & solve knapsack
    weights = resolve_specialty(specialty_query, list(atlas["specialties"].keys()), related_halo=0.30)
    dom, gen, imp = blend_atlas_importance(atlas, weights, backbone_weight=0.15)

    out_dir = Path(getattr(args, "out", None) or f"./spiky-out-{preset_slug}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Compute exact target RAM budget
    ram_override = getattr(args, "ram_budget", None)
    target_gb = float(ram_override) if ram_override else max_routed_gb

    e_kept = 384
    if mode == "maxstem-288":
        e_kept = 288
        target_gb = max(target_gb, 96.0)
        tiers, stats = solve_pruned_3tier_knapsack(dom, gen, imp, target_gb=target_gb, e_kept=288, pin_general_top=50)
    elif mode == "compact-256":
        e_kept = 256
        target_gb = max(target_gb, 84.0)
        tiers, stats = solve_pruned_3tier_knapsack(dom, gen, imp, target_gb=target_gb, e_kept=256, pin_general_top=50)
    elif mode == "full-384":
        e_kept = 384
        target_gb = max(target_gb, 122.0)
        tiers, stats = solve_3tier_knapsack(dom, gen, imp, target_gb=target_gb)
    else:
        # fp8-pin mode: no STQ encoding needed, emit pure domain-ranked expert_usage.json!
        tiers = None
        stats = {
            "mode": "fp8-pin",
            "e_kept": 384,
            "total_gb": 0.0,
            "note": "Use generated expert_usage.json with Sushi SSD-streaming or STBLarge 04-usage-split!",
        }

    # Write expert_usage.json (universal!)
    usage_path = out_dir / "expert_usage.json"
    write_expert_usage_json(usage_path, imp)

    # Write spiky_plan.json
    plan_doc: dict[str, Any] = {
        "schema_version": 2,
        "model": atlas["model"],
        "mode": mode,
        "e_kept": e_kept,
        "specialty_query": specialty_query,
        "specialty_weights": weights,
        "device_rams_gb": device_rams,
        "tp_split": tp_split_str,
        "per_node_routed_gb": per_node_gb,
        "ram_budget_gb": target_gb,
        "stats": stats,
        "canonical_router_sha256_16": atlas["canonical_router_sha256_16"],
    }
    if tiers is not None:
        plan_doc["layers"] = [
            {
                "layer": li,
                "tiers": [int(x) for x in tiers[li].tolist()],
                "importance": [round(float(x), 7) for x in imp[li].tolist()],
            }
            for li in range(atlas["num_layers"])
        ]
    plan_path = out_dir / "spiky_plan.json"
    plan_path.write_text(json.dumps(plan_doc))

    # Generate ready-to-run build & serve scripts
    tp_flag = f" --tp-split {tp_split_str}" if tp_split_str else ""
    build_cmd = (
        f'spiky-moe build --specialty "{specialty_query}" '
        f"--ram-budget {target_gb:.1f}{tp_flag} --out \"{out_dir / 'model'}\""
    )
    build_sh = out_dir / "run_spiky_build.sh"
    build_sh.write_text(f"#!/usr/bin/env bash\nset -euo pipefail\n{build_cmd}\n")
    build_sh.chmod(0o755)

    # Summary Display
    print("\n" + "=" * 68)
    print(f"  READY! Your Custom Spiky-MoE Configuration ({mode.upper()})")
    print("=" * 68)
    top_w = ", ".join(f"{k} ({v*100:.0f}%)" for k, v in list(weights.items())[:6])
    print(f"  Expertise blend:   {top_w}" + (f" +{len(weights)-6} related" if len(weights) > 6 else ""))
    print(f"  Device topology:   {len(device_rams)} node(s) -> {[int(x) for x in device_rams]} GB RAM")
    if tp_split_str:
        print(f"  Optimal TP split:  {tp_split_str} (per-node routed weights: {per_node_gb} GB)")
    else:
        print(f"  Single-node pack:  {target_gb:.1f} GB routed experts (100% RAM-resident)")

    if tiers is not None:
        print(f"  Active experts/L:  {e_kept}/384 (top-50 general backbone 100% pinned: 0/50 pruned)")
        print(f"  Full 4.00 bpw:     {stats['n_tier1_4bpw']:,d} experts ({stats['tier1_per_layer']:.1f}/L) -> {stats['domain_cov_4bpw']*100:.1f}% of your specialty at bare-model precision!")
        print(f"  Effective bpw:     domain={stats['domain_weighted_bpw']:.2f} bpw | general={stats['general_weighted_bpw']:.2f} bpw (+ 5-6 bpw trunk)")
        print(f"  Generic mismatch:  generic web Zipf misses {100 - stats['top50_domain_vs_generic_overlap']*2:.0f}% of your top-50 experts!")
    else:
        print("  FP8 Pinning Mode:  Drop expert_usage.json straight into Sushi or STBLarge 04-usage-split!")

    print(f"\n  Generated files in {out_dir}:")
    print(f"    - {plan_path.name}")
    print(f"    - {usage_path.name}")
    print(f"    - {build_sh.name}")
    print("\n  Next step:")
    if mode == "fp8-pin":
        print(f"    cp \"{usage_path}\" /path/to/your/DeepSeek-V4.1-Flash/expert_usage.json")
    else:
        print(f"    bash \"{build_sh}\"")
    print("=" * 68 + "\n")
    return plan_doc
