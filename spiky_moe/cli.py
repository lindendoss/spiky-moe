"""One-command CLI for Spiky-MoE: tell it your specialty and RAM budget, get a spiky 552B model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__
from .builder import (
    DEFAULT_BASE_MXFP4_REPO,
    DEFAULT_SRC175_REPO,
    DEFAULT_SRC27_REPO,
    build_spiky_pack,
)
from .knapsack import blend_atlas_importance, default_atlas_path, load_atlas, solve_3tier_knapsack
from .onboard import run_onboarding
from .profiler import profile_docs_live
from .resolver import resolve_specialty


def cmd_atlas(args):
    atlas = load_atlas(args.atlas or default_atlas_path())
    print(f"Spiky-MoE Domain Expert Atlas: {atlas['model']} ({atlas['num_layers']}L x {atlas['num_experts']}E)")
    print(f"{'Specialty':28s} {'Tokens':>8s} {'Top-10 Share':>14s}")
    print("-" * 54)
    for name, st in atlas["specialty_stats"].items():
        print(f"{name:28s} {st['prompt_tokens']:8,d} {st['mean_top10_share']*100:13.1f}%")
    print(f"\nTotal specialties: {len(atlas['specialties'])}")


def cmd_resolve(args):
    atlas = load_atlas(args.atlas or default_atlas_path())
    weights = resolve_specialty(args.specialty, list(atlas["specialties"].keys()), related_halo=args.halo)
    print(f"Resolved specialty query: {args.specialty!r} (related_halo={args.halo:.2f})")
    for k, v in weights.items():
        bar = "#" * max(1, int(round(v * 40)))
        print(f"  {k:28s} {v*100:5.1f}%  {bar}")


def make_plan_dict(args) -> dict:
    atlas = load_atlas(args.atlas or default_atlas_path())
    weights = resolve_specialty(args.specialty, list(atlas["specialties"].keys()), related_halo=args.halo)
    custom_arr = None
    if getattr(args, "custom_profile", None):
        import numpy as np
        cp = json.loads(Path(args.custom_profile).read_text())
        custom_arr = np.array(cp["layers"], dtype=np.float64)

    dom, gen, imp = blend_atlas_importance(
        atlas,
        weights,
        backbone_weight=args.backbone,
        custom_profile=custom_arr,
    )
    tiers, stats = solve_3tier_knapsack(dom, gen, imp, target_gb=args.ram_budget, k4_boost=args.k4_boost)

    print(f"\n=== SPIKY-MOE PLAN: {args.specialty!r} ===")
    top_w = ", ".join(f"{k}={v*100:.0f}%" for k, v in list(weights.items())[:8])
    print(f"  Specialty blend:    {top_w}" + (f" (+{len(weights)-8} related)" if len(weights) > 8 else ""))
    print(f"  Domain vs generic:  {stats['top50_domain_vs_generic_overlap']:.1f}/50 top-50 overlap ({100 - stats['top50_domain_vs_generic_overlap']*2:.0f}% missed by generic web Zipf!)")
    print(f"  Routed expert size: {stats['total_gb']:.2f} GB (base 1.75bpw = {stats['base_175_gb']:.2f} GB)")
    print(f"  Tier 1 (4.00 bpw):  {stats['n_tier1_4bpw']:4d} experts ({stats['tier1_per_layer']:4.1f}/L) -> {stats['domain_cov_4bpw']*100:4.1f}% of specialty activations")
    print(f"  Tier 2 (2.70 bpw):  {stats['n_tier2_27bpw']:4d} experts ({stats['tier2_per_layer']:4.1f}/L) -> {stats['domain_cov_27bpw']*100:4.1f}% of specialty activations")
    print(f"  Tier 3 (1.75 bpw):  {stats['n_tier3_175bpw']:4d} experts (cold non-domain tail)")
    print(f"  Effective bpw:      domain={stats['domain_weighted_bpw']:.2f} bpw | general={stats['general_weighted_bpw']:.2f} bpw (+ 5-6bpw trunk!)")

    layers_out = []
    for li in range(atlas["num_layers"]):
        layers_out.append({
            "layer": li,
            "tiers": [int(x) for x in tiers[li].tolist()],
            "importance": [round(float(x), 7) for x in imp[li].tolist()],
        })

    return {
        "schema_version": 1,
        "model": atlas["model"],
        "specialty_query": args.specialty,
        "specialty_weights": weights,
        "ram_budget_gb": args.ram_budget,
        "backbone_weight": args.backbone,
        "k4_boost": args.k4_boost,
        "stats": stats,
        "canonical_router_sha256_16": atlas["canonical_router_sha256_16"],
        "layers": layers_out,
    }


def cmd_plan(args):
    plan = make_plan_dict(args)
    if args.out:
        Path(args.out).write_text(json.dumps(plan))
        print(f"\nSaved plan -> {args.out}")


def cmd_build(args):
    plan = make_plan_dict(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "spiky_plan.json").write_text(json.dumps(plan))
    build_spiky_pack(
        plan=plan,
        out_dir=out_dir,
        base_mxfp4=args.base_mxfp4,
        src27=args.src27,
        src175=args.src175,
        bento_bin=args.bento,
        metallib=args.metallib,
        tp_split=args.tp_split,
        workers=args.workers,
    )


def cmd_profile(args):
    dw = profile_docs_live(args.docs, args.endpoint, args.model, args.usage_bin, max_chunks=args.max_chunks)
    Path(args.out).write_text(json.dumps({"docs": str(args.docs), "layers": dw.tolist()}))
    print(f"Saved custom router profile -> {args.out}")


def main():
    ap = argparse.ArgumentParser(
        prog="spiky-moe",
        description="Make 552B+ MoE models spiky on your exact specialty and related fields.",
    )
    ap.add_argument("--version", action="version", version=f"spiky-moe {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_at = sub.add_parser("atlas", help="List all 47 pre-profiled specialties in the Domain Expert Atlas")
    p_at.add_argument("--atlas", default=None)
    p_at.set_defaults(func=cmd_atlas)

    p_ob = sub.add_parser("onboard", help="Interactive one-line researcher onboarding: pick specialty, model mode, & multi-device split")
    p_ob.add_argument("--specialty", default=None, help="Optional plain-English specialty (skips interactive prompt)")
    p_ob.add_argument("--mode", choices=["maxstem-288", "full-384", "compact-256", "fp8-pin"], default=None)
    p_ob.add_argument("--devices", default=None, help='Comma-separated RAM (GB) per device, e.g. "64,64,48" or "192"')
    p_ob.add_argument("--ram-budget", type=float, default=None, help="Optional routed-expert RAM budget override in GB")
    p_ob.add_argument("--out", default=None, help="Output directory for spiky_plan.json, expert_usage.json, and launch script")
    p_ob.add_argument("--atlas", default=None)
    p_ob.add_argument("--yes", action="store_true", help="Non-interactive mode using auto-detected defaults")
    p_ob.set_defaults(func=run_onboarding)

    p_res = sub.add_parser("resolve", help="Preview how a specialty string maps to Atlas fields + related halo")
    p_res.add_argument("specialty", help='e.g. "immunology, CAR-T, oncology, patent law"')
    p_res.add_argument("--atlas", default=None)
    p_res.add_argument("--halo", type=float, default=0.30, help="Related-field halo weight (default 0.30)")
    p_res.set_defaults(func=cmd_resolve)

    for name, fn, help_txt in [
        ("plan", cmd_plan, "Run 3-tier rate-distortion knapsack for your specialty and RAM budget"),
        ("build", cmd_build, "End-to-end one-command builder: plan + Range-fetch + 4bpw encode + splice"),
    ]:
        p = sub.add_parser(name, help=help_txt)
        p.add_argument("--specialty", required=True, help='Natural-language specialty, e.g. "ophthalmology, pharmacology, FDA regulation, patent law"')
        p.add_argument("--ram-budget", type=float, default=129.0, help="Target routed-expert size in GB (120-185 GB; default 129.0 GB for 176-192 GB RAM)")
        p.add_argument("--backbone", type=float, default=0.15, help="General-English backbone weight (default 0.15)")
        p.add_argument("--halo", type=float, default=0.30, help="Related-field halo propagation (default 0.30)")
        p.add_argument("--k4-boost", type=float, default=2.0, help="Spikiness boost for 4.00 bpw Tier-1 bare-model experts (default 2.0)")
        p.add_argument("--atlas", default=None)
        p.add_argument("--custom-profile", default=None, help="Optional JSON from `spiky-moe profile --docs ...`")
        if name == "plan":
            p.add_argument("--out", default=None, help="Optional output plan JSON path")
        else:
            p.add_argument("--out", required=True, help="Output directory for ready-to-serve Spiky-MoE model")
            p.add_argument("--base-mxfp4", default=DEFAULT_BASE_MXFP4_REPO)
            p.add_argument("--src27", default=DEFAULT_SRC27_REPO)
            p.add_argument("--src175", default=DEFAULT_SRC175_REPO)
            p.add_argument("--bento", default="bento", help="Path to Sushi `bento` encoder binary")
            p.add_argument("--metallib", default=None, help="Path to sushi.metallib")
            p.add_argument("--tp-split", default=None, help='Optional 18-grain TP split, e.g. "7:7:4" for 64+64+48 GB cluster')
            p.add_argument("--workers", type=int, default=8)
        p.set_defaults(func=fn)

    p_pr = sub.add_parser("profile", help="Live-profile a custom folder of your own PDFs/papers/code")
    p_pr.add_argument("--docs", required=True, help="Folder of local .txt/.md/.pdf/code files")
    p_pr.add_argument("--endpoint", default="http://127.0.0.1:8081")
    p_pr.add_argument("--model", default="DeepSeek-V4.1-Flash-1214-Uncensored-Sushi-STQ-2.7bpw")
    p_pr.add_argument("--usage-bin", required=True, help="Path passed to SUSHI_PROFILE_EXPERTS")
    p_pr.add_argument("--max-chunks", type=int, default=80)
    p_pr.add_argument("--out", required=True)
    p_pr.set_defaults(func=cmd_profile)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
