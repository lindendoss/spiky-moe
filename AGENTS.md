# AGENTS.md — Autonomous Agent Guide for `spiky-moe`

This repository builds **domain-targeted, mixed-precision, RAM-resident MoE packs** (`DeepSeek-V4.1-Flash-1214` and compatible Sushi STQ MoE checkpoints) tailored to a user's exact specialty and hardware RAM ceiling.

> **Mental model:** `spiky-moe` is **Post-Training Mixed-Precision Quantization (PTQ) & Selective Expert Pruning**, not fine-tuning. Zero gradient steps are run. Every high-bit expert comes directly from the bare native MXFP4 checkpoint re-encoded to near-lossless `4.00 bpw` STQ (`pair1-w16-v1`, `0.9976` cosine similarity).

---

## Standard Agent Workflow (4 Steps)

### 1. Discover Specialties & Resolve User Intent
Ask the user for (a) their **specialty / domains** and (b) their **total usable RAM** (single Mac or multi-Mac cluster). Then preview the weighted Atlas blend:

```bash
spiky-moe atlas
spiky-moe resolve "<user specialty string>"
```

- The bundled canonical Atlas (`atlas/deepseek_v41_47domains.json.gz`, `1.28 MB`) covers **47 pre-profiled specialties** (25 clinical medical & surgical specialties, basic sciences, chemistry, physics, engineering, math, CS/AI, drug development, FDA regulation, patent & corporate law, biotech/quant/corporate finance, and strategy).
- Umbrella presets work automatically: `"all medicine"`, `"physician"`, `"doctor"`, `"all science"`, `"science"`, `"biotech"`, `"life sciences"`.
- Related-field halo (`--halo 0.30` default) automatically protects neighboring disciplines; `--backbone 0.15` preserves general English fluency and instruction following.

### 2. Plan the Bit Allocation (Instant, Zero Downloads)
Pick `--ram-budget` (routed experts GB) leaving ~`15–20%` RAM for trunk (`~4–5 GB`), DSpark (`~2 GB`), KV cache, and macOS/OS headroom:

| Hardware Unified Memory | Recommended `--ram-budget` (GB) | Layout (`--tp-split`) |
|---|---:|---|
| 1× 192 GB Mac Studio | `135–145` | *(omit — single-node un-sliced)* |
| 1× 256 GB Mac Studio | `180–195` | *(omit — single-node un-sliced)* |
| 3× Macs (`64 + 64 + 48 = 176 GB`) | `128–129` | `--tp-split 7:7:4` *(18 grains)* |
| 3× Macs (`64 + 64 + 64 = 192 GB`) | `138–142` | `--tp-split 6:6:6` *(18 grains)* |
| 2× Macs (`96 + 96 = 192 GB`) | `138–142` | `--tp-split 9:9` *(18 grains)* |

Run the convex 3-tier knapsack planner and show the user the expected Tier-1 (`4.00 bpw`), Tier-2 (`2.70 bpw`), Tier-3 (`1.75 bpw`), and domain-weighted `bpw` numbers before starting a long build:

```bash
spiky-moe plan \
  --specialty "<user specialty string>" \
  --ram-budget 129 \
  --out spiky_plan.json
```

### 3. Optional: Blend User's Own Local Documents (`--docs`)
If the user has a private folder of PDFs, notes, or code and a running Sushi server compiled with `patches/sushi_route_profiler.patch`:

```bash
# Start Sushi with: SUSHI_PROFILE_EXPERTS=/tmp/usage.bin sushi serve ...
spiky-moe profile \
  --docs ~/my-papers \
  --endpoint http://127.0.0.1:8081 \
  --usage-bin /tmp/usage.bin \
  --out custom_profile.json

spiky-moe plan \
  --specialty "<user specialty>" \
  --custom-profile custom_profile.json \
  --ram-budget 129
```

Always unset `SUSHI_PROFILE_EXPERTS` after profiling so production serving has zero overhead.

### 4. Build, Verify, and Serve
```bash
spiky-moe build \
  --specialty "<user specialty>" \
  --ram-budget 129 \
  --bento /path/to/sushi/zig-out/bin/bento \
  --metallib /path/to/sushi/zig-out/lib/sushi.metallib \
  --out ~/models/spiky-custom
```

---

## Hard Operational Guardrails (Do Not Violate)

1. **`config.json` `expert_quant.k` MUST equal `4`:** Any pack containing `4.00 bpw` (`n=64`) experts will fail Sushi load with `Exl3TrellisGeometry` if `expert_quant.k` is still `3.5`. `builder.py` sets this automatically — never overwrite `config.json` with a stale `2.7bpw` copy.
2. **Router bijection verification is mandatory:** Never splice experts across checkpoints by raw integer index; always align via exact 384/384 BF16 `layers.L.ffn.gate.weight` row matching (`canonical_router_sha256_16` in the Atlas).
3. **16 KiB page alignment on `trellis_pm`:** Sushi's `pair_major` loader requires every `.trellis_pm` tensor to start on a `16,384`-byte file boundary (`write_aligned_safetensors`).
4. **Tight-RAM Metal prefill guard:** When running near the RAM ceiling (e.g., `129 GB` experts in `176 GB` cluster RAM), launch Sushi with `--prefill-chunk-max 512` (not `2048`) to prevent transient Metal scratch OOM during warmup.
5. **Engram preservation on multi-Mac clusters:** Never delete a donor directory until checking `find <model_dir> -type l` — materialize or `mv` any symlinked `engram-model-*.safetensors` shards into the target directory first.
6. **Disk safety during encoding:** Temporary FP32 input shards for `bento quant` are `~141 MB` per expert. Keep sub-batches small (`16–28` experts) and delete temp FP32 inputs immediately after each batch finishes.
7. **Post-boot verification checklist:** After booting the finished pack in Sushi, verify all four lines in server logs before declaring success:
   - `[expert-exl3] engaged K=4 codebook=pair1 window=16`
   - `every routed expert resident`
   - `workspace 0.000 GB, bounce 0.000 GB`
   - `routes read no SSD`

---

## Codebase Map

| File | Responsibility |
|---|---|
| `spiky_moe/cli.py` | Entry point (`atlas`, `resolve`, `plan`, `build`, `profile`) |
| `spiky_moe/resolver.py` | Plain-English specialty -> 47-domain weights + related-field halo + presets |
| `spiky_moe/knapsack.py` | 3-tier convex rate-distortion knapsack (`4.00 / 2.70 / 1.75 bpw`) |
| `spiky_moe/builder.py` | HTTP-Range donor reader, MXFP4 decode, `bento quant --k 4`, `pair_major` splicer |
| `spiky_moe/profiler.py` | Optional live `--docs` router profiler |
| `atlas/deepseek_v41_47domains.json.gz` | Pre-profiled 47-specialty canonical Expert Atlas (`40L × 384E`) |
| `patches/sushi_route_profiler.patch` | 25-line env-gated `SUSHI_PROFILE_EXPERTS` hook for Sushi v1.10.0 |
