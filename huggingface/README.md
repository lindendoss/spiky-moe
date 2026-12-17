---
license: mit
pretty_name: Spiky-MoE 47-Specialty DeepSeek-V4.1 Canonical Expert Atlas
task_categories:
  - text-generation
language:
  - en
tags:
  - moe
  - deepseek
  - quantization
  - mixed-precision
  - apple-silicon
  - mlx
  - medicine
  - stem
  - expert-pruning
size_categories:
  - 1K<n<10K
---

<p align="center">
  <img src="assets/spiky-moe-logo.png" alt="Spiky-MoE Logo" width="180" />
</p>

# Spiky-MoE: 47-Specialty Canonical Expert Atlas (`DeepSeek-V4.1-Flash-1214`)

> **Make a 552B frontier MoE model *spiky* on your exact scientific, medical, engineering, legal, or financial specialty — keeping full bare-model `4.00 bpw` precision inside your fields while fitting 100% RAM-resident in `128.9 GB` at `82–105+ tok/s` (`0` SSD reads).**
>
> **Pre-Baked Uncensored Model Ready to Run:** [`lindend/DeepSeek-V4.1-Flash-1214-Uncensored-Spiky-MAX-STEM-288`](https://huggingface.co/lindend/DeepSeek-V4.1-Flash-1214-Uncensored-Spiky-MAX-STEM-288) (`131.5 GiB` canonical unsliced Sushi STQ, `3,920` full `4.00 bpw` STEM+Medicine experts).

## Why This Exists
Generic web calibration misses **`83%`** of a specialist's top-50 routed experts in fine-grained MoEs (`40 layers × 384 experts`). Within a single specialty, just **`2.6%`** of experts (`10/384`) carry **`45–53%`** of router mass.

This Hugging Face repository ships:
1. **`atlas/deepseek_v41_47domains.json.gz`** (`1.28 MB`) — Canonical router activation frequencies across all **15,360 routed experts** (`40L × 384E`) for **47 specialties**:
   - **25 ABMS Clinical Medical & Surgical Specialties** (ophthalmology, internal medicine, cardiology, pulmonology, gastroenterology, nephrology, endocrinology, hematology, oncology, rheumatology, infectious disease, neurology, psychiatry, dermatology, pediatrics, OB/GYN, radiology, pathology, anesthesiology, emergency medicine, orthopedic surgery, neurosurgery, plastic surgery, urology, ENT/general surgery)
   - **13 Core Sciences, Math & Engineering Fields** (molecular biology, pharmacology, immunology, neuroscience, organic chemistry, physical chemistry, physics, pure math, applied math, electrical engineering, mechanical engineering, bioengineering, CS/systems/ML)
   - **9 Law, Regulatory, Finance & Business Domains** (patent law, corporate law, FDA regulatory, drug development, biotech finance, quant finance, finance, business strategy, general English backbone)
   - **Cryptographically Portable:** Every expert ID is keyed by the SHA-256 fingerprint (`canonical_router_sha256_16`) of its exact BF16 `layers.L.ffn.gate.weight` row, making this Atlas 100% portable across any DeepSeek-V4.1 checkpoint, repack, or inference engine (**Sushi**, **STBLarge `04-usage-split`**, **MLX**, **llama.cpp**).
2. **`presets/*/expert_usage.json`** — 6 ready-to-drop domain-ranked `expert_usage.json` profiles (for instant RAM pinning in Sushi SSD-streaming or STBLarge pure-FP8 `04-usage-split` with **zero re-encoding**!).

## Verified Live Hardware Results (`MAX-STEM 288` on 3 Mismatched Macs: `64 + 64 + 48 = 176 GB`)
- **Architecture:** `288/384` routed experts kept (`0/50` top-50 general backbone experts pruned — zero Markdown/table formatting regressions), **`3,920` full bare-model `4.00 bpw` STEM+Medicine experts (`98/layer`)**, `128.9 GB` total (**100% RAM-resident, `0.0 MB/s` SSD reads**) over `7:7:4` 80 Gbps TB5 RDMA.
- **Measured Live Speed:** **`82.2–84.7 tok/s`** 5-prompt core avg (`104.8 tok/s` code, `97.2 tok/s` typed Python, `85.1 tok/s` FDA math, `74.0 tok/s` clinical medical specialty avg).
- **Measured Live Specialist Concentration:** On a live clinical pharmacology/ophthalmology prompt, **`73%` (`11/15`)** of real hardware router firings hit the `4.00 bpw` STEM crown (`34%` of experts).

## One-Line Researcher Onboarding (Pick Specialty + Model Size + Multi-Device Split)
```bash
# Interactive wizard (auto-detects RAM, computes optimal 1/2/3-Mac 18-grain TP split):
curl -fsSL https://raw.githubusercontent.com/lindendoss/spiky-moe/main/onboard.sh | bash

# Or one-line non-interactive plan:
spiky-moe onboard \
  --specialty "ophthalmology, pharmacology, molecular biology, patent law" \
  --mode maxstem-288 \
  --devices "64,64,48" \
  --yes
```

## Pure FP8 / Zero-Encoding Quickstart (Sushi SSD-Streaming or STBLarge)
Even if you keep **100% unmodified official FP8 (`510 GB`)** weights, drop one of our `presets/*/expert_usage.json` files into your model directory so your specialty's hot experts stay pinned in head-node RAM instead of generic chat experts:
```bash
cp presets/all_medicine_stem/expert_usage.json /path/to/DeepSeek-V4.1-Flash/expert_usage.json
```

## License
MIT License — free for academic, clinical, and commercial research.
