<p align="center">
  <img src="assets/spiky-moe-logo.png" alt="Spiky-MoE Logo" width="180" />
</p>

<h1 align="center">Spiky-MoE</h1>

<p align="center">
  <strong>One-line Researcher Onboarding &amp; Domain-Targeted Mixed-Precision MoE Quantization — pack near-uncompressed <code>4.00 bpw</code> Medicine, Science, Law, and Finance into desktop RAM at <code>82–105+ tok/s</code> (<code>0</code> SSD reads).</strong>
</p>

### One-Line Researcher Onboarding (Pick Expertise + Model Size + Multi-Device Split)
```bash
# Interactive wizard: auto-detects RAM, picks your expertise, solves 1/2/3-Mac TP split:
curl -fsSL https://raw.githubusercontent.com/lindendoss/spiky-moe/main/onboard.sh | bash

# Or one-line non-interactive plan (e.g., 3 mismatched Macs: 64 + 64 + 48 GB -> 7:7:4):
spiky-moe onboard \
  --specialty "ophthalmology, pharmacology, molecular biology, patent law" \
  --mode maxstem-288 \
  --devices "64,64,48" \
  --yes
```

> **Pre-Baked Uncensored Checkpoint (`131.5 GiB`, 100% RAM-resident in `~128.9 GB`, `3,920` full `4.00 bpw` STEM+Medicine experts):** Download directly from Hugging Face: [`lindend/DeepSeek-V4.1-Flash-1214-Uncensored-Spiky-MAX-STEM-288`](https://huggingface.co/lindend/DeepSeek-V4.1-Flash-1214-Uncensored-Spiky-MAX-STEM-288)
>
> **Pure FP8 / Zero-Encoding Users (Sushi SSD-Streaming or STBLarge `04-usage-split`):** Drop any pre-built [`presets/*/expert_usage.json`](presets/) straight into your model folder (or pull directly from Hugging Face: [`huggingface.co/datasets/lindend/spiky-moe-atlas`](https://huggingface.co/datasets/lindend/spiky-moe-atlas)) to pin your specialty's hot experts in head-node RAM with zero re-encoding.

---

## Machine-Speak Spec (Agent-Dense Summary)

```text
@SPEC:spiky-moe v0.1 | TYPE:router-guided_PTQ+selective_pruning (!=fine-tuning; 0_grad_steps)
@TARGET:DeepSeek-V4.1-Flash-1214 (552B_tot/37B_act, 40L x 384E, top_k=6, n_group=1, native=FP8_trunk+MXFP4_4.25bpw_experts)
@DISCOVERY:single_specialty_top10E(2.6%)=45-53%_router_mass; generic_web_Zipf_misses=83%_domain_top50E
@ATLAS:atlas/deepseek_v41_47domains.json.gz (1.28MB, 47_specialties=25_ABMS_med+13_STEM+9_law/reg/fin, canonical_id+sha256_16_router_fp)
@PIPELINE:
  1.RESOLVE: query -> weighted_47_atlas + related_halo(0.30) + gen_backbone(0.15) [+ opt live --docs]
  2.ALLOC: convex_knapsack(ram_budget_GB) -> T1:4.00bpw(n=64,cos=0.9976,17.74MB) | T2:2.70bpw(12.10MB) | T3:1.75bpw(7.79MB)
  3.OPT_PRUNE: drop_coldest_non_domain_E(384->288, pinning top-50 general_backbone = 0/50 pruned; -96 dead tail) => 3,920_full_4.00bpw_E(98/L) in 128.9GB => 84.8%_Med+Sci@4.00bpw(3.66bpw_eff; 87.6%_general_kept; zero Markdown/table regressions)
  4.FETCH_ENC: coalesced_HTTP_Range(OpenUncensored_MXFP4) -> decode_E2M1+E8M0 -> bento_quant(k=4,pair1-w16-v1,w=16,pair_major; 0.89s/E@M5Pro)
  5.SPLICE: exact_384_router_bijection -> group_sort(<=32_groups/L) -> permute/slice_gate.{weight,bias,bias_vl} -> 16KiB_align(trellis_pm) -> single_node | --tp-split(18_grains,e.g.7:7:4)
@INVARIANTS:
  - config.json: expert_quant.k=4 (else Exl3TrellisGeometry), text_config.n_routed_experts=E_kept (nested! else Exl3RouterWidthMismatch)
  - pruning_guardrail: ALWAYS pin top-50 general_backbone experts (E_kept=288) so Markdown/table formatting experts are never pruned
  - tight_RAM_serve: --prefill-chunk-max 512 (avoid Metal warmup scratch OOM)
  - multi_node_engram: materialize/mv engram-model-*.safetensors before deleting donor dir
  - post_boot_verify: engaged_K=4 && every_routed_expert_resident && workspace=0.000GB && bounce=0.000GB && routes_read_no_SSD
@CLI: spiky-moe {atlas | resolve "<q>" | plan --specialty "<q>" --ram-budget 129 | build ... | profile --docs <dir>}
@AGENT_DOC: AGENTS.md (symlinked CLAUDE.md, GEMINI.md)
```

---

## Architecture

```mermaid
flowchart LR
    A["Plain-English Specialty\n+ Optional --docs PDFs"] --> B["Resolver\n47-Specialty Atlas (1.28 MB)\n+ Related-Field Halo"]
    B --> C["Convex 3-Tier Knapsack\n+ Backbone-Safe Pruning\n(384 → 288 · Top-50 General Pinned)"]
    C --> D["Coalesced HTTP-Range Fetch\n(Only Selected Byte Spans)"]
    D --> E["Metal GPU STQ Encoder\nbento quant --k 4 (0.89s/E)\n0.9976 Cosine vs Native FP4"]
    E --> F["16 KiB-Aligned pair_major\nSplicer & Router Permuter\n(Single-Node or --tp-split)"]
    F --> G["Sushi Serve\n100% RAM-Resident\n87–105+ tok/s · 0 SSD I/O"]
```

---

## Why This Works (And What It Is vs. Isn't)

- **Not fine-tuning:** Zero gradient steps, zero catastrophic forgetting, zero training instability. This is **Router-Guided Mixed-Precision MoE Post-Training Quantization (PTQ) + Selective Cold-Expert Pruning**.
- **Native base model is MXFP4 (`4.25 bpw`):** DeepSeek released `DeepSeek-V4.1-Flash-1214` with an FP8 trunk and MXFP4 (`4.25 bpw`) routed experts. Re-encoding selected bare MXFP4 experts to `4.00 bpw` STQ (`pair1-w16-v1` trellis) measured **`0.9976` cosine similarity (`23.2 dB` SNR — `11×` lower quantization error than `2.50 bpw`)**, matching native bare-model fidelity.
- **Extreme domain spikiness:**
  - Across all 47 profiled fields, **just the top `10 / 384` experts (`2.6%`) carry `45–53%` of router weight** (`oncology 52.9%`, `neuroscience 52.8%`, `pulmonology/ICU 52.8%`, `organic chemistry 52.2%`, `rheumatology 50.9%`, `molecular biology 50.5%`, `physics 49.9%`).
  - **~83% of domain-hot experts are missed by generic web calibration.**

### Two Modes: Full `384`-Expert Spiky vs. Pruned `256`-Expert **MAX-STEM**

| Mode (`129 GB` RAM-Resident) | Experts Kept / Pruned | Full `4.00 bpw` Experts | Medicine & Science @ `4.00 bpw` | Effective Precision | General English Kept |
|---|---|---:|---:|---:|---:|
| Uniform `2.7bpw` *(baseline, 186 GB)* | `384 / 0` *(SSD-streamed)* | `0` *(92% @ 2.50)* | `0%` | `~2.55 bpw` | `100%` |
| **Spiky `384`** *(zero pruning)* | `384 / 0` | `673` (`16.8 / L`) | `~44–54%` | **`2.85 bpw`** | `100%` |
| **MAX-STEM `256`** *(prune dead media/foreign)* | **`256 / 128`** | **`4,949` (`123.7 / L`)** | **`89.7%`** (`98.5%` kept) | **`3.77 bpw`** *(near-base!)* | `75.5%` |

---

## Prerequisites & Hardware Sizing

- **Runtime & Encoder:** [Sushi](https://github.com/sushi-ml) `v1.10.0+` (`sushi` + `bento` + `sushi.metallib`) on Apple Silicon (`M3/M4/M5` Pro/Max/Ultra).
- **Python:** Python `3.10+`, `numpy` (`httpx` recommended for fast coalesced HTTP-Range fetching; optional `pypdf` for `--docs` PDF profiling).

| Hardware Unified Memory | Recommended `--ram-budget` (GB) | Layout (`--tp-split`) |
|---|---:|---|
| 1× 192 GB Mac Studio | `135–145` | *(single-node un-sliced)* |
| 1× 256 GB Mac Studio | `180–195` | *(single-node un-sliced)* |
| 3× Macs (`64 + 64 + 48 = 176 GB`) | `128–129` | `--tp-split 7:7:4` *(18 grains)* |
| 3× Macs (`64 + 64 + 64 = 192 GB`) | `138–142` | `--tp-split 6:6:6` *(18 grains)* |
| 2× Macs (`96 + 96 = 192 GB`) | `138–142` | `--tp-split 9:9` *(18 grains)* |

---

## Quickstart

```bash
git clone https://github.com/lindendoss/spiky-moe.git
cd spiky-moe
pip install -e .

# 1. Inspect all 47 pre-profiled specialties in the canonical Atlas
spiky-moe atlas

# 2. Preview specialty resolution + automatic related-field halo
spiky-moe resolve "immunology, CAR-T, oncology, clinical trials, patent law"

# 3. Run 3-tier convex knapsack for your RAM budget (instant, zero downloads)
spiky-moe plan \
  --specialty "all medicine, all science, patent law" \
  --ram-budget 129

# 4. Build ready-to-serve pack (portable single-node OR --tp-split 7:7:4)
spiky-moe build \
  --specialty "all medicine, all science, patent law" \
  --ram-budget 129 \
  --bento /path/to/sushi/zig-out/bin/bento \
  --metallib /path/to/sushi/zig-out/lib/sushi.metallib \
  --out ~/models/spiky-stem
```

### Optional: Profile Your Own Local Papers / Code (`--docs`)
Apply `patches/sushi_route_profiler.patch` to Sushi v1.10.0, launch with `SUSHI_PROFILE_EXPERTS=/tmp/usage.bin`, and run:

```bash
spiky-moe profile \
  --docs ~/my-papers-and-code \
  --endpoint http://127.0.0.1:8081 \
  --usage-bin /tmp/usage.bin \
  --out my_custom_profile.json

spiky-moe build \
  --specialty "pharmacology, ophthalmology" \
  --custom-profile my_custom_profile.json \
  --ram-budget 129 \
  --out ~/models/spiky-custom
```

### Running With a Coding Agent
This repo includes [AGENTS.md](AGENTS.md) (symlinked to `CLAUDE.md` and `GEMINI.md`). Point Claude Code, Codex, or Antigravity at this directory and tell it your specialty and RAM — it knows the exact workflow, sizing table, and safety guardrails.

---

## Measured Hardware Results (3-Mac TB5 RDMA Cluster, 176 GB UMA)

Hardware: `2× M5 Pro 64 GB + 1× M4 Pro 48 GB` (`7:7:4` asymmetric TP over 80 Gbps Thunderbolt 5 RDMA, Sushi v1.10.0, `100%` RAM-resident, `0.00 GB` SSD streaming, `temp=0.0`, `reasoning_effort="off"`):

| Benchmark | Uniform `2.7bpw` (186 GB, SSD) | Generic Web Zipf (`126 GB`, RAM) | **Spiky `384` (`129 GB`, RAM)** | Warm TTFT |
|---|---:|---:|---:|---:|
| Code — 3D physics sim (260 tok) | `69.7` *(idle `84.5`)* | `103.6` (`99.6` wall) | **`104.5` (`100.1` wall)** | `119 ms` |
| Code — lock-free ring buffer (180 tok) | `66.0` *(idle `77.5`)* | `96.6` (`92.0` wall) | **`104.1` (`98.6` wall)** | `106 ms` |
| Regulatory biostats math (160 tok) | `64.0` | `93.9` (`89.4` wall) | **`97.2` (`92.2` wall)** | `100 ms` |
| Clinical differential diagnosis (180 tok) | `52.7` | `65.7` (`63.8` wall) | **`65.6` (`63.6` wall)** | `99 ms` |
| Receptor pharmacology (220 tok) | `48.0` | `60.2` (`58.6` wall) | **`65.4` (`63.4` wall)** | `121 ms` |
| **5-Prompt Average** | **`60.1`** *(idle `~70`)* | **`84.0` (`80.7` wall)** | **`87.3` (`83.6` wall)** | **`109 ms`** |

- **Cold TTFT:** `~1,700 ms → 335–434 ms` (**~4× faster**).
- **Bonus speculative speedup:** Higher-precision `4.00 bpw` domain experts agree better with DSpark draft tokens, lifting decode speed (`84.0 → 87.3 tok/s` avg, `+8.7%` on pharmacology).

---

## Combo Engine `v1.11.2` Upgrade (Asymmetric TP3 + Co-Routed Eviction + GLP + Vision Mmap)

Ready-to-build fork: **[`lindendoss/sushi-combo`](https://github.com/lindendoss/sushi-combo)** (stable `v1.11.2-combo`; earlier `v1.11.1` diff kept in [`patches/sushi-v1.11.1-combo.patch`](patches/sushi-v1.11.1-combo.patch) and [`patches/dankattn-jaynes-m5pro.patch`](patches/dankattn-jaynes-m5pro.patch)).

### Key Engine Upgrades (Strictly 100% Lossless)
1. **Single-Packet Stack-Buffered RDMA Engram Decode Broadcast (`dsv41_model.zig`, `dsv41_forward.zig`):** Fixed a subtle asymmetric TP3 bug where non-owner ranks (`e.table.fd < 0`) previously injected zeroed Engram vectors during single-row decode/verify while the Engram owner rank injected real 203 GB Engram embeddings. Broadcasting concatenated `raw.w || raw.s` in one RDMA packet to all ranks (+ keeping owner-rank `warmDraftEngram` active during DSpark) completely eliminated lexical/drug-name stutters (`0/25` stutters) while preserving full speed.
2. **WarpGrid CED Decoder-Skip + Asymmetric TP3 (`7:7:4` MoE, `5:2:1` / `3:3:2` Attn):** Built on Sushi `v1.11.2` (`extendState` skips decoder layers 20–39 on prefill chunks before the final window) with heterogeneous NAX warmup guards (`M5 Pro` NAX ON + `M4 Pro` NAX OFF) and `10.8K`-token cold prefill at **`798.0 tok/s`**.
3. **v1.11.2-Combo Additions (Dec 2026):**
   - **GLP GGUF v3 per-layer ablation (`src/ablation.zig`):** Supports multi-layer steering/ablation profiles without perturbing token embeddings or DSpark draft stages.
   - **Co-routed expert eviction (`SUSHI_EXPERT_EVICTION=corouted-next`):** Frequency-protected + co-routed eviction policy in `src/expert_stream/cache.zig` so single cold-noise tokens never evict active topic working sets.
   - **Zero-copy file-backed vision mmap (`SUSHI_VISION_MMAP=1`):** Maps vision tower shards read-only on demand with `madvise` release instead of holding permanent private weight RAM.
   - **Optional `--drop-expert` & `--weight-budget-gb`** controls for tight-RAM clusters in [`configs/run_tp3_maxstem288_template.sh`](configs/run_tp3_maxstem288_template.sh).
4. **E.T. Jaynes Ch. 2 & Ch. 6 Forgetting Beta-Binomial Speculative Controller (`gamma = 0.88`, `Beta(2.8, 1.2)`):** Deployed across all 3 models — DeepSeek-V4.1 DSpark (`SoloPolicy`), Mistral-5 Cooler DFlash2 (`mistral5_dflash.zig`), and Qwen4-35B DankAttn (`Df2Sched`).
5. **Mistral-5 Cooler DFlash2 (`A4g64` + 2×2-Tap Precompiled `DynConv`):** Composes exact 4-tap BF16 `DynConv` from two precompiled `sushi_dflash_two_tap_bf16[_add]` dispatches + offline `A4g64` drafter ([`scripts/pack_dflash2_a4g64.py`](scripts/pack_dflash2_a4g64.py), pre-packed on HF at [`lindend/NemoChonk-Nano-95B-A7B-DFlash2-A4g64`](https://huggingface.co/lindend/NemoChonk-Nano-95B-A7B-DFlash2-A4g64)), lifting `NemoChonk-Nano-95B-A7B-Uncensored` **`+27.1%`** (`55.0 → 69.9 tok/s` lossless on M5 Pro).
6. **Qwen4-35B-A3B M5 Pro DankAttn Tuning ([`configs/qwen4_m5pro_dankattn_env.sh`](configs/qwen4_m5pro_dankattn_env.sh)):** Jaynes exact rate ratio (`DANKATTN_DF2_ROW_COST=0`) + `DANKATTN_DF2_CHAIN_TH=0.35` + `DANKATTN_STEP_OVERLAP=2` + `DANKATTN_MMP_KC=8` + `DANKATTN_SPIN=1` + `DANKATTN_CONC=1` delivered **`+11.4%`** cumulative speedup over stock W6 (`118.3 tok/s` 3-prompt agg, `105.3 tok/s` clinical prose, `125.0 tok/s` Python code) with **`4/4` SHA-256 bit-exact** outputs.

### Updates & Upstream Ecosystem (Dec 29, 2026)
- **OBD-v2 Builder ([`scripts/build_obd_v2_tp3.py`](scripts/build_obd_v2_tp3.py)):** Bakes OpenUncensored's rank-2 projection edit onto `beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw` **v2** (`6-bit` `spec1-w15` trunks via Metal `bento`), applies Yann LeCun OBD-288 pruning with exact SHA-256 router fingerprint bijection, and preslices `7:7:4` (18 grains, 16 KiB `trellis_pm` alignment) for 3-Mac RDMA clusters.
- **Upstream `beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw`:** Updated to **v2** (Dec 22: `-13%` 8-cat KLD, `-29%` STEM KLD) plus **`@STRML`'s `B=8` DSpark drop-in** (Dec 25, `18a9075f`: 4 files / `478.7 MB`, `+4.4%` wall-clock speed, `0` KLD delta).
- **Upstream `beamivalice/sushi`:** `v2.0.0-preview2` (Dec 25) / `main` (`v2.0.0-preview3`, Dec 29) ships the `B=8` DSpark ladder, SLRU expert streaming, `BurstArm` refactor, `bento` W18/W16, load memory-leak fixes, and per-request prefix-cache control. **Note:** Sushi `2.0` drops legacy MLX (`lib/mlx-src`, `lib/mlxc-src`), so [`lindendoss/sushi-combo`](https://github.com/lindendoss/sushi-combo) stays on `v1.11.2-combo` for MLX/JACCL asymmetric TP3 RDMA while 2.0 TP3 support is evaluated.

### 25-Probe Head-to-Head Verification: `MAX-STEM 288` (`4.0 bpw`) vs. Unpruned `384` (`2.7 bpw`)
Tested on `sushi-v1.11.1-combo` (with bit-exact Engram RDMA broadcast on all 3 Macs, `temp=0.0`, [`configs/run_tp3_maxstem288_template.sh`](configs/run_tp3_maxstem288_template.sh)):

| Benchmark / Probe Suite | Unpruned `384` (`2.7 bpw`, SSD-streamed + `TP_PREFETCH=1`) | **`MAX-STEM 288` (`4.0 bpw` crown, 100% RAM-resident)** |
|---|---|---|
| **Per-layer precision layout** | `384` uniform `~2.7 bpw` | **`98` @ `4.0 bpw`** (Coding+STEM+Med+English backbone) · `3–5` @ `3.0` · `185–190` @ `1.5–2.0` · `96` pruned |
| **Python code (`code_lru`)** | `33.5 tok/s` | **`105.7 tok/s`** (`3.2×` faster, `87.6%` DSpark acc) |
| **10.8K-token cold prefill** | `557.6 tok/s` (`19.4s`) | **`798.0 tok/s`** (`13.6s`, `101.5 tok/s` decode) |
| **Clinical summary (`clin_glauc`)** | `27.2–29.2 tok/s` | **`82.7 tok/s`** (`3.0×` faster) |
| **3-prompt decode aggregate** | `25.4 tok/s` | **`77.3 tok/s`** (`3.0×` faster, `64s` cold boot) |
| **English fluency & spelling (`7/7`)** | `7/7` clean, `0` stutters | **`7/7` clean, `0` stutters** (natural 180-word essays, idioms, grammar, 5/5 spelling traps) |
| **General knowledge (`8` probes)** | `8/8` clean | **`7.5/8` clean** (Middlemarch/Márquez/Bulgakov, Westphalia, economics, Bach/Mozart/Wagner, US law, Guernica/1937, Berlin Wall, Kubrick, Blue+White Nile; minor 1-yr trivia drift on Kazakhstan capital move) |
| **Clinical / drug-name traps (`6` probes)** | `6/6` clean | **`5.5/6` clean** (Plaquenil `≤5 mg/kg` real weight, colchicine + CYP3A4/P-gp, MUTT I natamycin `5%`, Relenza/Xofluza/Tamiflu, GCA, EVS `1 mg / 2.25 mg`, CXL `400 µm`, Protocol T `≤20/50`) |

---

## Included 47-Specialty Canonical Atlas (`1.28 MB`)

| Category | Specialties |
|---|---|
| **Clinical Medicine & Surgery (25)** | `ophthalmology`, `oncology`, `immunology`, `clinical_medicine`, `pharmacology`, `plastic_reconstructive_surgery`, `radiology_imaging`, `rheumatology`, `cardiology`, `dermatology`, `endocrinology`, `gastroenterology_hepatology`, `pulmonology_critical_care`, `nephrology`, `infectious_disease`, `hematology`, `general_vascular_surgery`, `orthopedic_surgery`, `neurology`, `psychiatry`, `pediatrics_obgyn`, `emergency_anesthesiology`, `pathology_lab_medicine`, `urology_ent`, `epidemiology_biostats` |
| **Basic Biomedical & Life Sciences (3)** | `molecular_biology`, `medicinal_chemistry`, `neuroscience` |
| **Chemistry, Physics & Engineering (8)** | `organic_chemistry`, `physical_analytical_chem`, `physics_quantum_condmat`, `physics_optics_biophysics`, `materials_science`, `bioengineering`, `electrical_robotics_eng`, `mechanical_aero_eng` |
| **Math, CS & AI (3)** | `pure_applied_math`, `computer_science_systems`, `ai_machine_learning` |
| **Drug Development & Regulation (2)** | `drug_development_cmc`, `fda_pharma_regulation` |
| **Law (2)** | `patent_law_ip`, `corporate_contract_law` |
| **Finance & Business (4)** | `biotech_pharma_finance`, `quant_finance_markets`, `corporate_finance_acct`, `business_strategy_ops` |

---

## Troubleshooting & Hard Invariants

- **`Exl3TrellisGeometry` on load:** Ensure `config.json` has `"expert_quant": {"k": 4, ...}` (any `n=64` group requires `k=4`) and `"n_routed_experts"` matches the exact per-layer expert count (`384` or pruned multiple of `8`, e.g. `256`).
- **Metal OOM during warmup on tight RAM:** Pass `--prefill-chunk-max 512` (instead of `2048`) to cap transient Metal scratch buffers.
- **Verify zero SSD streaming:** Server startup logs must show `every routed expert resident`, `workspace 0.000 GB, bounce 0.000 GB`, and `routes read no SSD`.

---

## Citation & License

MIT License. Compatible with [Sushi](https://github.com/sushi-ml) STQ (`pair1-w16-v1`) and `DeepSeek-V4.1-Flash-1214` checkpoints.

```bibtex
@software{spiky_moe_2026,
  title  = {Spiky-MoE: Router-Guided Domain-Targeted Mixed-Precision MoE Quantization},
  year   = {2026},
  url    = {https://github.com/lindendoss/spiky-moe}
}
```
