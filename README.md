# Spiky-MoE

**One-command Domain-Targeted Mixed-Precision MoE Quantization — make a 552B model spiky on your exact specialty and related fields, 100% RAM-resident on consumer Apple Silicon.**

```bash
spiky-moe build \
  --specialty "ophthalmology, corneal pharmacology, FDA IND regulation, patent law" \
  --ram-budget 129 \
  --out ~/models/spiky-ophtho
```

---

## The Core Insight

In a 384-expert Mixture-of-Experts model (`DeepSeek-V4.1-Flash-1214`, 552B total / 37B active), **routing is extraordinarily domain-spiky**:
- Within any single scientific or professional specialty, **just the top `10 / 384` experts (`2.6%` of the model) carry `45–53%` of all router weight**.
- **~83% of domain-hot experts are missed by generic web-corpus calibration.** Standard uniform or web-Zipf quants waste RAM on obscure non-domain experts while starving the exact experts your work hits every token.
- Because `DeepSeek-V4.1-Flash-1214`'s native unquantized experts are **MXFP4 (`4.25 bpw`)**, selectively re-encoding just the top `~17` specialty experts per layer directly from the bare MXFP4 checkpoint to **`4.00 bpw` STQ** (`0.9976` cosine similarity — **`11×` lower error than `2.50 bpw`**) while packing cold non-domain experts at `1.5–2.0 bpw` produces a **`129 GB` model that is *higher precision on your specialty* (`2.81 bpw` domain-weighted) than a `186 GB` uniform `2.7bpw` quant** — while running **100% RAM-resident at `87–104 tok/s`** with zero SSD streaming.

> **Not fine-tuning:** Zero gradient steps are run. Every weight comes directly from the base model — this is **Router-Guided Per-Expert Mixed-Precision Post-Training Quantization (PTQ)** via convex rate-distortion knapsack allocation.

---

## How It Works (Zero Friction)

1. **Pre-Profiled 47-Specialty Canonical Atlas (`atlas/deepseek_v41_47domains.json.gz`, `1.28 MB`):**
   We profiled **47 specialties** individually across all 40 layers × 384 experts — including **25 clinical medical & surgical specialties** (every major ABMS specialty) plus all core sciences, engineering, math, CS/AI, drug dev/FDA, patent/corporate law, and biotech/quant/corporate finance — indexed by canonical base expert ID and verified by 16-hex BF16 router-row SHA-256 fingerprints. You don't have to download or boot a 552B model just to profile routers.
2. **Automatic Specialty + Related-Field Resolver (`spiky-moe resolve`):**
   Describe your work in plain English (e.g. `"solid-state batteries, DFT, electrochemistry, patent law"` or `"all medicine, all science, patent law"`). `spiky-moe` maps it to a weighted blend across the 47-specialty Atlas, propagates a configurable **related-field halo** (`--halo 0.30`) to neighboring disciplines, and preserves a **general reasoning backbone** (`--backbone 0.15`).
3. **3-Tier Convex Rate-Distortion Knapsack (`spiky-moe plan`):**
   Given your RAM budget (`--ram-budget 129`), allocates every `(layer, expert)` across three tiers:
   - **Tier 1 (`4.00 bpw` bare-model STQ):** Your spikiest specialty experts, encoded directly from native MXFP4 (`0.9976` cosine).
   - **Tier 2 (`2.50–3.50 bpw` STQ):** Warm secondary domain + core backbone experts.
   - **Tier 3 (`1.50–2.00 bpw` STQ):** Cold non-domain tail (kept 100% RAM-resident).
4. **Zero-Bloat HTTP-Range Builder (`spiky-moe build`):**
   Fetches **only** the exact expert byte ranges selected by the knapsack from HuggingFace (no 850 GB full downloads), GPU-encodes Tier-1 experts with Sushi's `bento quant --k 4`, splices all 3 tiers under the shared `pair1-w16-v1` codebook, permutes routers in-place, and writes either a standard portable model (192–512 GB Macs) or a pre-sliced multi-Mac pack (`--tp-split 7:7:4`).

---

## Quickstart

```bash
git clone https://github.com/your-org/spiky-moe.git
cd spiky-moe
pip install -e .

# 1. View all 28 pre-profiled specialties in the Atlas
spiky-moe atlas

# 2. Preview how your specialty resolves (+ related-field halo)
spiky-moe resolve "immunology, CAR-T, oncology, clinical trials, patent law"

# 3. Run the 3-tier knapsack for your RAM budget (instant, no downloads)
spiky-moe plan \
  --specialty "immunology, CAR-T, oncology, clinical trials, patent law" \
  --ram-budget 129

# 4. Build your ready-to-serve Spiky-MoE model (portable single-node OR --tp-split 7:7:4)
spiky-moe build \
  --specialty "immunology, CAR-T, oncology, clinical trials, patent law" \
  --ram-budget 129 \
  --bento /path/to/sushi/zig-out/bin/bento \
  --metallib /path/to/sushi/zig-out/lib/sushi.metallib \
  --out ~/models/spiky-immuno
```

### Optional: Profile Your Own Local Papers / Code (`--docs`)
Apply `patches/sushi_route_profiler.patch` to Sushi v1.10.0, launch Sushi with `SUSHI_PROFILE_EXPERTS=/tmp/usage.bin`, and run:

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

---

## Measured Hardware Results (3-Mac TB5 RDMA Cluster, 176 GB Unified Memory)

Hardware: `2× M5 Pro 64 GB + 1× M4 Pro 48 GB` (`7:7:4` asymmetric TP over 80 Gbps Thunderbolt 5 RDMA, Sushi v1.10.0, `129.00 GB` routed experts = `384 / 384` experts 100% RAM-resident, `0.00 GB` SSD streaming, `temp=0.0`, `reasoning_effort="off"`):

| Benchmark | Uniform `2.7bpw` (186 GB, SSD-streamed) | Generic Web Zipf (`126 GB`, RAM) | **Spiky Domain `4.00 bpw` (`129 GB`, RAM)** | Warm TTFT |
|---|---:|---:|---:|---:|
| Code — 3D physics sim (260 tok) | `69.7` *(idle `84.5`)* | `103.6` (`99.6` wall) | **`104.5` (`100.1` wall)** | `119 ms` |
| Code — lock-free ring buffer (180 tok) | `66.0` *(idle `77.5`)* | `96.6` (`92.0` wall) | **`104.1` (`98.6` wall)** | `106 ms` |
| Regulatory biostats math (160 tok) | `64.0` | `93.9` (`89.4` wall) | **`97.2` (`92.2` wall)** | `100 ms` |
| Clinical differential diagnosis (180 tok) | `52.7` | `65.7` (`63.8` wall) | **`65.6` (`63.6` wall)** | `99 ms` |
| Receptor pharmacology (220 tok) | `48.0` | `60.2` (`58.6` wall) | **`65.4` (`63.4` wall)** | `121 ms` |
| **5-Prompt Average** | **`60.1`** *(idle `~70`)* | **`84.0` (`80.7` wall)** | **`87.3` (`83.6` wall)** | **`109 ms`** |

- **Cold TTFT:** `~1,700 ms → 335–434 ms` (**~4× faster**)
- **Domain Precision:** `673` experts at bare-model `4.00 bpw` (`39.5%` domain weight) + `616` experts at `2.5–3.5 bpw` (`13.3%` domain weight) → **`2.81 bpw` domain-weighted** (+ `5–6 bpw` trunk, `6 bpw` `lm_head`, `2.7 bpw` DSpark, full Engram).
- **Bonus speculative speedup:** Spiky `129 GB` ran **faster** than generic `126 GB` Zipf (`87.3` vs `84.0 tok/s`) because higher-precision `4.00 bpw` domain experts agree better with DSpark draft tokens.

---

## Included 47-Specialty Atlas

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

## License

MIT License. Built on [Sushi](https://github.com/sushi-ml) STQ (`pair1-w16-v1`) and compatible with `DeepSeek-V4.1-Flash-1214` checkpoints.
