#!/usr/bin/env zsh
# Template for serving Spiky MAX-STEM 288 / OBD-v2 (4.00 bpw) across 3 mismatched Apple Silicon Macs
# (e.g., 64 + 64 + 48 GB = 176 GB UMA -> 7:7:4 MoE, 5:2:1 or 3:3:2 Attn) over Thunderbolt 5 RDMA
# using Sushi Combo Engine v2.0.0 (Zero-MLX native Zig + Metal 4 Cooler, https://github.com/lindendoss/sushi-combo).
#
# Run once per rank (set RANK=0, 1, or 2; MODEL_PATH; RANK0_IP; PORT; BUDGET_GB).
set -euo pipefail
setopt NO_BG_NICE 2>/dev/null || true

RANK="${RANK:-0}"
RANK0_IP="${RANK0_IP:-192.168.1.10}"   # Replace with Rank 0 coordinator IP
MODEL_PATH="${MODEL_PATH:-$HOME/models/DeepSeek-V4.1-Spiky-MAX-STEM-288}"
SUSHI_BIN="${SUSHI_BIN:-$HOME/.local/share/sushi-v2.0.0-combo/sushi}"
PORT="${PORT:-8081}"
BUDGET_GB="${BUDGET_GB:-56.0}"         # e.g. 56.0 (64GB Mac), 56.2 (64GB Mac), 35.5 (48GB Mac)
WEIGHT_BUDGET_GB="${WEIGHT_BUDGET_GB:-}"  # Optional hard weight budget cap (e.g. 53.5 / 33.0)
DROP_EXPERT="${DROP_EXPERT:-}"         # Optional cold-expert cap (e.g. 56 for tighter RAM)

# 5,2,1 (M5 Pro / M5 Pro / M4 Pro asymmetric) or 3,3,2 (balanced across equal/similar Macs)
export SUSHI_TP_ATTN_SPLITS="${SUSHI_TP_ATTN_SPLITS:-5,2,1}"
export SUSHI_TP_MOE_SPLITS="${SUSHI_TP_MOE_SPLITS:-7,7,4}"
export SUSHI_TP_ENGRAM_OWNER="1"       # Single host serves 203 GB Engram via single-packet RDMA broadcast
export SUSHI_TP_ENGRAM_COMPUTE_RANKS="${SUSHI_TP_ENGRAM_COMPUTE_RANKS:-0,1}"
export SUSHI_DSV41_ANE="${SUSHI_DSV41_ANE:-1}"
export SUSHI_DSV41_AMX_COLS="${SUSHI_DSV41_AMX_COLS:-1024}"
export SUSHI_RDMA_CB_STRIDE="32"       # Proven JACCL RDMA staging ceiling
export SUSHI_INPUT_COHERENT="1"
export SUSHI_DSV41_DSPARK_EXACT="1"    # Required in v2.0.0 to unlock full B=8 DSpark adaptive ladder on greedy temp=0.0
export SUSHI_DS41_TP_LOGITS_DTYPE="bf16"
export SUSHI_DSV41_TP_MICROBATCH="1"
export SUSHI_DSV41_TP_SP_INDEXER="1"
export SUSHI_DSV41_CED_CP_STRIDE="65536"
export JACCL_ORDERED_RS="0"
export SUSHI_TP_PRESLICED_EXPERTS="1"

# v1.11.2-combo: co-routed expert eviction & optional zero-copy file-backed vision mmap
export SUSHI_EXPERT_EVICTION="${SUSHI_EXPERT_EVICTION:-corouted-next}"
export SUSHI_VISION_MMAP="${SUSHI_VISION_MMAP:-0}"

# E.T. Jaynes Ch. 2/6 BayesianSpecController + calibrated resident M5 Pro/M4 Pro TP3 priors
export SUSHI_DSV41_JAYNES="1"
export SUSHI_DSV41_FAST_BACKOFF="0"
export SUSHI_DSV41_SOLO_PRIORS="21,4.8,3.8"
export MLX_RANK="${RANK}"

EXTRA_ARGS=()
if [[ -n "${WEIGHT_BUDGET_GB}" ]]; then
  EXTRA_ARGS+=(--weight-budget-gb "${WEIGHT_BUDGET_GB}")
fi
if [[ -n "${DROP_EXPERT}" ]]; then
  EXTRA_ARGS+=(--drop-expert "${DROP_EXPERT}")
fi
if [[ "${SUSHI_VISION_MMAP}" != "1" && "${RANK}" == "1" ]]; then
  EXTRA_ARGS+=(--engram-resident-scales off)
fi

exec "${SUSHI_BIN}" serve \
  --model "${MODEL_PATH}" \
  --host 127.0.0.1 --port "${PORT}" \
  --rank "${RANK}" --world-size 3 \
  --tp-coord "${RANK0_IP}:19499" \
  --ibv-devices '[[null,"rdma_en2","rdma_en3"],["rdma_en3",null,"rdma_en2"],["rdma_en4","rdma_en2",null]]' \
  --ctx-size 131072 --max-concurrent 1 \
  --prefill-chunk-max 1024 \
  --memory-budget-gb "${BUDGET_GB}" \
  --no-vision \
  --prefix-cache-mem 256MB \
  --prefix-cache-disk 4GB \
  --no-update-check \
  --mtp \
  "${EXTRA_ARGS[@]}"
