#!/usr/bin/env zsh
# Template for serving Cooler-native Qwen4-35B-A3B-Sushi-STQ-4bpw with Spiky-MoE
# (expert_usage.json warm pinning, optional --drop-expert cold-tail pruning, MTP, and
# optional baked-in Looped-Qwen4-35B-A3B v2.2 recurrence) on Sushi v2.0.0-combo.
#
# Measured on Apple M5 Pro 64 GB:
#   - 18.41 GiB GPU resident (256/256 full 4.00 bpw STQ experts), 24.58 GiB total bill @ 131K ctx
#   - Spiky-MoE Medicine+STEM+Code profile (presets/qwen4_35b_medicine_stem/expert_usage.json):
#       top 32/256 (12.5%) = 60.3% mass | bottom 32/256 (12.5%) = 0.07% | bottom 64/256 (25%) = 0.72%
#   - Optional --drop-expert 32 or 64 frees 1.9–3.8 GiB RAM on 24–32 GB Macs while keeping 99.3–99.9% mass.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-$HOME/models/Qwen4-35B-A3B-Sushi-STQ-4bpw}"
SUSHI_BIN="${SUSHI_BIN:-$HOME/.local/share/sushi-v2.0.0-combo/sushi}"
SUSHI_METALLIB="${SUSHI_METALLIB:-$HOME/.local/share/sushi-v2.0.0-combo/sushi.metallib}"
PORT="${PORT:-8081}"
CTX_SIZE="${CTX_SIZE:-131072}"
BUDGET_GB="${BUDGET_GB:-38}"
DROP_EXPERT="${DROP_EXPERT:-}"      # Optional multiple of 8 (e.g. 32 or 64 on 24-32 GB Macs)
LOOP_DEPTH="${LOOP_DEPTH:-}"        # Optional: "2" (fast loop) or "3" (max depth)

export SUSHI_METALLIB
export SUSHI_ROUND_COST_PERSIST="1"

EXTRA_ARGS=()
if [[ -n "${DROP_EXPERT}" && -f "${MODEL_PATH}/expert_usage.json" ]]; then
  EXTRA_ARGS+=(--drop-expert "${DROP_EXPERT}")
fi
if [[ "${LOOP_DEPTH}" == "2" ]]; then
  EXTRA_ARGS+=(--loop)
elif [[ "${LOOP_DEPTH}" == "3" ]]; then
  EXTRA_ARGS+=(--loop --loop-depth 3 --loopcd-omega 0.10 --loopcd-ref prev)
fi

exec "${SUSHI_BIN}" serve \
  --model "${MODEL_PATH}" \
  --host 127.0.0.1 --port "${PORT}" \
  --ctx-size "${CTX_SIZE}" \
  --kv-quant 8 \
  --memory-budget-gb "${BUDGET_GB}" \
  --expert-cache-bias auto \
  --prefix-cache-mem 512MB \
  --no-update-check \
  --mtp --mtp-head-kv-quant \
  "${EXTRA_ARGS[@]}"
