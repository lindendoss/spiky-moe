#!/usr/bin/env bash
# Verified 4/4 SHA-256 bit-exact lossless M5 Pro Metal + E.T. Jaynes Ch. 2/6 environment
# for Qwen4-35B-A3B on DankAttn (patches/dankattn-jaynes-m5pro.patch).
#
# Measured on Apple M5 Pro (64 GB, Mixed-4.8bpw + DFlash2 + W6 LM-head pruning):
#   Clinical prose: 105.3 tok/s (+10.0%) | Python code: 125.0 tok/s (+8.5%)
#   Pharma table:   135.8 tok/s (+3.1%)  | 3-prompt agg: 118.3 tok/s (+11.4% over stock W6)

export DANKATTN_KV8="1"
export DANKATTN_LM_PRUNE="1"
export DANKATTN_LM_PRUNE_BITS="6"       # W6 beats W4 by +3.8% on M5 Pro (fewer exact-pass candidates)
export DANKATTN_DRAFTER="auto"
export DANKATTN_JAYNES_SPEC="1"         # E.T. Jaynes Ch. 2/6 Beta-Binomial shrinkage (gamma=0.88)
export DANKATTN_DF2_ROW_COST="0"        # Enable exact E[tokens(k)] / cost(k+1) rate maximization
export DANKATTN_DF2_CHAIN_TH="0.35"     # Chain 2nd DFlash2 block at >=35% survival
export DANKATTN_STEP_OVERLAP="2"        # Keep Metal step overlap active on DFlash2 verify rows > 4
export DANKATTN_MMP_KC="8"              # Optimal MoE K-chunk tiling on M5 Pro NAX
export DANKATTN_SPIN_WAIT="1"
export DANKATTN_SPIN="1"
export DANKATTN_CONC="1"
