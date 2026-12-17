#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

export SELFPLAY_BASE_MODEL="${SELFPLAY_BASE_MODEL:-Qwen/Qwen3-8B-Base}"
export SELFPLAY_MODEL_TYPE="${SELFPLAY_MODEL_TYPE:-qwen3}"
export SELFPLAY_TEMPLATE_TYPE="${SELFPLAY_TEMPLATE_TYPE:-qwen3}"
export SELFPLAY_SOLVER="${SELFPLAY_SOLVER:-gurobi}"
export SELFPLAY_PROPOSER_BETA="${SELFPLAY_PROPOSER_BETA:-0.05}"
export SELFPLAY_SOLVER_BETA="${SELFPLAY_SOLVER_BETA:-0.05}"
export SELFPLAY_AUTOCLOSE_ANSWER=1

# Proposer reward: initial structural targets (vars, constraints, density).
export PROPOSER_TARGET_VARS=5
export PROPOSER_TARGET_CONSTRAINTS=5
export PROPOSER_TARGET_DENSITY=2
# Solver reward: R_S = 0.4 * r_model + 0.6 * r_code.
export SOLVER_W_MODEL=0.4
export SOLVER_W_CODE=0.6
export SOLVER_OBJ_FULL_CREDIT_RTOL=0.01

mkdir -p logs
python scripts/train_selfplay_grpo.py 2>&1 | tee -a logs/selfplay.log
