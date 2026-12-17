#!/usr/bin/env bash
# Pass@1 on the six benchmarks of the paper.
# Usage: bash scripts/run_eval.sh /path/to/checkpoint
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export SELFPLAY_AUTOCLOSE_ANSWER=1

python scripts/eval_checkpoint.py --model "$1" --solver gurobi --vllm-tp "${VLLM_TP:-1}"
