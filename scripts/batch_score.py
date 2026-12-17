import argparse
import json
import os
import sys
from pathlib import Path

# Set distributed-related variables before importing torch/vLLM users.
os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
os.environ.setdefault("TP_SOCKET_IFNAME", "lo")

# Allow direct imports from scripts/ and the project root.
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)

project_root = str(Path(script_dir).parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch.distributed as dist

from vllm_generator import VLLMSolverScorer, VLLMConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--solver_backend", type=str, default="scip")
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--tensor_parallel_size", type=int, default=4)
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--num_rollouts", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Number of problems per vLLM generation batch",
    )
    parser.add_argument(
        "--verify_workers",
        type=int,
        default=8,
        help="Parallel verification workers per batch",
    )

    args = parser.parse_args()

    print(f"[BatchScore] Loading problems from {args.input_file}")
    with open(args.input_file, "r") as f:
        problems = json.load(f)

    vllm_config = VLLMConfig(
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
    )

    print(f"[BatchScore] Initializing VLLMSolverScorer with model {args.model_path}")
    scorer = VLLMSolverScorer(
        model_path=args.model_path,
        solver=args.solver_backend,
        config=vllm_config,
    )

    print(
        "[BatchScore] Scoring "
        f"{len(problems)} problems (batch_size={args.batch_size}, verify_workers={args.verify_workers})"
    )
    solve_rates, details = scorer.score_problems_batch(
        problems,
        num_rollouts=args.num_rollouts,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        batch_size=args.batch_size,
        verify_workers=args.verify_workers,
    )

    print(f"[BatchScore] Saving results to {args.output_file}")
    with open(args.output_file, "w") as f:
        json.dump(
            {
                "solve_rates": solve_rates,
                "details": details,
            },
            f,
        )

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
