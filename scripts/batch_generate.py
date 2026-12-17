"""
Subprocess script for batch proposer generation using vLLM.

This script runs in a separate process to isolate vLLM's distributed state
from the main training process (which uses DeepSpeed). This prevents
TCP Store connection timeouts caused by conflicting distributed environments.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# CRITICAL: Set environment variables BEFORE importing anything that uses vLLM/torch.distributed
os.environ.setdefault('VLLM_HOST_IP', '127.0.0.1')
os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
os.environ.setdefault('NCCL_SOCKET_IFNAME', 'lo')
os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo')
os.environ.setdefault('TP_SOCKET_IFNAME', 'lo')
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
os.environ.setdefault('RAY_DEDUP_LOGS', '0')
os.environ.setdefault('NCCL_DEBUG', 'VERSION')

# Clear MPI/PMI variables before initializing vLLM
mpi_vars = [
    'SLURM_MPI_TYPE', 'PMI_RANK', 'PMI_SIZE', 'PMI_FD', 'PMI_ID', 'PMI_JOBID',
    'PMIX_RANK', 'PMIX_SIZE', 'PMIX_ID', 'PMIX_SERVER_URI2', 'PMIX_VERSION',
    'OMPI_COMM_WORLD_SIZE', 'OMPI_COMM_WORLD_RANK', 'OMPI_MCA_pml', 'OMPI_MCA_btl',
]
for var in mpi_vars:
    os.environ.pop(var, None)

# Add script directory to path
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)

# Add project root to path
project_root = str(Path(script_dir).parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch.distributed as dist

from vllm_generator import VLLMGenerator, VLLMConfig

# Proposer system prompt
PROPOSER_SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it.\n"
    "The Assistant first thinks about the reasoning process in the mind and then provides the user with the answer.\n"
    "The reasoning process and answer are enclosed within <thinking></thinking> and <answer></answer> tags, respectively.\n\n"
    "You are an expert in Operations Research and synthetic data generation.\n"
    "Follow the user's formatting instructions exactly.\n"
    "Return exactly two top-level blocks, in this order:\n"
    "1) <thinking> ... </thinking>\n"
    "2) <answer> ... </answer>\n"
    "No other text outside these tags."
)


def main():
    parser = argparse.ArgumentParser(description="Batch proposer generation using vLLM")
    parser.add_argument("--model_path", type=str, required=True, help="Path to proposer model")
    parser.add_argument("--input_file", type=str, required=True, help="JSON file with prompts")
    parser.add_argument("--output_file", type=str, required=True, help="Output JSON file for completions")
    parser.add_argument("--tensor_parallel_size", type=int, default=4)
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--samples_per_prompt", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_tokens", type=int, default=4096)

    args = parser.parse_args()

    # Load prompts
    print(f"[BatchGenerate] Loading prompts from {args.input_file}")
    with open(args.input_file, 'r') as f:
        prompts = json.load(f)

    print(f"[BatchGenerate] Loaded {len(prompts)} prompts")

    # Initialize vLLM
    vllm_config = VLLMConfig(
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
    )

    print(f"[BatchGenerate] Initializing VLLMGenerator with model {args.model_path}")
    generator = VLLMGenerator(args.model_path, vllm_config)

    print(f"[BatchGenerate] Generating {len(prompts) * args.samples_per_prompt} completions...")
    completions = generator.generate_batch(
        prompts,
        num_samples_per_prompt=args.samples_per_prompt,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        stop_sequences=["</answer>"],
        system_prompt=PROPOSER_SYSTEM_PROMPT,
    )

    # Post-process completions to ensure they have the closing </answer> tag
    for item in completions:
        if "<answer>" in item["completion"] and "</answer>" not in item["completion"]:
            item["completion"] = item["completion"].strip() + "\n</answer>"

    print(f"[BatchGenerate] Generated {len(completions)} completions")

    # Unload model
    generator.unload()

    # Save results
    print(f"[BatchGenerate] Saving results to {args.output_file}")
    with open(args.output_file, 'w') as f:
        json.dump(completions, f, ensure_ascii=False, indent=2)

    # Clean exit
    if dist.is_initialized():
        dist.destroy_process_group()

    print("[BatchGenerate] Done")


if __name__ == "__main__":
    main()
