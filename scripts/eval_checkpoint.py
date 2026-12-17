"""
Evaluate a checkpoint on the six benchmarks used in the paper (Pass@1).

Protocol: one program per problem, temperature 0.1, top-p 0.95, 8192 new
tokens, 60 s execution limit, objective correct within 5% relative tolerance
(1e-5 absolute for near-zero references).

  python scripts/eval_checkpoint.py --model /path/to/checkpoint --vllm-tp 1
"""

import argparse
import sys
from pathlib import Path

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from train_selfplay_grpo import SelfPlayConfig, OptimizationSelfPlay  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a solver checkpoint on benchmark datasets.")
    parser.add_argument(
        "--model",
        required=True,
        help="Path to the solver checkpoint to evaluate.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["NL4Opt_clean", "Mamo_easy_lp_clean", "Mamo_complex_lp_clean",
                 "NLP4LP_clean", "IndustryOR", "ReSocratic_clean"],
        help="Benchmark datasets to evaluate (jsonl files under benchmark_eval_data_dir).",
    )
    parser.add_argument(
        "--data-dir",
        default="eval/data/testset",
        help="Directory containing benchmark jsonl datasets.",
    )
    parser.add_argument(
        "--output-dir",
        default="eval/results",
        help="Directory to save evaluation JSON/CSV and generated code.",
    )
    parser.add_argument(
        "--max-problems",
        type=int,
        default=None,
        help="Maximum problems per dataset (None = all).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Timeout per problem (seconds) for code execution during verification.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Sampling temperature for solver generation during eval.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Top-p nucleus sampling for solver generation during eval.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=8192,
        help="Maximum new tokens for solver generation during eval.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=0.05,
        help="Relative tolerance when comparing objectives.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-5,
        help="Absolute tolerance when comparing near-zero objectives.",
    )
    parser.add_argument(
        "--solver",
        default="gurobi",
        help="Solver prompt variant to use (scip|gurobi|cplex|ortools|copt).",
    )
    parser.add_argument(
        "--save-generated-code",
        action="store_true",
        default=True,
        help="Save generated solver code for each problem.",
    )
    parser.add_argument(
        "--no-save-generated-code",
        dest="save_generated_code",
        action="store_false",
        help="Do not save generated solver code.",
    )
    parser.add_argument(
        "--iter-idx",
        type=int,
        default=0,
        help="Iteration index label for output filenames.",
    )
    parser.add_argument(
        "--model-type",
        default="qwen3",
        help="Model type for generation (passed through to generation helper).",
    )
    # vLLM options
    parser.add_argument(
        "--vllm-tp",
        type=int,
        default=4,
        help="Tensor parallel size for vLLM (number of GPUs).",
    )
    parser.add_argument(
        "--vllm-gpu-util",
        type=float,
        default=0.9,
        help="GPU memory utilization for vLLM (0.0-1.0).",
    )
    parser.add_argument(
        "--parallel-verify",
        action="store_true",
        default=True,
        help="Enable parallel verification with ProcessPoolExecutor.",
    )
    parser.add_argument(
        "--no-parallel-verify",
        dest="parallel_verify",
        action="store_false",
        help="Disable parallel verification (use sequential).",
    )
    parser.add_argument(
        "--verify-workers",
        type=int,
        default=8,
        help="Number of parallel verification workers.",
    )
    parser.add_argument(
        "--no-system-prompt",
        action="store_true",
        default=False,
        help="Omit the system prompt during evaluation (use for untuned base models).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = SelfPlayConfig()
    # Use provided solver/model_type and benchmark settings.
    cfg.solver = args.solver
    cfg.model_type = args.model_type
    cfg.base_model = args.model  # for logging clarity
    cfg.resume_latest_checkpoint = False
    cfg.load_reference_buffer_log = False
    cfg.enable_benchmark_eval = True
    cfg.benchmark_eval_datasets = tuple(args.datasets)
    cfg.benchmark_eval_data_dir = args.data_dir
    cfg.benchmark_eval_output_dir = args.output_dir
    cfg.benchmark_eval_max_problems = args.max_problems
    cfg.benchmark_eval_timeout_s = args.timeout
    cfg.benchmark_eval_save_generated_code = args.save_generated_code
    cfg.benchmark_eval_rtol = args.rtol
    cfg.benchmark_eval_atol = args.atol
    cfg.benchmark_eval_temperature = args.temperature
    cfg.benchmark_eval_top_p = args.top_p
    cfg.benchmark_eval_max_new_tokens = args.max_new_tokens

    # vLLM acceleration settings
    cfg.benchmark_eval_vllm_tensor_parallel = args.vllm_tp
    cfg.benchmark_eval_vllm_gpu_memory_util = args.vllm_gpu_util
    cfg.benchmark_eval_parallel_verify = args.parallel_verify
    cfg.benchmark_eval_verify_workers = args.verify_workers
    cfg.benchmark_eval_no_system_prompt = args.no_system_prompt

    # We don't train here, just evaluate.
    opt = OptimizationSelfPlay(cfg)
    opt.evaluate_benchmark(args.model, iter_idx=args.iter_idx)


if __name__ == "__main__":
    main()
