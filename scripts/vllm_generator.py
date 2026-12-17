"""
vLLM-based batch inference for Proposer and Solver.

This module provides efficient batch generation using vLLM for:
1. Proposer: Generate optimization problems in batch
2. Solver: Score problems by estimating solve rates via Monte Carlo rollouts

Key optimizations:
- Batch all N problems × G rollouts into a single vLLM call
- Supports both proposer and solver generation
"""
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

# Configure environment for HPC compatibility
# Disable MPI/PMI to avoid conflicts in Slurm/PBS environments
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
os.environ['RAY_DEDUP_LOGS'] = '0'
os.environ['NCCL_DEBUG'] = 'VERSION'

# Clear MPI/PMI variables before initializing vLLM in Slurm environments
mpi_vars = [
    'SLURM_MPI_TYPE', 'PMI_RANK', 'PMI_SIZE', 'PMI_FD', 'PMI_ID', 'PMI_JOBID', 
    'PMIX_RANK', 'PMIX_SIZE', 'PMIX_ID', 'PMIX_SERVER_URI2', 'PMIX_VERSION',
    'OMPI_COMM_WORLD_SIZE', 'OMPI_COMM_WORLD_RANK', 'OMPI_MCA_pml', 'OMPI_MCA_btl'
]
for var in mpi_vars:
    os.environ.pop(var, None)

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.env.validator_v2 import OptimizationVerifier
from src.agent_loop.prompts import load_solver_prompt


@dataclass
class VLLMConfig:
    """Configuration for vLLM inference."""
    tensor_parallel_size: int = 4
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.9
    dtype: str = "bfloat16"
    trust_remote_code: bool = True
    # Run in eager mode (disable CUDA graph capture)
    enforce_eager: bool = True


class VLLMGenerator:
    """
    Unified vLLM inference wrapper for Proposer and Solver.

    Provides efficient batch generation with support for:
    - Multiple samples per prompt
    - Configurable sampling parameters
    - System prompt support
    """

    def __init__(
        self,
        model_path: str,
        config: Optional[VLLMConfig] = None,
    ):
        """
        Initialize vLLM generator.

        Args:
            model_path: Path to the model checkpoint
            config: vLLM configuration (uses defaults if not provided)
        """
        self.model_path = model_path
        self.config = config or VLLMConfig()
        self.llm = None
        self._initialized = False

    def _lazy_init(self):
        """Lazily initialize vLLM to avoid loading model until needed."""
        if self._initialized:
            return

        try:
            from vllm import LLM
        except ImportError:
            raise ImportError(
                "vLLM is required for batch inference. "
                "Install with: pip install vllm"
            )

        # Clean up any stale distributed state before creating a new LLM instance.
        # This is critical when reusing the process across iterations: previous vLLM
        # instances may have left _WORLD/_TP/_PP globals pointing at destroyed groups.
        try:
            from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
            cleanup_dist_env_and_memory()
        except ImportError:
            pass
        except Exception:
            pass

        print(f"[VLLMGenerator] Loading model: {self.model_path}")
        print(f"[VLLMGenerator] tensor_parallel_size={self.config.tensor_parallel_size}")

        self.llm = LLM(
            model=self.model_path,
            tensor_parallel_size=self.config.tensor_parallel_size,
            trust_remote_code=self.config.trust_remote_code,
            max_model_len=self.config.max_model_len,
            dtype=self.config.dtype,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            enforce_eager=self.config.enforce_eager,
        )
        self._initialized = True
        print(f"[VLLMGenerator] Model loaded successfully")

    def generate_batch(
        self,
        prompts: List[str],
        num_samples_per_prompt: int = 1,
        temperature: float = 0.8,
        top_p: float = 0.95,
        max_tokens: int = 4096,
        stop_sequences: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Batch generate completions for multiple prompts.

        Args:
            prompts: List of prompts to generate for
            num_samples_per_prompt: Number of samples to generate per prompt
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            max_tokens: Maximum tokens to generate
            stop_sequences: Optional stop sequences
            system_prompt: Optional system prompt to prepend

        Returns:
            List of dicts with keys: prompt, completion, prompt_idx, sample_idx
        """
        self._lazy_init()

        from vllm import SamplingParams

        tokenizer = self.llm.get_tokenizer()
        formatted_prompts = []
        for prompt in prompts:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            formatted_prompts.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True))

        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            n=num_samples_per_prompt,
            stop=stop_sequences or [],
        )

        print(f"[VLLMGenerator] Generating {len(prompts)} prompts × {num_samples_per_prompt} samples = {len(prompts) * num_samples_per_prompt} completions...")

        outputs = self.llm.generate(formatted_prompts, sampling_params)

        results = []
        for prompt_idx, output in enumerate(outputs):
            for sample_idx, sample in enumerate(output.outputs):
                results.append({
                    "prompt": prompts[prompt_idx],
                    "completion": sample.text,
                    "prompt_idx": prompt_idx,
                    "sample_idx": sample_idx,
                })

        print(f"[VLLMGenerator] Generated {len(results)} completions")
        return results

    def unload(self):
        """Unload model to free GPU memory."""
        if self.llm is not None:
            # Reset distributed state so subsequent LLM() calls start cleanly.
            try:
                from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
                cleanup_dist_env_and_memory()
            except Exception as e:
                print(f"[VLLMGenerator] Warning during cleanup_dist_env_and_memory: {e}")

            del self.llm
            self.llm = None
            self._initialized = False

            # Force CUDA memory cleanup
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

            print("[VLLMGenerator] Model unloaded")


# ---------------------------------------------------------------------------
# Module-level worker for parallel verification (must be top-level for pickle)
# ---------------------------------------------------------------------------
def _verify_rollout_worker(
    completion: str,
    reference_obj,
    sense: str,
    timeout: int = 60,
) -> Dict[str, Any]:
    """Verify a single solver rollout in a worker process."""
    verifier = OptimizationVerifier(timeout=timeout)
    status = "invalid"
    info: Dict[str, Any] = {}

    try:
        _, verification = verifier.verify_solver_output(completion, reference_obj, sense)

        info = {
            "verified_obj": verification.objective_value,
            "target_obj": reference_obj,
            "success": verification.success,
            "error": verification.error_message,
        }

        is_correct = verification.success and verification.objective_value is not None

        if is_correct and reference_obj is not None:
            is_optimal, _ = verifier.compare_solutions(
                verification.objective_value, reference_obj, sense, rtol=0.01,
            )
            is_correct = is_optimal
            status = "correct" if is_optimal else "suboptimal"
        elif is_correct:
            status = "correct"
        else:
            status = "wrong_answer" if verification.success else "format_error"

    except Exception as e:
        status = "exception"
        info = {"error": str(e)}
        is_correct = False

    return {"is_correct": is_correct, "status": status, "info": info}


class VLLMSolverScorer:
    """
    vLLM-accelerated Solver scoring for estimating problem solve rates.

    Processes problems in batches via vLLM and verifies rollouts in parallel.
    """

    SOLVER_SYSTEM_PROMPT = (
        "A conversation between User and Assistant. The user asks a question, and the Assistant solves it.\n"
        "The Assistant first thinks about the reasoning process in the mind and then provides the user with the answer.\n"
        "The reasoning process and answer are enclosed within <thinking></thinking> and <answer></answer> tags, respectively.\n\n"
        "You are an intelligent Optimization Solver agent.\n"
        "Follow the user's formatting instructions exactly.\n"
        "Return exactly two top-level blocks, in this order:\n"
        "1) <thinking> ... </thinking>\n"
        "2) <answer> ... </answer>\n"
        "No other text outside these tags."
    )

    def __init__(
        self,
        model_path: str,
        solver: str = "gurobi",
        config: Optional[VLLMConfig] = None,
        verification_timeout: int = 60,
    ):
        """
        Initialize Solver scorer.

        Args:
            model_path: Path to solver model checkpoint
            solver: Solver backend (gurobi, copt, etc.)
            config: vLLM configuration
            verification_timeout: Timeout for code verification
        """
        self.generator = VLLMGenerator(model_path, config)
        self.solver = solver
        self.verifier = OptimizationVerifier(timeout=verification_timeout)
        self._solver_template = None

    def _get_solver_template(self) -> str:
        """Get solver prompt template (cached)."""
        if self._solver_template is None:
            self._solver_template = load_solver_prompt(solver=self.solver)
        return self._solver_template

    def score_problems_batch(
        self,
        problems: List[Dict[str, Any]],
        num_rollouts: int = 5,
        temperature: float = 0.8,
        max_tokens: int = 4096,
        batch_size: int = 32,
        verify_workers: int = 8,
    ) -> Tuple[List[float], List[Dict[str, Any]]]:
        """
        Batch compute solve rates for multiple problems.

        Processes problems in chunks of ``batch_size`` to avoid vLLM generation
        timeouts, and parallelises code-execution verification within each chunk.

        Args:
            problems: List of problems, each with:
                - description: Problem description (story)
                - objective_value: Reference objective value
                - sense: Optimization sense ("min" or "max")
            num_rollouts: Number of solver rollouts per problem (G)
            temperature: Sampling temperature
            max_tokens: Maximum tokens for solver response
            batch_size: Number of problems per vLLM generation batch
            verify_workers: Number of parallel verification workers

        Returns:
            Tuple of:
                - solve_rates: List of solve rates [0, 1] for each problem
                - details: List of detailed results per problem
        """
        if not problems:
            return [], []

        from concurrent.futures import ProcessPoolExecutor, as_completed
        import time as _time

        solver_template = self._get_solver_template()

        # 1. Build per-problem prompt (one prompt text per problem, replicated G times later)
        prob_prompts: List[Tuple[int, str]] = []  # (original_index, prompt)
        for prob_idx, problem in enumerate(problems):
            description = problem.get("description", "")
            if not description:
                continue
            solver_prompt = solver_template.replace("{PROBLEM_STORY}", description)
            prob_prompts.append((prob_idx, solver_prompt))

        if not prob_prompts:
            return [0.0] * len(problems), [{"successes": 0, "total": 0}] * len(problems)

        total_inferences = len(prob_prompts) * num_rollouts
        num_batches = (len(prob_prompts) + batch_size - 1) // batch_size
        print(
            f"[VLLMSolverScorer] Scoring {len(prob_prompts)} problems × {num_rollouts} rollouts "
            f"= {total_inferences} inferences in {num_batches} batches (batch_size={batch_size})",
            flush=True,
        )

        # Accumulators across all batches
        problem_successes = [0] * len(problems)
        problem_totals = [0] * len(problems)
        problem_rollouts: List[List[Dict]] = [[] for _ in range(len(problems))]

        # 2. Process in batches
        for batch_idx in range(num_batches):
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, len(prob_prompts))
            batch_items = prob_prompts[batch_start:batch_end]

            # Build prompts for this batch (problems × rollouts)
            batch_prompts = []
            batch_prompt_to_prob = []  # Maps prompt index -> original problem index
            for orig_idx, prompt in batch_items:
                for _ in range(num_rollouts):
                    batch_prompts.append(prompt)
                    batch_prompt_to_prob.append(orig_idx)

            # --- Generation ---
            gen_start = _time.time()
            print(
                f"[VLLMSolverScorer] Batch {batch_idx + 1}/{num_batches}: "
                f"generating {len(batch_prompts)} completions for {len(batch_items)} problems...",
                flush=True,
            )
            outputs = self.generator.generate_batch(
                batch_prompts,
                num_samples_per_prompt=1,
                temperature=temperature,
                max_tokens=max_tokens,
                stop_sequences=["</answer>"],
                system_prompt=self.SOLVER_SYSTEM_PROMPT,
            )
            gen_time = _time.time() - gen_start

            # Post-process: ensure </answer> tag
            for item in outputs:
                if "<answer>" in item["completion"] and "</answer>" not in item["completion"]:
                    item["completion"] = item["completion"].strip() + "</answer>"

            # --- Parallel verification ---
            verify_start = _time.time()
            verify_args = []
            for output, prob_idx in zip(outputs, batch_prompt_to_prob):
                problem = problems[prob_idx]
                verify_args.append((
                    output["completion"],
                    prob_idx,
                    problem.get("objective_value"),
                    problem.get("sense", "min"),
                ))

            # Use parallel workers for code execution verification
            verification_results = [None] * len(verify_args)
            if verify_workers > 1 and len(verify_args) > 4:
                with ProcessPoolExecutor(max_workers=verify_workers) as executor:
                    futures = {
                        executor.submit(
                            _verify_rollout_worker,
                            args[0], args[2], args[3],
                            self.verifier.timeout,
                        ): idx
                        for idx, args in enumerate(verify_args)
                    }
                    for future in as_completed(futures):
                        idx = futures[future]
                        try:
                            verification_results[idx] = future.result()
                        except Exception as e:
                            verification_results[idx] = {
                                "is_correct": False, "status": "exception",
                                "info": {"error": str(e)},
                            }
            else:
                for idx, args in enumerate(verify_args):
                    try:
                        verification_results[idx] = _verify_rollout_worker(
                            args[0], args[2], args[3], self.verifier.timeout,
                        )
                    except Exception as e:
                        verification_results[idx] = {
                            "is_correct": False, "status": "exception",
                            "info": {"error": str(e)},
                        }

            verify_time = _time.time() - verify_start

            # Accumulate results
            for idx, (output, prob_idx) in enumerate(zip(outputs, batch_prompt_to_prob)):
                vr = verification_results[idx]
                problem_totals[prob_idx] += 1
                if vr["is_correct"]:
                    problem_successes[prob_idx] += 1

                completion = output["completion"]
                status = vr["status"]
                # Truncate successful completions to save memory
                if status == "correct":
                    rollout_completion = completion[:200] + "..." if len(completion) > 200 else completion
                else:
                    rollout_completion = completion

                problem_rollouts[prob_idx].append({
                    "completion": rollout_completion,
                    "status": status,
                    "info": vr["info"],
                })

            print(
                f"[VLLMSolverScorer] Batch {batch_idx + 1}/{num_batches} done: "
                f"gen={gen_time:.1f}s, verify={verify_time:.1f}s",
                flush=True,
            )

        # 3. Calculate solve rates
        solve_rates = []
        details = []

        for prob_idx in range(len(problems)):
            total = problem_totals[prob_idx]
            successes = problem_successes[prob_idx]
            sr = successes / total if total > 0 else 0.0

            solve_rates.append(sr)
            details.append({
                "successes": successes,
                "total": total,
                "solve_rate": sr,
                "rollouts_summary": problem_rollouts[prob_idx],
            })

        # Debug print for first few failures if any
        failures = [i for i, sr in enumerate(solve_rates) if sr == 0]
        if failures:
            print(f"[VLLMSolverScorer] Sample failure details (Problem {failures[0]}):")
            for r in problem_rollouts[failures[0]][:3]:
                print(f"  - Status: {r['status']}")
                print(f"    Info: {r.get('info')}")
                print(f"    Top: {r['completion'][:100].replace(chr(10), ' ')}")

        # Log distribution
        valid_srs = [sr for sr in solve_rates if sr is not None]
        if valid_srs:
            import numpy as np
            print(f"[VLLMSolverScorer] Solve rate distribution:")
            print(f"  Mean: {np.mean(valid_srs):.3f}, Std: {np.std(valid_srs):.3f}")
            print(f"  Easy (>0.7): {sum(1 for sr in valid_srs if sr > 0.7)}")
            print(f"  Medium (0.3-0.7): {sum(1 for sr in valid_srs if 0.3 <= sr <= 0.7)}")
            print(f"  Hard (<0.3): {sum(1 for sr in valid_srs if 0 < sr < 0.3)}")
            print(f"  Unsolvable (0): {sum(1 for sr in valid_srs if sr == 0)}")

        return solve_rates, details

    def unload(self):
        """Unload model to free GPU memory."""
        self.generator.unload()


def create_vllm_generator(
    model_path: str,
    tensor_parallel_size: int = 4,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.9,
    enforce_eager: bool = True,
) -> VLLMGenerator:
    """
    Factory function to create a VLLMGenerator.

    Args:
        model_path: Path to model checkpoint
        tensor_parallel_size: Number of GPUs for tensor parallelism
        max_model_len: Maximum model context length
        gpu_memory_utilization: GPU memory utilization fraction
        enforce_eager: Use eager mode to avoid CUDA graph issues

    Returns:
        Configured VLLMGenerator instance
    """
    config = VLLMConfig(
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        enforce_eager=enforce_eager,
    )
    return VLLMGenerator(model_path, config)


if __name__ == "__main__":
    # Simple test
    import argparse

    parser = argparse.ArgumentParser(description="Test vLLM generator")
    parser.add_argument("--model", type=str, required=True, help="Model path")
    parser.add_argument("--prompt", type=str, default="What is 2+2?", help="Test prompt")
    args = parser.parse_args()

    generator = create_vllm_generator(args.model, tensor_parallel_size=1)

    results = generator.generate_batch(
        [args.prompt],
        num_samples_per_prompt=2,
        temperature=0.7,
        max_tokens=256,
    )

    for r in results:
        print(f"\n--- Sample {r['sample_idx']} ---")
        print(r["completion"])
