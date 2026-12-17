import os
import sys
import json
import time
import signal
import shutil
import shlex
import subprocess
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path


def _run_subprocess_safe(cmd, env, timeout, label="subprocess"):
    """Run a subprocess with process-group cleanup on timeout.

    Uses ``start_new_session=True`` so the child and all its descendants
    (e.g. vLLM worker processes) share a new process group.  On timeout
    or error we ``os.killpg`` the whole group to ensure no GPU-holding
    orphan processes remain.
    """
    proc = subprocess.Popen(
        cmd, env=env,
        start_new_session=True,          # child gets its own pgid
    )
    try:
        retcode = proc.wait(timeout=timeout)
        if retcode != 0:
            raise subprocess.CalledProcessError(retcode, cmd)
    except subprocess.TimeoutExpired:
        # Kill entire process group (child + vLLM workers, etc.)
        print(f"  [{label}] Timeout ({timeout}s), killing process group {proc.pid}...", flush=True)
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()                       # reap zombie
        raise
    except Exception:
        # On any other error, also clean up the process group
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()
        raise


def _wait_for_available_gpu_memory(
    min_free_gib: float,
    timeout_sec: int = 180,
    poll_interval_sec: int = 5,
    label: str = "GPU memory",
) -> bool:
    """
    Wait until every visible GPU has at least ``min_free_gib`` memory free.

    This helps when a finished training subprocess has exited but CUDA memory has
    not fully been reclaimed yet. vLLM checks startup memory very aggressively,
    so a short wait here is often enough to avoid false startup failures.
    """
    try:
        import gc
        import torch
    except Exception:
        return False

    if not torch.cuda.is_available():
        return True

    num_devices = torch.cuda.device_count()
    deadline = time.time() + max(0, timeout_sec)

    while True:
        free_gib = []
        for idx in range(num_devices):
            try:
                free_bytes, _ = torch.cuda.mem_get_info(idx)
                free_gib.append(free_bytes / (1024 ** 3))
            except Exception:
                free_gib.append(0.0)

        if free_gib and min(free_gib) >= min_free_gib:
            print(
                f"  [{label}] GPUs ready: min free memory={min(free_gib):.2f} GiB "
                f"(target {min_free_gib:.2f} GiB)",
                flush=True,
            )
            return True

        if time.time() >= deadline:
            print(
                f"  [{label}] Timed out waiting for free GPU memory. "
                f"Observed free GiB per GPU: {', '.join(f'{x:.2f}' for x in free_gib)}",
                flush=True,
            )
            return False

        print(
            f"  [{label}] Waiting for GPUs to free up. "
            f"Observed free GiB per GPU: {', '.join(f'{x:.2f}' for x in free_gib)}; "
            f"target >= {min_free_gib:.2f} GiB",
            flush=True,
        )
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        time.sleep(poll_interval_sec)


def _get_min_visible_gpu_total_gib(default_gib: float = 80.0) -> float:
    """Return the smallest total memory among visible GPUs in GiB."""
    try:
        import torch
    except Exception:
        return default_gib

    if not torch.cuda.is_available():
        return default_gib

    totals = []
    for idx in range(torch.cuda.device_count()):
        try:
            _, total_bytes = torch.cuda.mem_get_info(idx)
            totals.append(total_bytes / (1024 ** 3))
        except Exception:
            pass
    return min(totals) if totals else default_gib


# Suppress verbose logging from libraries
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# Reduce allocator fragmentation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


from swift.utils import get_device_count
from src.env.validator_v2 import OptimizationVerifier
from src.env.code_extractor import normalize_to_answer_block
from src.agent_loop.prompts import (
    load_proposer_prompt,
    load_seed_proposer_prompt,
    build_solver_query,
)


@dataclass
class SelfPlayConfig:
    """Configuration for self-play training."""
    # Model configuration
    base_model: str = "Qwen/Qwen3-8B-Base"
    model_type: str = "qwen3"
    template_type: str = "qwen3"
    use_hf: bool = True  # download models from the Hugging Face Hub (False: ModelScope)
    
    # Solver configuration
    solver: str = "gurobi"  # Options: "scip", "gurobi", "cplex", "ortools", "copt"
    
    # Training configuration
    num_iterations: int = 15
    start_iteration: int = 0  # Resume: start loop from this iteration index
    samples_per_iteration: int = 64  # Proposer training samples per iteration
    solver_samples_per_iteration: int = 64  # Solver training samples per iteration (sampled from buffer)

    enable_benchmark_eval: bool = True

    benchmark_eval_datasets: Tuple[str, ...] = (
        "NL4Opt_clean",
        "Mamo_easy_lp_clean",
        "Mamo_complex_lp_clean",
        "NLP4LP_clean",
        "IndustryOR",
        "ReSocratic_clean",
    )
    benchmark_eval_data_dir: str = "eval/data/testset"
    benchmark_eval_max_problems: Optional[int] = None  # None = evaluate all
    benchmark_eval_timeout_s: int = 60
    benchmark_eval_output_dir: str = "eval/results"
    benchmark_eval_save_generated_code: bool = True
    benchmark_eval_rtol: float = 0.05
    benchmark_eval_atol: float = 1e-5
    benchmark_eval_temperature: float = 0.1
    benchmark_eval_top_p: float = 0.95
    benchmark_eval_max_new_tokens: int = 8192

    # vLLM-accelerated benchmark evaluation
    benchmark_eval_vllm_tensor_parallel: int = 1  # Tensor parallel size for vLLM (use 1 to avoid distributed conflicts during training)
    benchmark_eval_vllm_gpu_memory_util: float = 0.5  # GPU memory utilization for vLLM
    benchmark_eval_parallel_verify: bool = True  # Enable parallel verification with ProcessPoolExecutor
    benchmark_eval_verify_workers: int = 4  # Number of parallel verification workers
    benchmark_eval_no_system_prompt: bool = False  # If True, omit system prompt (use for base models)

    resume_model: str = ""
    resume_latest_checkpoint: bool = True  # If True, auto-pick latest checkpoint under output_dir
    load_reference_buffer_log: bool = True  # If True, load prior problems from log_dir/reference_buffer.jsonl

    # Checkpointing frequency (0 = only save at the end of each training stage)
    checkpoint_save_steps: int = 0

    # Checkpoint retention (helps avoid disk quota issues)
    enable_checkpoint_cleanup: bool = True  # If True, delete older checkpoints dynamically
    keep_current_checkpoint_only: bool = True  # Keep only the currently active checkpoint directory
    keep_recent_checkpoints: int = 1  # Keep only the latest rollback point in addition to current/best
    
    # Sampling configuration
    temperature: float = 1.0
    top_p: float = 0.95
    max_new_tokens: int = 8192
    
    # Training hyperparameters (per-role learning rates)
    proposer_learning_rate: float = 1e-6
    solver_learning_rate: float = 1e-6
    lr_scheduler_type: str = "constant_with_warmup"  # constant LR after a linear warmup
    warmup_ratio: float = 0.05

    num_train_epochs: int = 1
    proposer_num_train_epochs: int = 1
    solver_num_train_epochs: int = 1
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    
    # Paths
    output_dir: str = "output/selfplay"
    log_dir: str = "logs/selfplay"
    
    # Reference buffer configuration
    num_references: int = 1  # k: number of reference examples to show proposer
    
    
    # Distributed training
    use_deepspeed: bool = True  # Enable DeepSpeed by default
    
    # Training memory controls
    train_max_length: int = 8192
    train_max_completion_length: int = 8192
    train_num_generations: int = 8
    enable_gradient_checkpointing: bool = True
    
    # Conda environment (if needed)
    conda_prefix: str = ""

    # =========================================================================
    # vLLM-Accelerated Proposer Generation
    # =========================================================================
    vllm_proposer_batch_multiplier: float = 5.0  # Generate 5x target to compensate for difficulty filtering
    vllm_proposer_samples_per_prompt: int = 4  # Samples per unique prompt
    vllm_proposer_tensor_parallel: int = 4  # Tensor parallel size
    vllm_proposer_gpu_memory_util: float = 0.5  # GPU memory utilization

    # =========================================================================
    # Difficulty-aware training data selection
    # =========================================================================
    solver_difficulty_weights: Tuple[float, float, float] = (0.2, 0.3, 0.5)  # easy, medium, hard

    # Buffer management
    reference_buffer_max_size: int = 512  # Max buffer size; evicts low-value entries when exceeded
    buffer_max_per_signature: int = 3  # Max problems with identical (family, #vars, #cons, sense)

    # Pre-admission scoring
    pre_score_num_rollouts: int = 8   # Rollouts per problem for solve_rate estimation

    # =========================================================================
    # GRPO Training Stability
    # =========================================================================
    proposer_grpo_beta: float = float(os.environ.get("SELFPLAY_PROPOSER_BETA", os.environ.get("SELFPLAY_GRPO_BETA", "0.05")))
    solver_grpo_beta: float = float(os.environ.get("SELFPLAY_SOLVER_BETA", os.environ.get("SELFPLAY_GRPO_BETA", "0.05")))


# =============================================================================
# Worker function for parallel verification (must be module-level for pickle)
# =============================================================================
def _verify_solver_output_worker(args: tuple) -> Dict[str, Any]:
    """
    Verify a single solver output. Used by ProcessPoolExecutor for parallel verification.

    Args:
        args: Tuple of (raw_output, expected_value, rtol, atol, timeout_s)

    Returns:
        Dict with keys: success, is_correct, computed_value, error
    """
    raw_output, expected, rtol, atol, timeout_s = args

    try:
        verifier = OptimizationVerifier(timeout=timeout_s)
        _, verification = verifier.verify_solver_output(raw_output, reference_obj=None, sense="min")

        success = bool(verification.success and verification.objective_value is not None)
        is_correct = False
        computed_value = verification.objective_value

        if success and expected is not None:
            # Compare computed objective against expected benchmark value
            if expected == 0:
                is_correct = abs(computed_value) <= atol
            else:
                is_correct = abs(computed_value - expected) <= rtol * abs(expected) + atol

        return {
            "success": success,
            "is_correct": is_correct,
            "computed_value": computed_value,
            "error": verification.error_message if not success else None,
        }
    except Exception as e:
        return {
            "success": False,
            "is_correct": False,
            "computed_value": None,
            "error": str(e),
        }


def _load_benchmark_dataset(dataset_path) -> list:
    """Load benchmark dataset from .jsonl (line-delimited) or .json (array) file."""
    dataset_path = Path(dataset_path)
    rows = []
    if dataset_path.suffix == ".json":
        with open(dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            rows = data
        else:
            rows = [data]
    else:  # .jsonl
        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
    return rows


def _resolve_benchmark_dataset(data_dir, ds_name_raw: str):
    """Resolve dataset name to (ds_name, dataset_path) trying .jsonl then .json."""
    data_dir = Path(data_dir)
    ds_name_raw = ds_name_raw.strip()

    # If name already has a known extension, use as-is
    if ds_name_raw.endswith(".jsonl"):
        return ds_name_raw[:-6], data_dir / ds_name_raw
    if ds_name_raw.endswith(".json"):
        return ds_name_raw[:-5], data_dir / ds_name_raw

    # Try .jsonl first, then .json
    jsonl_path = data_dir / f"{ds_name_raw}.jsonl"
    if jsonl_path.exists():
        return ds_name_raw, jsonl_path
    json_path = data_dir / f"{ds_name_raw}.json"
    if json_path.exists():
        return ds_name_raw, json_path

    # Return .jsonl path (will fail with a clear "missing file" message downstream)
    return ds_name_raw, jsonl_path


class OptimizationSelfPlay:
    """Self-play training system for optimization tasks."""
    
    # System prompts for proposer and solver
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
    def __init__(self, config: SelfPlayConfig):
        self.config = config
        # Allow environment-level solver overrides so shell launchers can switch backends cleanly.
        env_solver = (os.environ.get("SELFPLAY_SOLVER") or "").strip()
        env_base_model = (os.environ.get("SELFPLAY_BASE_MODEL") or "").strip()
        env_model_type = (os.environ.get("SELFPLAY_MODEL_TYPE") or "").strip()
        env_template_type = (os.environ.get("SELFPLAY_TEMPLATE_TYPE") or "").strip()
        env_use_hf = (os.environ.get("SELFPLAY_USE_HF") or "").strip()
        if env_solver:
            self.config.solver = env_solver
        if env_base_model:
            self.config.base_model = env_base_model
        if env_model_type:
            self.config.model_type = env_model_type
        if env_template_type:
            self.config.template_type = env_template_type
        if env_use_hf:
            self.config.use_hf = env_use_hf.lower() in ("1", "true", "yes")
        self.config.solver = (self.config.solver or "scip").strip().lower()
        supported_solvers = {"scip", "gurobi", "cplex", "ortools", "copt"}
        if self.config.solver not in supported_solvers:
            raise ValueError(
                f"Unsupported solver backend: {self.config.solver!r}. "
                f"Expected one of: {sorted(supported_solvers)}"
            )

        # Code execution verifier (used to validate proposer outputs and solver code)
        self.verifier = OptimizationVerifier(timeout=60)

        # Create directories
        os.makedirs(self.config.output_dir, exist_ok=True)
        os.makedirs(self.config.log_dir, exist_ok=True)
        os.makedirs("sample_output", exist_ok=True)
        
        # Track current model
        self.current_model = config.base_model

        # Load reference buffer for proposer diversity
        self._reference_buffer = self._load_reference_buffer()
        self._checkpoint_history: List[str] = []

        # Track best benchmark eval checkpoint to protect from cleanup
        self._best_eval_ar: float = -1.0
        self._best_eval_checkpoint: Optional[str] = None

        # Optional resume: prefer explicit env var, then config flag.
        env_resume_model = (os.environ.get("SELFPLAY_RESUME_MODEL") or "").strip()
        env_resume_latest = (os.environ.get("SELFPLAY_RESUME_LATEST") or "").strip().lower()
        env_start_iteration = (os.environ.get("SELFPLAY_START_ITERATION") or "").strip()
        env_save_steps = (os.environ.get("SELFPLAY_SAVE_STEPS") or "").strip()
        if env_resume_model:
            self.config.resume_model = env_resume_model
        if env_resume_latest in ("0", "false", "no"):
            # Fresh run: ignore earlier checkpoints and the saved reference buffer.
            self.config.resume_latest_checkpoint = False
            self.config.load_reference_buffer_log = False
            self._reference_buffer = []
        elif env_resume_latest:
            self.config.resume_latest_checkpoint = True
        if env_start_iteration:
            try:
                self.config.start_iteration = int(env_start_iteration)
            except Exception:
                print(f"[resume] Warning: Invalid SELFPLAY_START_ITERATION={env_start_iteration}", flush=True)
        if env_save_steps:
            try:
                self.config.checkpoint_save_steps = int(env_save_steps)
            except Exception:
                print(f"[resume] Warning: Invalid SELFPLAY_SAVE_STEPS={env_save_steps}", flush=True)

        resumed = self._maybe_resume_model()
        self._resumed_from_checkpoint = resumed
        self._resume_phase = getattr(self, "_resume_phase", None)
        if resumed:
            print(f"[resume] Starting from checkpoint: {self.current_model}", flush=True)

    def _swift_module_cmd(self, subcommand: str) -> str:
        """Use the current interpreter instead of the console-script shebang."""
        return f'{shlex.quote(sys.executable)} -m swift.cli.main {subcommand}'

    def _is_checkpoint_dir(self, model_path: Optional[str]) -> bool:
        if not model_path or model_path == "None":
            return False
        try:
            p = Path(model_path)
            return p.is_dir() and p.name.startswith("checkpoint-")
        except Exception:
            return False

    def _register_checkpoint(self, model_path: Optional[str]) -> None:
        if not self._is_checkpoint_dir(model_path):
            return
        p = str(Path(model_path).resolve())
        if not self._checkpoint_history or self._checkpoint_history[-1] != p:
            self._checkpoint_history.append(p)

    def _cleanup_old_checkpoints(self, keep_paths: List[str]) -> None:
        """
        Delete older checkpoint directories under output_dir to reduce disk usage.

        Keeps:
        - Any checkpoint directories explicitly listed in keep_paths
        - All non-checkpoint files (e.g. logging.jsonl) and non-checkpoint folders
        """
        if not self.config.enable_checkpoint_cleanup:
            return

        output_root = Path(self.config.output_dir).resolve()
        keep_dirs = set()
        for p in keep_paths:
            if self._is_checkpoint_dir(p):
                keep_dirs.add(Path(p).resolve())

        if self.config.keep_current_checkpoint_only and self._is_checkpoint_dir(self.current_model):
            keep_dirs.add(Path(self.current_model).resolve())

        # Always keep the best benchmark eval checkpoint
        if self._best_eval_checkpoint and self._is_checkpoint_dir(self._best_eval_checkpoint):
            keep_dirs.add(Path(self._best_eval_checkpoint).resolve())

        # Keep a small rollback window (e.g., current + previous)
        k = max(0, int(self.config.keep_recent_checkpoints))
        if k > 0 and self._checkpoint_history:
            for p in self._checkpoint_history[-k:]:
                if self._is_checkpoint_dir(p):
                    keep_dirs.add(Path(p).resolve())

        # If we still don't have a checkpoint to keep (e.g., base_model is a HF hub id and
        # no history exists yet), keep the most recent checkpoint(s) globally.
        if not keep_dirs:
            all_ckpts = [p.resolve() for p in output_root.rglob("checkpoint-*") if p.is_dir()]
            if not all_ckpts:
                return
            keep_n = max(1, k) if k > 0 else 1
            all_ckpts_sorted = sorted(all_ckpts, key=lambda p: p.stat().st_mtime)
            keep_dirs.update(all_ckpts_sorted[-keep_n:])

        removed = 0
        for ckpt in output_root.rglob("checkpoint-*"):
            try:
                if not ckpt.is_dir():
                    continue
                ckpt_resolved = ckpt.resolve()
                if ckpt_resolved in keep_dirs:
                    continue
                shutil.rmtree(ckpt_resolved, ignore_errors=False)
                removed += 1
            except Exception as e:
                print(f"  [checkpoint-cleanup] Failed to remove {ckpt}: {e}")

        if removed:
            print(f"  [checkpoint-cleanup] Removed {removed} old checkpoints (kept {len(keep_dirs)})")

    def _maybe_resume_model(self) -> bool:
        """
        Intelligent resume: scan checkpoints to determine where to continue.

        Returns True if a resume model was selected and exists on disk.
        Sets self.config.start_iteration automatically based on checkpoint state.
        """
        # 1) Explicit resume model path (highest priority)
        resume_model = (getattr(self.config, "resume_model", "") or "").strip()
        if resume_model:
            if Path(resume_model).is_dir():
                self.current_model = resume_model
                self._register_checkpoint(self.current_model)
                return True
            print(f"[resume] Warning: resume_model does not exist: {resume_model}", flush=True)

        # 2) Auto-detect resume state from checkpoint history
        if bool(self.config.resume_latest_checkpoint):
            resume_state = self._detect_resume_state()
            if resume_state:
                self.current_model = resume_state['checkpoint']
                self._resume_phase = resume_state.get('resume_phase')
                self._register_checkpoint(self.current_model)

                # Auto-set start_iteration based on detected state
                if resume_state['start_iteration'] is not None:
                    self.config.start_iteration = resume_state['start_iteration']
                    print(f"[resume] Auto-detected start_iteration={resume_state['start_iteration']}", flush=True)

                return True
            print(f"[resume] Warning: No checkpoint found under {self.config.output_dir}", flush=True)

        return False

    def _detect_resume_state(self) -> Optional[Dict[str, Any]]:
        """
        Scan checkpoint directories to determine optimal resume point.

        Returns dict with:
            - checkpoint: path to latest checkpoint to load
            - start_iteration: which iteration to start from
            - resume_phase: 'solver' or 'complete'
        """
        import re
        output_dir = self.config.output_dir
        if not output_dir or not Path(output_dir).exists():
            return None

        print(f"\n[resume] Scanning checkpoints in: {output_dir}", flush=True)

        # Track state for each iteration.
        iteration_states = {}  # iter_idx -> {'solver_ckpt': ..., 'proposer_ckpt': ...}

        # Scan for solver checkpoints: iter_{N}_solver/v*/checkpoint-*
        for solver_dir in Path(output_dir).glob("iter_*_solver"):
            match = re.match(r"iter_(\d+)_solver", solver_dir.name)
            if not match:
                continue
            iter_idx = int(match.group(1))
            solver_ckpt = self._find_latest_checkpoint(str(solver_dir))
            if solver_ckpt:
                if iter_idx not in iteration_states:
                    iteration_states[iter_idx] = {}
                iteration_states[iter_idx]['solver_ckpt'] = solver_ckpt
                print(f"  [iter {iter_idx}] solver checkpoint: {solver_ckpt}", flush=True)

        # Scan for proposer GRPO checkpoints: iter_{N}_proposer/v*/checkpoint-*
        for proposer_dir in Path(output_dir).glob("iter_*_proposer"):
            match = re.match(r"iter_(\d+)_proposer", proposer_dir.name)
            if not match:
                continue
            iter_idx = int(match.group(1))
            proposer_ckpt = self._find_latest_checkpoint(str(proposer_dir))
            if proposer_ckpt:
                if iter_idx not in iteration_states:
                    iteration_states[iter_idx] = {}
                iteration_states[iter_idx]['proposer_ckpt'] = proposer_ckpt
                print(f"  [iter {iter_idx}] proposer checkpoint: {proposer_ckpt}", flush=True)

        if not iteration_states:
            return None

        # Determine optimal resume point
        print(f"\n[resume] Found states for iterations: {sorted(iteration_states.keys())}", flush=True)

        # Find the latest checkpoint and determine start iteration
        latest_checkpoint = None
        start_iteration = 0
        resume_phase = None

        for iter_idx in sorted(iteration_states.keys(), reverse=True):
            state = iteration_states[iter_idx]

            # Case 1: Solver checkpoint exists for this iteration
            # → This iteration is complete, start from iter_idx + 1
            if 'solver_ckpt' in state:
                latest_checkpoint = state['solver_ckpt']
                start_iteration = iter_idx + 1
                resume_phase = 'complete'
                print(f"\n[resume] Iteration {iter_idx} COMPLETE (solver trained)", flush=True)
                print(f"  → Will start from iteration {start_iteration}", flush=True)
                break

            # Case 2: Proposer checkpoint exists but no solver
            # → Proposer training done, need solver training
            # → Start from this iteration (proposer step will be skipped)
            elif 'proposer_ckpt' in state:
                latest_checkpoint = state['proposer_ckpt']
                start_iteration = iter_idx
                resume_phase = 'solver'
                print(
                    f"\n[resume] Iteration {iter_idx} PARTIAL "
                    f"(proposer checkpoint found, downstream steps pending)",
                    flush=True,
                )
                print(f"  → Will resume iteration {iter_idx} after proposer training", flush=True)
                break

        if latest_checkpoint:
            print(f"\n[resume] RESUME DECISION:", flush=True)
            print(f"  Checkpoint: {latest_checkpoint}", flush=True)
            print(f"  Start iteration: {start_iteration}", flush=True)
            print(f"  Resume phase: {resume_phase}", flush=True)
            return {
                'checkpoint': latest_checkpoint,
                'start_iteration': start_iteration,
                'resume_phase': resume_phase,
            }

        return None
    
    def _load_reference_buffer(self) -> List[Dict[str, Any]]:
        """Initialize the reference buffer: empty (B_0 = {}), or restored from the log when resuming."""
        buffer: List[Dict[str, Any]] = []

        # Optionally load prior generated problems from log_dir/reference_buffer.jsonl (for resume)
        if bool(getattr(self.config, "load_reference_buffer_log", True)):
            buffer = self._load_reference_buffer_log(buffer)

        # Enforce max size on load (in case file had more entries than limit)
        max_size = getattr(self.config, 'reference_buffer_max_size', 512)
        if len(buffer) > max_size:
            print(f"  Buffer loaded {len(buffer)} entries, exceeds max {max_size}. Evicting...", flush=True)
            self._reference_buffer = buffer
            self._evict_buffer_entries(max_size)
            buffer = self._reference_buffer

        return buffer

    def _load_reference_buffer_log(self, buffer: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Load previously generated valid problems from `{log_dir}/reference_buffer.jsonl`.
        This allows restarting from a checkpoint without losing buffer diversity.
        """
        buffer_file = Path(self.config.log_dir) / "reference_buffer.jsonl"
        if not buffer_file.exists():
            return buffer

        seen_ids = {str(p.get("problem_id")) for p in buffer if p.get("problem_id") is not None}
        added = 0
        try:
            with open(buffer_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not entry.get("valid", False):
                        continue
                    pid = str(entry.get("problem_id"))
                    if not pid or pid in seen_ids:
                        continue
                    buffer.append(entry)
                    seen_ids.add(pid)
                    added += 1
        except Exception as e:
            print(f"Warning: Could not load reference buffer log {buffer_file}: {e}")
            return buffer

        if added:
            print(f"Loaded {added} prior problems from {buffer_file} (buffer now {len(buffer)})")
        return buffer
    
    def _sample_references(self, k: int) -> Tuple[str, str]:
        """
        Sample k random examples from the reference buffer.
        
        Args:
            k: Number of references to sample
            
        Returns:
            (model_references_str, story_references_str) formatted for prompt
        """
        import random
        
        if not self._reference_buffer:
            return "No references available yet.", "No references available yet."

        pool = [p for p in self._reference_buffer if p.get('difficulty_category') != 'unsolvable']
        if not pool:
            return "No references available yet.", "No references available yet."

        num_samples = min(k, len(pool))
        samples = random.sample(pool, num_samples)
        
        # Format mathematical model references (family, variables, sense, objective, constraints)
        model_refs = []
        for idx, sample in enumerate(samples, 1):
            parsed = sample.get('parsed', {})
            family = parsed.get('family', sample.get('family', ''))
            sense = parsed.get('sense', sample.get('sense', ''))
            variables = parsed.get('variables', sample.get('variables', []))
            objective = parsed.get('objective', sample.get('objective', ''))
            constraints = parsed.get('constraints', sample.get('constraints', []))
            
            if sense and objective:
                # Format variables as "name:type:lb:ub; ..."
                variables_str = ""
                if isinstance(variables, list) and variables:
                    if isinstance(variables[0], dict):
                        variables_str = '; '.join(
                            f"{v.get('name','').strip()}:{v.get('type','C').strip()}:{v.get('lb','None').strip()}:{v.get('ub','None').strip()}"
                            for v in variables
                            if v and v.get('name')
                        )
                    else:
                        variables_str = '; '.join(str(v).strip() for v in variables if str(v).strip())
                variables_str = variables_str or "None"

                # Format constraints as a semicolon-separated string
                if isinstance(constraints, list):
                    constraints_str = '; '.join(constraints)
                else:
                    constraints_str = str(constraints)
                
                model_ref = f"""Reference {idx}:
###family: {family}
###sense: {sense}
###variables: {variables_str}
###objective: {objective}
###constraints: {constraints_str}"""
                model_refs.append(model_ref)
        
        # Format story references
        story_refs = []
        for idx, sample in enumerate(samples, 1):
            story = (sample.get('parsed', {}).get('description') or 
                    sample.get('description', '') or 
                    sample.get('story', ''))
            if story:
                story_refs.append(f"Reference {idx}: {story}")
        
        model_references_str = "\n\n".join(model_refs) if model_refs else "No model references available."
        story_references_str = "\n\n".join(story_refs) if story_refs else "No story references available."
        
        return model_references_str, story_references_str
    
    @staticmethod
    def _problem_signature(problem: Dict[str, Any]) -> tuple:
        """Compute a lightweight structural signature for dedup."""
        parsed = problem.get('parsed', {})
        family = (parsed.get('family') or problem.get('family', '')).strip().upper()
        sense = (parsed.get('sense') or problem.get('sense', '')).strip().lower()
        variables = parsed.get('variables') or problem.get('variables', [])
        constraints = parsed.get('constraints') or problem.get('constraints', [])
        n_vars = len(variables) if isinstance(variables, list) else 0
        n_cons = len(constraints) if isinstance(constraints, list) else 0
        return (family, n_vars, n_cons, sense)

    def _update_reference_buffer(self, new_problems: List[Dict[str, Any]], iter_idx: int = -1):
        """
        Add newly generated valid problems to the reference buffer.

        Features:
        - Tracks solve_rate, difficulty_category, iteration_added
        - Family-aware deduplication (max N problems per structural signature)
        - Quality-based eviction when buffer exceeds max size

        Args:
            new_problems: List of problem dictionaries with 'valid' flag
            iter_idx: Current iteration index (-1 if unknown)
        """
        max_per_sig = self.config.buffer_max_per_signature

        # Count existing signatures for dedup
        sig_counts = {}
        for p in self._reference_buffer:
            sig = self._problem_signature(p)
            sig_counts[sig] = sig_counts.get(sig, 0) + 1

        added = 0
        skipped_dup = 0
        for problem in new_problems:
            if not problem.get('valid', False):
                continue

            # Deduplication: skip if too many with same signature
            sig = self._problem_signature(problem)
            if sig_counts.get(sig, 0) >= max_per_sig:
                skipped_dup += 1
                continue

            # Add metadata for dynamic buffer management
            problem_copy = dict(problem)
            if 'solve_rate' not in problem_copy:
                problem_copy['solve_rate'] = None
            if 'difficulty_category' not in problem_copy:
                problem_copy['difficulty_category'] = 'unknown'
            if 'iteration_added' not in problem_copy:
                problem_copy['iteration_added'] = iter_idx

            self._reference_buffer.append(problem_copy)
            sig_counts[sig] = sig_counts.get(sig, 0) + 1
            added += 1

        if added > 0 or skipped_dup > 0:
            msg = f"  Added {added} new problems to reference buffer (total: {len(self._reference_buffer)})"
            if skipped_dup > 0:
                msg += f", skipped {skipped_dup} duplicates"
            print(msg, flush=True)

            self._persist_buffer_full()

        # Eviction: if buffer exceeds max size, drop low-value entries
        max_size = getattr(self.config, 'reference_buffer_max_size', 512)
        if len(self._reference_buffer) > max_size:
            self._evict_buffer_entries(max_size)

    def _evict_buffer_entries(self, target_size: int):
        """
        Two-phase eviction to maintain buffer quality.

        Phase 1 (always): Remove zero-value entries regardless of buffer size
          - unsolvable (solve_rate == 0): no training signal
          - fully solved (solve_rate >= 1.0): already trivial

        Phase 2 (size-based): If buffer still exceeds target_size, remove
          lowest-value entries by priority:
          1. unknown (solve_rate == None) — unvalidated, uncertain value, oldest first
          2. easy (solve_rate > 0.75) — already mastered, oldest first
          3. medium (0.25 < solve_rate <= 0.75) — useful, evict later
          4. hard (solve_rate <= 0.25) — most valuable, evict last
        """
        # Phase 1: Unconditional removal of zero-value entries
        before = len(self._reference_buffer)
        self._reference_buffer = [
            p for p in self._reference_buffer
            if not (p.get('difficulty_category') == 'unsolvable'
                    or (p.get('solve_rate') is not None and p.get('solve_rate') >= 1.0))
        ]
        phase1_removed = before - len(self._reference_buffer)

        # Phase 2: Size-based eviction
        phase2_removed = 0
        evicted_cats = {}
        if len(self._reference_buffer) > target_size:
            to_remove = len(self._reference_buffer) - target_size

            def eviction_priority(p):
                cat = p.get('difficulty_category', 'unknown')
                iteration = p.get('iteration_added', 0)
                if cat == 'unknown':
                    return (0, iteration)  # unvalidated, evict first
                if cat == 'easy':
                    return (1, iteration)  # mastered but confirmed, evict second
                if cat == 'medium':
                    return (2, iteration)
                # hard — most valuable, evict last
                return (3, iteration)

            indexed = [(eviction_priority(p), i) for i, p in enumerate(self._reference_buffer)]
            indexed.sort()
            remove_indices = set(idx for _, idx in indexed[:to_remove])

            for idx in remove_indices:
                cat = self._reference_buffer[idx].get('difficulty_category', 'unknown')
                evicted_cats[cat] = evicted_cats.get(cat, 0) + 1

            self._reference_buffer = [
                p for i, p in enumerate(self._reference_buffer) if i not in remove_indices
            ]
            phase2_removed = to_remove

        total_removed = phase1_removed + phase2_removed
        if total_removed > 0:
            parts = []
            if phase1_removed > 0:
                parts.append(f"phase1: {phase1_removed} unsolvable/trivial")
            if phase2_removed > 0:
                cat_str = ', '.join(f"{k}={v}" for k, v in sorted(evicted_cats.items()))
                parts.append(f"phase2: {phase2_removed} size-based ({cat_str})")
            print(
                f"  Buffer eviction: removed {total_removed} entries ({'; '.join(parts)}), "
                f"buffer size: {len(self._reference_buffer)}",
                flush=True,
            )

            # Rewrite buffer file to match in-memory state
            self._persist_buffer_full()

    def _persist_buffer_full(self):
        """Rewrite reference_buffer.jsonl to match in-memory buffer exactly."""
        try:
            buffer_file = f"{self.config.log_dir}/reference_buffer.jsonl"
            with open(buffer_file, 'w', encoding='utf-8') as f:
                for p in self._reference_buffer:
                    f.write(json.dumps(p, ensure_ascii=False) + '\n')
        except Exception as e:
            print(f"  Warning: Could not rewrite buffer file: {e}", flush=True)

    def _classify_difficulty(self, solve_rate: Optional[float]) -> str:
        """Classify problem difficulty based on solve rate."""
        if solve_rate is None:
            return 'unknown'
        if solve_rate == 0:
            return 'unsolvable'
        if solve_rate <= 0.25:
            return 'hard'
        if solve_rate <= 0.75:
            return 'medium'
        return 'easy'

    def _annotate_buffer_from_orm_log(self, orm_log_path: str, iter_idx: int):
        """
        Parse solver ORM log to annotate buffer entries with solve rates.

        Zero extra inference cost: GRPO already ran G attempts per problem,
        we just read back the results. Each ORM log entry has problem_id,
        reference_obj, sense, and verification details. We group by problem_id
        and compute solve_rate = count(objective-correct rollouts) / total_attempts.

        Args:
            orm_log_path: Path to solver ORM log (e.g., iter_N_solver_orm.log)
            iter_idx: Current iteration index
        """
        import re

        if not os.path.exists(orm_log_path):
            return

        # Step 1: Parse ORM log — collect problem_id → objective-correct attempts
        # Log format:
        #   [SolverORM] idx=N problem_id=PID reference_obj=X.X sense=Y
        #   [SolverORM] idx=N reward=X.XXXX ... objective_success=True ...
        ref_pattern = re.compile(
            r'\[SolverORM\] idx=(\d+) problem_id=(\S+) reference_obj=([\d.eE+-]+) sense=(\w+)'
        )
        reward_pattern = re.compile(
            r'\[SolverORM\] idx=(\d+) reward=([\d.]+)'
        )

        current_ref = {}  # idx -> problem_id
        problem_stats = {}  # problem_id -> {'attempts': N, 'successes': N}

        try:
            with open(orm_log_path, 'r', encoding='utf-8') as f:
                for line in f:
                    # Reference announcement: idx -> problem_id
                    m_ref = ref_pattern.search(line)
                    if m_ref:
                        idx = m_ref.group(1)
                        pid = m_ref.group(2)
                        current_ref[idx] = pid
                        continue

                    # Check for reward line
                    m_rew = reward_pattern.search(line)
                    if m_rew:
                        idx = m_rew.group(1)
                        pid = current_ref.get(idx)
                        if pid is None:
                            continue
                        if pid not in problem_stats:
                            problem_stats[pid] = {'attempts': 0, 'successes': 0}
                        problem_stats[pid]['attempts'] += 1

                        # A rollout counts as solved only if the executed code
                        # produced the correct objective value.
                        m_obj_success = re.search(r'objective_success=(True|False)', line)
                        objective_success = bool(m_obj_success and m_obj_success.group(1) == 'True')
                        if objective_success:
                            problem_stats[pid]['successes'] += 1
        except Exception as e:
            print(f"  [Iter {iter_idx}] Failed to parse ORM log: {e}", flush=True)
            return

        if not problem_stats:
            return

        # Step 2: Build buffer lookup index
        buffer_by_id = {}
        for problem in self._reference_buffer:
            pid = problem.get('problem_id')
            if pid:
                buffer_by_id[pid] = problem

        # Step 3: Match and annotate
        updated = 0
        for pid, stats in problem_stats.items():
            if stats['attempts'] == 0:
                continue
            solve_rate = stats['successes'] / stats['attempts']

            problem = buffer_by_id.get(pid)
            if problem is not None:
                problem['solve_rate'] = solve_rate
                problem['difficulty_category'] = self._classify_difficulty(solve_rate)
                updated += 1

        # Step 4: Log results
        if updated > 0:
            cats = {}
            for p in self._reference_buffer:
                cat = p.get('difficulty_category', 'unknown')
                cats[cat] = cats.get(cat, 0) + 1
            cat_str = ', '.join(f"{k}={v}" for k, v in sorted(cats.items()))
            print(
                f"  [Iter {iter_idx}] Buffer annotated from ORM log: "
                f"{updated}/{len(self._reference_buffer)} problems updated. "
                f"Distribution: {cat_str}",
                flush=True,
            )
            # Persist updated solve_rate/difficulty_category to disk
            self._persist_buffer_full()

    def _score_valid_problems_vllm(
        self,
        valid_problems: List[Dict[str, Any]],
        solver_model_path: str,
        iter_idx: int,
        num_rollouts: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Score valid proposer outputs with vLLM solver to get solve_rates before buffer admission.

        Uses batch_score.py subprocess (same isolation pattern as generate_problems_vllm_batch).
        Returns problems enriched with solve_rate and difficulty_category.
        Raises RuntimeError if scoring fails.
        """
        import gc
        import torch
        import torch.distributed as dist

        if not valid_problems:
            return valid_problems

        print(f"  [Iter {iter_idx}] Pre-scoring {len(valid_problems)} problems with vLLM solver ({num_rollouts} rollouts)...", flush=True)

        # Clean up distributed state before subprocess
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        gc.collect()
        torch.cuda.empty_cache()

        # Prepare scoring input: extract {description, objective_value, sense}
        scoring_problems = []
        valid_indices = []  # Map scoring index -> valid_problems index
        for i, problem in enumerate(valid_problems):
            parsed = problem.get('parsed', {}) or {}
            description = parsed.get('description') or problem.get('description', '')
            if not description:
                continue
            scoring_problems.append({
                "description": description,
                "objective_value": problem.get('objective_value'),
                "sense": problem.get('sense', 'min'),
            })
            valid_indices.append(i)

        if not scoring_problems:
            print(f"  [Iter {iter_idx}] No problems with descriptions to score", flush=True)
            return valid_problems

        # Write input and prepare subprocess
        temp_dir = f"{self.config.output_dir}/iter_{iter_idx}"
        os.makedirs(temp_dir, exist_ok=True)
        temp_input = f"{temp_dir}/pre_score_input.json"
        temp_output = f"{temp_dir}/pre_score_output.json"

        with open(temp_input, 'w', encoding='utf-8') as f:
            json.dump(scoring_problems, f, ensure_ascii=False)

        base_tp_size = int(getattr(self.config, "vllm_proposer_tensor_parallel", 4))
        base_gpu_mem = float(getattr(self.config, "vllm_proposer_gpu_memory_util", 0.5))

        # Adaptive batch_size: keep each vLLM call to ~256 prompts (batch_size * num_rollouts)
        pre_score_batch_size = max(1, 256 // max(1, num_rollouts))

        # Clean environment (same pattern as generate_problems_vllm_batch)
        env = os.environ.copy()
        env['MASTER_ADDR'] = '127.0.0.1'
        env['MASTER_PORT'] = '29705'
        env['VLLM_HOST_IP'] = '127.0.0.1'
        env['NCCL_SOCKET_IFNAME'] = 'lo'
        env['GLOO_SOCKET_IFNAME'] = 'lo'
        env['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

        for key in list(env.keys()):
            if key.startswith("PMI_") or key.startswith("PMIX_") or key == "SLURM_MPI_TYPE":
                del env[key]

        # Run subprocess with retry
        max_retries = 3
        results = None
        attempt_settings = [
            (base_tp_size, base_gpu_mem),
            (min(base_tp_size, 2), min(base_gpu_mem, 0.4)),
            (1, min(base_gpu_mem, 0.3)),
        ]
        min_total_gib = _get_min_visible_gpu_total_gib()

        for attempt in range(max_retries):
            tp_size, gpu_mem = attempt_settings[min(attempt, len(attempt_settings) - 1)]
            env['MASTER_PORT'] = str(29705 + attempt * 100)
            print(
                f"  [PreScore] Attempt {attempt + 1}/{max_retries} "
                f"(tp={tp_size}, gpu_memory_utilization={gpu_mem})...",
                flush=True,
            )
            _wait_for_available_gpu_memory(
                min_free_gib=max(12.0, min_total_gib * gpu_mem),
                timeout_sec=180,
                poll_interval_sec=5,
                label="vLLM pre-score startup",
            )

            cmd = [
                sys.executable,
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "batch_score.py"),
                "--model_path", solver_model_path,
                "--solver_backend", self.config.solver,
                "--input_file", temp_input,
                "--output_file", temp_output,
                "--tensor_parallel_size", str(tp_size),
                "--max_model_len", str(self.config.train_max_length),
                "--gpu_memory_utilization", str(gpu_mem),
                "--num_rollouts", str(num_rollouts),
                "--temperature", str(self.config.temperature),
                "--max_tokens", str(self.config.max_new_tokens),
                "--batch_size", str(pre_score_batch_size),
                "--verify_workers", "8",
            ]

            try:
                # Timeout scales with number of problems (batched generation + parallel verify).
                # Base 300s + ~10s per problem (generation + verification amortised).
                prescore_timeout = max(1200, 300 + len(scoring_problems) * 10)
                _run_subprocess_safe(cmd, env=env, timeout=prescore_timeout, label="PreScore")

                with open(temp_output, 'r', encoding='utf-8') as f:
                    results = json.load(f)
                break

            except Exception as e:
                print(f"  [PreScore] Attempt {attempt + 1} failed: {e}", flush=True)
                if attempt < max_retries - 1:
                    time.sleep(10 * (attempt + 1))

        if results is None:
            raise RuntimeError("Pre-scoring failed; refusing unscored curriculum")

        # Apply solve_rates back to valid_problems
        solve_rates = results.get("solve_rates", [])
        if len(solve_rates) != len(valid_indices):
            raise RuntimeError("Incomplete pre-score results")
        scored_count = 0
        for j, vi in enumerate(valid_indices):
            sr = solve_rates[j]
            valid_problems[vi]['solve_rate'] = sr
            valid_problems[vi]['difficulty_category'] = self._classify_difficulty(sr)
            scored_count += 1

        # Ensure all problems have n_vars/n_cons (needed for adaptive targets)
        for p in valid_problems:
            if 'n_vars' not in p or 'n_cons' not in p:
                sig = self._problem_signature(p)
                p['n_vars'] = sig[1]
                p['n_cons'] = sig[2]

        # Log distribution
        cats = {}
        for p in valid_problems:
            cat = p.get('difficulty_category', 'unknown')
            cats[cat] = cats.get(cat, 0) + 1
        cat_str = ', '.join(f"{k}={v}" for k, v in sorted(cats.items()))
        print(
            f"  [Iter {iter_idx}] Pre-scored {scored_count}/{len(valid_problems)} problems. "
            f"Distribution: {cat_str}",
            flush=True,
        )

        return valid_problems

    def _select_for_buffer(
        self,
        scored_problems: List[Dict[str, Any]],
        target_count: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Select problems for buffer admission, using configured difficulty weights.

        Drops unsolvable and fully solved problems; uses weighted selection when capped.
        If target_count is None, includes all non-unsolvable problems.
        """
        import numpy as np

        easy_w, medium_w, hard_w = self.config.solver_difficulty_weights
        weight_map = {
            'easy': easy_w,
            'medium': medium_w,
            'hard': hard_w,
            'unsolvable': 0.0,
            'unknown': 0.3,
        }

        # Filter out unsolvable and fully-solved (no training signal)
        candidates = []
        weights = []
        dropped = 0
        for p in scored_problems:
            sr = p.get('solve_rate')
            if sr is not None and sr >= 1.0:
                dropped += 1
                continue
            cat = p.get('difficulty_category', 'unknown')
            w = weight_map.get(cat, 0.3)
            if w <= 0:
                dropped += 1
                continue
            candidates.append(p)
            weights.append(w)

        if dropped > 0:
            print(f"  [SelectBuffer] Dropped {dropped} unsolvable/trivial problems", flush=True)

        if not candidates:
            return []

        # If no target_count or enough room, include all non-dropped
        if target_count is None or len(candidates) <= target_count:
            return candidates

        # Weighted random selection
        weights_arr = np.array(weights, dtype=np.float64)
        weights_arr /= weights_arr.sum()
        indices = np.random.choice(len(candidates), size=target_count, replace=False, p=weights_arr)
        selected = [candidates[i] for i in indices]

        # Log selection
        sel_cats = {}
        for p in selected:
            cat = p.get('difficulty_category', 'unknown')
            sel_cats[cat] = sel_cats.get(cat, 0) + 1
        cat_str = ', '.join(f"{k}={v}" for k, v in sorted(sel_cats.items()))
        print(f"  [SelectBuffer] Selected {len(selected)} from {len(candidates)}: {cat_str}", flush=True)

        return selected

    def _sample_solver_training_problems(self, new_problems, target_count):
        from paper_curriculum import sample_solver_problems
        return sample_solver_problems(new_problems, self._reference_buffer, target_count)

    def generate_problems_vllm_batch(
        self,
        model: str,
        iter_idx: int,
        target_count: int = 64,
        update_reference_buffer: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        vLLM-accelerated batch generation of valid proposer problems.

        Uses subprocess isolation to avoid distributed state conflicts with DeepSpeed.
        Generates a candidate batch scaled from target_count and returns all valid problems.

        Args:
            model: Path to proposer model checkpoint
            iter_idx: Current iteration index
            target_count: Target number of valid problems
            update_reference_buffer: Whether to add valid problems to buffer

        Returns:
            List of valid problem dictionaries
        """
        import gc
        import torch
        import torch.distributed as dist

        print(f"[Iter {iter_idx}] vLLM batch generation: target={target_count} valid problems", flush=True)

        # Clean up distributed state before vLLM subprocess
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        gc.collect()
        torch.cuda.empty_cache()

        # Calculate how many to generate (multiplier to ensure enough valid)
        multiplier = self.config.vllm_proposer_batch_multiplier
        samples_per_prompt = getattr(self.config, "vllm_proposer_samples_per_prompt", 4)
        total_to_generate = int(target_count * multiplier)
        num_prompts = max(1, total_to_generate // samples_per_prompt)

        print(f"  Generating {num_prompts} prompts × {samples_per_prompt} samples = {num_prompts * samples_per_prompt} completions", flush=True)

        # Prepare diverse prompts with references from buffer
        prompts = []

        if self._reference_buffer:
            base_prompt = load_proposer_prompt(solver=self.config.solver)
        else:
            base_prompt = load_seed_proposer_prompt(solver=self.config.solver)

        for i in range(num_prompts):
            if self._reference_buffer:
                model_refs, story_refs = self._sample_references(self.config.num_references)
                prompt = base_prompt.replace("{Model_REFERENCES_FROM_BUFFER}", model_refs)
                prompt = prompt.replace("{STORY_REFERENCES_FROM_BUFFER}", story_refs)
            else:
                prompt = base_prompt
            prompts.append(prompt)

        # Save prompts to temp file
        temp_dir = f"{self.config.output_dir}/iter_{iter_idx}"
        os.makedirs(temp_dir, exist_ok=True)
        temp_prompts_path = f"{temp_dir}/vllm_proposer_prompts.json"
        temp_completions_path = f"{temp_dir}/vllm_proposer_completions.json"

        with open(temp_prompts_path, 'w', encoding='utf-8') as f:
            json.dump(prompts, f, ensure_ascii=False)

        # Build subprocess command
        base_tp_size = int(getattr(self.config, "vllm_proposer_tensor_parallel", 4))
        base_gpu_mem = float(getattr(self.config, "vllm_proposer_gpu_memory_util", 0.5))

        # Set up clean environment
        env = os.environ.copy()
        env['MASTER_ADDR'] = '127.0.0.1'
        env['MASTER_PORT'] = '29305'
        env['VLLM_HOST_IP'] = '127.0.0.1'
        env['NCCL_SOCKET_IFNAME'] = 'lo'
        env['GLOO_SOCKET_IFNAME'] = 'lo'
        env['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

        # Clear MPI/PMI variables before launching vLLM
        for key in list(env.keys()):
            if key.startswith("PMI_") or key.startswith("PMIX_") or key == "SLURM_MPI_TYPE":
                del env[key]

        # Run subprocess with retry
        max_retries = 3
        completions = None
        attempt_settings = [
            (base_tp_size, base_gpu_mem),
            (min(base_tp_size, 2), min(base_gpu_mem, 0.4)),
            (1, min(base_gpu_mem, 0.3)),
        ]
        min_total_gib = _get_min_visible_gpu_total_gib()

        for attempt in range(max_retries):
            tp_size, gpu_mem = attempt_settings[min(attempt, len(attempt_settings) - 1)]
            env['MASTER_PORT'] = str(29305 + attempt * 100)
            print(
                f"  [vLLM] Attempt {attempt + 1}/{max_retries} "
                f"(tp={tp_size}, gpu_memory_utilization={gpu_mem})...",
                flush=True,
            )

            _wait_for_available_gpu_memory(
                min_free_gib=max(12.0, min_total_gib * gpu_mem),
                timeout_sec=180,
                poll_interval_sec=5,
                label="vLLM proposer startup",
            )

            cmd = [
                sys.executable,
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "batch_generate.py"),
                "--model_path", model,
                "--input_file", temp_prompts_path,
                "--output_file", temp_completions_path,
                "--tensor_parallel_size", str(tp_size),
                "--max_model_len", str(self.config.train_max_length),
                "--gpu_memory_utilization", str(gpu_mem),
                "--samples_per_prompt", str(samples_per_prompt),
                "--temperature", str(self.config.temperature),
                "--top_p", str(self.config.top_p),
                "--max_tokens", str(self.config.max_new_tokens),
            ]

            try:
                _run_subprocess_safe(cmd, env=env, timeout=1800, label="vLLM")

                with open(temp_completions_path, 'r', encoding='utf-8') as f:
                    completions = json.load(f)
                print(f"  [vLLM] Generated {len(completions)} raw completions", flush=True)
                break

            except Exception as e:
                print(f"  [vLLM] Attempt {attempt + 1} failed: {e}", flush=True)
                if attempt < max_retries - 1:
                    time.sleep(10 * (attempt + 1))

        if completions is None:
            raise RuntimeError("vLLM problem generation failed after all retries")

        # Verify completions and filter to valid problems
        print(f"  Verifying {len(completions)} completions...", flush=True)
        valid_problems = []

        for i, item in enumerate(completions):
            try:
                raw = item.get("completion", "")
                parsed, verification = self.verifier.verify_proposer_output(raw)

                problem_data = {
                    "raw_response": raw,
                    "parsed": parsed,
                    "verification": {
                        "success": verification.success,
                        "objective_value": verification.objective_value,
                        "error_message": verification.error_message,
                    },
                    "valid": verification.success,
                    "objective_value": verification.objective_value,
                    "problem_id": f"iter_{iter_idx}_vllm_{i}",
                    "sense": parsed.get("sense", "min") if parsed else "min",
                    "family": parsed.get("family", "unknown") if parsed else "unknown",
                }

                if verification.success:
                    valid_problems.append(problem_data)

            except Exception:
                continue

        print(f"  Validated: {len(valid_problems)} valid out of {len(completions)} ({100*len(valid_problems)/len(completions):.1f}%)", flush=True)

        # Save valid problems
        output_file = f"sample_output/iter_{iter_idx}_vllm_valid_problems.jsonl"
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            for p in valid_problems:
                f.write(json.dumps(p, ensure_ascii=False) + '\n')

        # Update reference buffer
        if update_reference_buffer and valid_problems:
            self._update_reference_buffer(valid_problems, iter_idx=iter_idx)

        print(f"[Iter {iter_idx}] vLLM batch generation complete: {len(valid_problems)} valid problems", flush=True)
        return valid_problems

    def _find_latest_checkpoint(self, output_dir: str, min_mtime: Optional[float] = None) -> Optional[str]:
        """
        Find the latest `checkpoint-*` directory under `output_dir` (recursive).
        If `min_mtime` is given, only checkpoints written after it are considered.

        ms-swift typically writes checkpoints under a versioned folder like:
          output_dir/v0-YYYYMMDD-HHMMSS/checkpoint-XX
        so we must search recursively rather than only `os.listdir(output_dir)`.
        """
        if not output_dir:
            return None
        root = Path(output_dir)
        if not root.exists():
            return None

        import re

        best_path: Optional[Path] = None
        best_key: Tuple[int, float] = (-1, -1.0)  # (step, mtime)
        for ckpt in root.rglob("checkpoint-*"):
            try:
                if not ckpt.is_dir():
                    continue
                m = re.fullmatch(r"checkpoint-(\d+)", ckpt.name)
                step = int(m.group(1)) if m else -1
                mtime = ckpt.stat().st_mtime
                if min_mtime is not None and mtime < min_mtime:
                    continue
                key = (step, mtime)
                if key > best_key:
                    best_key = key
                    best_path = ckpt
            except Exception:
                continue

        return str(best_path) if best_path else None

    @staticmethod
    def _completed_checkpoint_from_log(log_file: str, min_mtime: float, max_steps: int) -> Optional[str]:
        """
        Return the final checkpoint if the ms-swift log shows a finished run, else None.

        Required: the "End time of running main" line, no Traceback before it, and a
        `last_model_checkpoint` written after `min_mtime` whose trainer_state.json has
        reached `max_steps`.
        """
        if not os.path.exists(log_file):
            return None
        with open(log_file, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
        end_idx = next(
            (i for i in range(len(lines) - 1, -1, -1) if 'End time of running main:' in lines[i]),
            None,
        )
        if end_idx is None or any('Traceback' in line for line in lines[:end_idx]):
            return None
        ckpt = None
        for line in lines[:end_idx]:
            if 'last_model_checkpoint: ' in line:
                ckpt = line.split('last_model_checkpoint: ')[1].strip().strip('"').strip("'").rstrip(',')
        if not ckpt or ckpt in ('None', 'null'):
            return None
        path = Path(ckpt)
        state_file = path / 'trainer_state.json'
        if not (path.is_dir() and (path / 'config.json').exists() and state_file.exists()):
            return None
        if path.stat().st_mtime < min_mtime:
            return None
        try:
            with open(state_file, 'r', encoding='utf-8') as f:
                global_step = int(json.load(f).get('global_step', -1))
        except Exception:
            return None
        return str(path) if global_step >= max_steps else None

    def train_with_grpo(
        self, 
        model: str, 
        training_data: List[Dict[str, Any]], 
        iter_idx: int,
        role: str = "proposer"
    ) -> str:
        """
        Train the model using GRPO on the collected data with rewards.
        
        Args:
            model: Path to current model checkpoint
            training_data: List of examples with query and response (plus reference_obj, sense, problem_id for solver)
            iter_idx: Current iteration index
            role: "proposer" or "solver"
        
        Returns:
            Path to new checkpoint
        """
        # Validate model path
        if model is None or model == 'None' or not model:
            error_msg = f"Invalid model path for training: {model}"
            print(f"[Iter {iter_idx}] Error: {error_msg}")
            raise ValueError(error_msg)
        # Save training data to file in ms-swift GRPO format
        # Format depends on role:
        # - Proposer: {messages: [...], response: ""}
        # - Solver: {messages: [...], response: "", reference_obj: float, sense: str, problem_id: str}
        # ORMs use these fields to compute rewards on-the-fly during training
        train_file = f"{self.config.output_dir}/iter_{iter_idx}_{role}_train.jsonl"
        

        # Select system prompt based on role
        if role == 'proposer':
            system_prompt = self.PROPOSER_SYSTEM_PROMPT
        else:
            system_prompt = self.SOLVER_SYSTEM_PROMPT

        # Select epochs based on role
        if role == "proposer":
            epochs = int(self.config.proposer_num_train_epochs or 0)
        else:
            epochs = int(self.config.solver_num_train_epochs or 0)
        if epochs <= 0:
            epochs = int(self.config.num_train_epochs or 1)

        grpo_data = []
        for ex in training_data:
            # Convert to ms-swift GRPO format with messages (including system prompt)
            grpo_ex = {
                'messages': [
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': ex['query']}
                ],
                'response': ex['response']  # Empty for online GRPO rollout generation
            }

            # Add fields needed by ORM for verification
            if role == 'solver':
                # Solver ORM needs reference objective, sense, and problem_id
                grpo_ex['reference_obj'] = ex.get('reference_obj', 0.0)
                grpo_ex['sense'] = ex.get('sense', 'min')
                grpo_ex['problem_id'] = ex.get('problem_id', '')
            # Note: No pre-computed 'reward' field - ORMs compute it on-the-fly
            grpo_data.append(grpo_ex)

        with open(train_file, 'w', encoding='utf-8') as f:
            for ex in grpo_data:
                f.write(json.dumps(ex, ensure_ascii=False) + '\n')
        
        print(f"[Iter {iter_idx}] Training {role} with {len(grpo_data)} examples using GRPO...", flush=True)
        print(f"  Training data saved to: {train_file}")
        
        # Print sample of first training example for debugging
        if grpo_data:
            print(f"\n  Sample training example (first):")
            sample = grpo_data[0]
            print(f"    Query length: {len(sample['messages'][0]['content'])} chars")
            print(f"    Response length: {len(sample.get('response', ''))} chars")
            if role == 'solver':
                print(f"    Reference obj: {sample.get('reference_obj', 'N/A')}")
                print(f"    Sense: {sample.get('sense', 'N/A')}")
            print()
        
        # Configure distributed training if multiple GPUs
        device_count = get_device_count()
        gpu_prefix = ''
        ds_config = ''
        
        # Check for SLURM multi-node environment
        nnodes = int(os.environ.get('SLURM_NNODES', '1'))
        total_devices = device_count * nnodes
        use_srun = False
        
        if nnodes > 1:
            print(f"[Iter {iter_idx}] Detected Slurm multi-node setup: {nnodes} nodes, {device_count} GPUs per node")
            use_srun = True
            
            if self.config.use_deepspeed:
                try:
                    import deepspeed  # noqa: F401
                    ds_config = '--deepspeed zero3 '
                except Exception:
                    ds_config = ''
        elif device_count > 1:
            gpu_prefix = f'NPROC_PER_NODE={device_count} '
            # Optionally enable DeepSpeed if available and requested
            if self.config.use_deepspeed:
                try:
                    import deepspeed  # noqa: F401
                    ds_config = '--deepspeed zero3 '
                except Exception as e:
                    print("  WARNING: DeepSpeed not available, falling back to multi-GPU without DeepSpeed")
                    print(f"           Reason: {e}")
                    ds_config = ''
            else:
                # Explicitly disabled by config
                ds_config = ''
        
        # GRPO training command following ms-swift documentation
        # Rewards are computed by ORM functions (not pre-computed in dataset)
        num_examples = len(training_data)

        # If the dataset is smaller than the number of distributed processes, many ranks
        # will receive 0 samples and the trainer may run 0 optimization steps.
        # In that case, reduce the number of processes (single-node fallback for multi-node jobs).
        if num_examples < total_devices:
            if nnodes > 1:
                print(
                    f"  WARNING: Dataset size ({num_examples}) < total processes ({total_devices}). "
                    f"Falling back to single-node training to avoid 0-step runs."
                )
                nnodes = 1
                use_srun = False
                total_devices = device_count
                ds_config = ''

            if device_count > num_examples:
                reduced = max(1, num_examples)
                print(
                    f"  WARNING: Dataset size ({num_examples}) < GPUs on node ({device_count}). "
                    f"Reducing NPROC_PER_NODE to {reduced}."
                )
                device_count = reduced
                total_devices = device_count
                gpu_prefix = f'NPROC_PER_NODE={device_count} ' if device_count > 1 else ''
                if device_count <= 1:
                    ds_config = ''
        
        # Dynamically adjust batch size and gradient accumulation for small datasets
        # CRITICAL: effective_batch_size must be <= num_examples, otherwise training won't run
        per_device_bs = self.config.per_device_train_batch_size
        ga = max(1, self.config.gradient_accumulation_steps)
        
        # Calculate effective batch size (using total devices across all nodes)
        effective_batch_size = per_device_bs * ga * total_devices
        
        # If effective batch size exceeds dataset size, reduce it
        if effective_batch_size > num_examples:
            print(f"  WARNING: Effective batch size ({effective_batch_size}) > dataset size ({num_examples})")
            print(f"           Adjusting batch parameters to enable training...")
            
            # Reduce batch size to 1 and gradient accumulation accordingly
            per_device_bs = 1
            ga = min(ga, max(1, num_examples // total_devices))
            effective_batch_size = per_device_bs * ga * total_devices
            
            print(f"           Adjusted: per_device_batch_size={per_device_bs}, gradient_accumulation={ga}")
            print(f"           New effective batch size: {effective_batch_size}")
        
        # Calculate max_steps from dataset size and epochs
        steps_per_epoch = max(1, num_examples*self.config.train_num_generations // effective_batch_size)
        max_steps = steps_per_epoch * epochs
        
        print(f"  Training steps: {max_steps} (dataset size: {num_examples}, steps_per_epoch: {steps_per_epoch}, effective_batch_size: {effective_batch_size})")
        if device_count > 1 and not ds_config and not use_srun:
            print("  Note: Running multi-GPU without DeepSpeed (DDP launch via NPROC_PER_NODE)")
        
        # Ensure generation_batch_size is divisible by num_generations to satisfy GRPO constraints
        generation_batch_size = per_device_bs * ga * total_devices
        desired_num_generations = self.config.train_num_generations
        used_num_generations = desired_num_generations
        if generation_batch_size % desired_num_generations != 0:
            # Find the largest divisor of generation_batch_size not exceeding desired_num_generations
            for d in range(min(desired_num_generations, generation_batch_size), 0, -1):
                if generation_batch_size % d == 0:
                    used_num_generations = d
                    break
            if used_num_generations != desired_num_generations:
                print(
                    f"  WARNING: generation_batch_size ({generation_batch_size}) not divisible by num_generations ({desired_num_generations}). "
                    f"Adjusting num_generations to {used_num_generations}."
                )

        # GRPO advantages need at least 2 completions per prompt. When the
        # dataset is so small the auto-adjust drops to 1 generation, GRPO
        # rejects the run anyway. Skip cleanly in that case.
        if used_num_generations < 2 or num_examples < 2:
            print(
                f"  WARNING: dataset_size={num_examples}, used_num_generations={used_num_generations}. "
                f"GRPO needs >=2 generations per prompt and >=2 prompts. Skipping {role} training this iteration."
            )
            return model
        
        # Determine which reward function to use based on role
        if role == 'solver':
            reward_func = 'solver_orm'
        else:
            reward_func = 'proposer_orm'


        # Control completion logging: enable for solver role to capture generations
        log_completions_flag = 'true' if role == 'solver' else 'false'
        # Path to custom reward functions plugin
        plugin_path = Path(__file__).parent / 'grpo_plugin.py'
        
        # Derive conservative save/log steps that do not exceed max_steps and are at least 1
        cfg_save_steps = int(getattr(self.config, "checkpoint_save_steps", 0) or 0)
        save_steps = max(1, min(max_steps, cfg_save_steps)) if cfg_save_steps > 0 else max(1, max_steps)
        logging_steps = max(1, min(max_steps, max(1, max_steps // 4)))

        self.clear_model_cache()  # Clear cache before training

        # Select role-specific learning rate
        if role == "proposer":
            lr = self.config.proposer_learning_rate
            beta = self.config.proposer_grpo_beta
        elif role == "solver":
            lr = self.config.solver_learning_rate
            beta = self.config.solver_grpo_beta
        else:
            raise ValueError(f"Unknown role: {role}")
        print(f"  [KL anchor] role={role} beta={beta} lr={lr}", flush=True)

        # Helper to construct swift args
        swift_args = (
            f'--rlhf_type grpo '
            f'--model_type {self.config.model_type} '
            f'--template {self.config.template_type} '
            f'--use_hf {"true" if self.config.use_hf else "false"} '
            f'--model {shlex.quote(str(model))} '
            f'--dataset {shlex.quote(str(train_file))} '
            f'--tuner_type full '
            f'--loss_type dapo '
            f'--epsilon_high 0.28 '
            f'--dynamic_sample true '
            f'--max_resample_times 3 '
            f'--external_plugins {shlex.quote(str(plugin_path))} '  # Path to custom ORMs
            f'--reward_funcs {reward_func} '
            # vLLM-accelerated GRPO rollouts (colocate w/ training GPUs).
            # 10-15x faster generation than HF transformers default.
            # gpu_memory_utilization 0.4 keeps headroom for Zero-3 params /
            # optimizer states / activations; sleep_level 1 releases vLLM KV
            # cache during backward to avoid OOM peaks.
            f'--use_vllm true '
            f'--vllm_mode colocate '
            f'--vllm_gpu_memory_utilization 0.4 '
            f'--sleep_level 1 '
            f'--max_length {self.config.train_max_length} '
            f'--max_completion_length {self.config.train_max_completion_length} '
            f'--max_steps {max_steps} '
            f'--num_train_epochs {epochs} '
            f'--learning_rate {lr} '
            f'--lr_scheduler_type {self.config.lr_scheduler_type} '
            f'--warmup_ratio {self.config.warmup_ratio} '
            f'--per_device_train_batch_size {per_device_bs} '  # Use adjusted batch size
            f'--gradient_accumulation_steps {ga} '  # Use adjusted gradient accumulation
            f'--num_generations {used_num_generations} '  # Adjusted to fit generation batch size
            f'--temperature {self.config.temperature} '
            f'--top_p {self.config.top_p} '
            f'--beta {beta} '  # KL penalty coefficient (role-specific)
            f'--gradient_checkpointing {str(self.config.enable_gradient_checkpointing).lower()} '
            f'--save_strategy steps '
            f'--save_steps {save_steps} '
            f'--save_total_limit 1 '
            f'--save_only_model true '
            f'--logging_steps {logging_steps} '
            f'--logging_first_step false '
            f'--output_dir {shlex.quote(f"{self.config.output_dir}/iter_{iter_idx}_{role}")} '
            f'--torch_dtype bfloat16 '
            f'{ds_config} '
            f'--log_completions {log_completions_flag} '
            f'--report_to none '
        )

        if use_srun:
            # Multi-node training command via srun
            master_addr = os.environ.get('MASTER_ADDR', '127.0.0.1')
            master_port = os.environ.get('MASTER_PORT', '29500')
            job_id = os.environ.get('SLURM_JOB_ID', '0')
            
            # Command to run on each node
            # We export necessary env vars for torch.distributed / swift
            # $SLURM_NODEID stays unexpanded inside the quoted command and is evaluated on each node
            dist_env = (
                 f"export NPROC_PER_NODE={device_count}; "
                 f"export NNODES={nnodes}; "
                 f"export NODE_RANK=$SLURM_NODEID; "
                 f"export MASTER_ADDR={master_addr}; "
                 f"export MASTER_PORT={master_port}; "    
            )
            
            node_cmd = f'{dist_env} {self.config.conda_prefix} {self._swift_module_cmd("rlhf")} {swift_args}'
            
            train_cmd = (
                f'srun --jobid={job_id} '
                f'--nodes={nnodes} '
                f'--ntasks={nnodes} '
                f'--ntasks-per-node=1 '
                f'bash -c {shlex.quote(node_cmd)}'
            )
        else:
            # Single-node command
            train_cmd = f'{self.config.conda_prefix} {gpu_prefix} {self._swift_module_cmd("rlhf")} {swift_args}'
        
        # Execute training with filtered output
        log_file = f'{self.config.log_dir}/train_iter_{iter_idx}_{role}.log'
        
        import datetime
        start_time = datetime.datetime.now()
        print(f"\n{'='*80}")
        print(f"[Iter {iter_idx}] Starting GRPO training for {role} at {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*80}")
        print(f"  Model: {model}")
        print(f"  Training examples: {len(training_data)}")
        print(f"  Log file: {log_file}")
        if role == 'solver':
            print(f"  Log completions: enabled (solver role)")
        print(f"\n  Training in progress (logs are filtered for readability)...")
        print(f"  {'-'*80}\n")
        
        # Set environment variables to reduce verbose logging
        training_env = os.environ.copy()
        training_env['TRANSFORMERS_VERBOSITY'] = 'error'  # Suppress transformers logs
        training_env['TOKENIZERS_PARALLELISM'] = 'false'  # Avoid tokenizer warnings
        training_env['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logs
        # Reduce allocator fragmentation (helps with large KV caches)
        training_env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

        # Ensure a writable temp directory (some HPC environments may not provide /tmp).
        tmp_dir = Path(self.config.output_dir) / "tmp" / f"iter_{iter_idx}_{role}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        training_env.setdefault('TMPDIR', str(tmp_dir))
        training_env.setdefault('TMP', str(tmp_dir))
        training_env.setdefault('TEMP', str(tmp_dir))
        # Pass ORM log file path to the plugin for detailed verification feedback
        training_env['ORM_LOG_FILE'] = f"{self.config.log_dir}/iter_{iter_idx}_{role}_orm.log"
        if role == 'solver':
            print(f"  ORM log file: {training_env['ORM_LOG_FILE']}")
        
        # Save full output to log file, but filter console output to show only important lines
        # Show: training progress, loss, rewards, errors, checkpoints, and key messages
        filter_pattern = r'(Train:|loss=|reward|Error|Traceback|Exception|checkpoint|saved|Generating|samples|it/s|global_step)'
        
        # Use tee to save full output to file, grep to filter console output
        # Suppress benign gradient checkpointing warnings from GRPO generation phase
        filtered_cmd = (
            "set -o pipefail; "
            f'PYTHONWARNINGS="ignore::UserWarning" {train_cmd} 2>&1 | '
            f'tee {shlex.quote(log_file)} | '
            f'grep -E --line-buffered "{filter_pattern}"; '
            "exit ${PIPESTATUS[0]}"
        )
        
        handler = subprocess.Popen(
            filtered_cmd,
            shell=True,
            env=training_env,
            executable='/bin/bash'
        )
        return_code = handler.wait()
        
        end_time = datetime.datetime.now()
        duration = (end_time - start_time).total_seconds()
        print(f"\n  {'-'*80}")
        print(f"[Iter {iter_idx}] Training process completed with return code: {return_code}")
        print(f"  Duration: {duration/60:.1f} minutes ({duration:.0f} seconds)")
        print(f"  Ended at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*80}\n")
        
        # A non-zero exit code is fatal unless the log proves that training finished and the
        # final checkpoint was saved. With vLLM colocate + sleep mode, ms-swift can crash while
        # the interpreter shuts down (SIGSEGV/SIGABRT in the CUDA allocator) after a complete run.
        if return_code != 0:
            ckpt = self._completed_checkpoint_from_log(log_file, start_time.timestamp(), max_steps)
            if ckpt is None:
                raise RuntimeError(
                    f"[Iter {iter_idx}] GRPO training ({role}) failed with return code {return_code}. "
                    f"See {log_file}"
                )
            print(
                f"[Iter {iter_idx}] Warning: training process exited with code {return_code} during shutdown, "
                f"but all {max_steps} steps finished and the checkpoint is complete: {ckpt}",
                flush=True,
            )
            return ckpt

        # Exit code 0 but error-looking lines at the end of the log: warn only.
        error_keywords = ['Traceback', 'Exception', 'Error:']
        if os.path.exists(log_file):
            # Check the last 50 lines of the log for error markers.
            try:
                with open(log_file, 'r', encoding='utf-8') as f:
                    log_lines = f.readlines()
                    last_lines = log_lines[-50:] if len(log_lines) > 50 else log_lines
                    for line in last_lines:
                        if any(keyword in line for keyword in error_keywords):
                            print(f"[Iter {iter_idx}] Warning: Found error keywords in training log: {log_file}")
                            break
            except Exception as e:
                print(f"[Iter {iter_idx}] Warning: Could not check log file: {e}")
        
        # Find the checkpoint
        print(f"[Iter {iter_idx}] Locating checkpoint...")
        ckpt = None
        
        # Method 1: Parse log file for checkpoint path
        if os.path.exists(log_file):
            with open(log_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if 'last_model_checkpoint: ' in line:
                        ckpt = line.split('last_model_checkpoint: ')[1].strip().strip('"').strip("'").rstrip(',')
                        print(f"  Found checkpoint in log: {ckpt}")
                        break

        # Treat string sentinels as missing checkpoints
        if ckpt in ('', 'None', 'null', 'Null'):
            ckpt = None

        # Validate that the logged checkpoint path exists on disk.
        if ckpt is not None and not Path(ckpt).is_dir():
            print(f"  Warning: Checkpoint from log does not exist on disk: {ckpt}")
            ckpt = None
        
        # Method 2: Fallback - look for checkpoint directory
        if ckpt is None:
            output_dir = f"{self.config.output_dir}/iter_{iter_idx}_{role}"
            print(f"  Searching for checkpoints in: {output_dir}")
            ckpt = self._find_latest_checkpoint(output_dir, min_mtime=start_time.timestamp())
            if ckpt:
                print(f"  Found checkpoint directory: {ckpt}")
            else:
                print(f"  No checkpoint directories found")
        
        if ckpt is None:
            raise RuntimeError(
                f"[Iter {iter_idx}] GRPO training ({role}) exited cleanly but saved no checkpoint. "
                f"See {log_file}"
            )
        
        print(f"[Iter {iter_idx}] ✓ Training {role} completed successfully!")
        print(f"  Checkpoint: {ckpt}\n", flush=True)

        return ckpt

    def evaluate_benchmark(self, model: str, iter_idx: int, step_suffix: str = "") -> Dict[str, Any]:
        """Evaluate a Solver checkpoint on the benchmark datasets with vLLM."""
        return self._evaluate_benchmark_vllm(model, iter_idx, step_suffix)

    def _evaluate_benchmark_vllm(self, model: str, iter_idx: int, step_suffix: str = "") -> Dict[str, Any]:
        """
        vLLM-accelerated benchmark evaluation with batch generation and parallel verification.

        Key optimizations:
        1. Batch all prompts into single vLLM.generate() call
        2. Parallel verification using ProcessPoolExecutor
        """
        import gc
        import torch
        import torch.distributed as dist

        # Clean up distributed state before initializing vLLM (as in generate_problems_vllm_batch).
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        gc.collect()
        torch.cuda.empty_cache()

        # Configure environment for vLLM in HPC environment BEFORE importing vllm
        os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
        os.environ['RAY_DEDUP_LOGS'] = '0'
        os.environ['NCCL_DEBUG'] = 'VERSION'
        os.environ['VLLM_HOST_IP'] = '127.0.0.1'
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ.setdefault('MASTER_PORT', '29500')

        # Clear MPI/PMI variables before initializing vLLM
        mpi_vars = [
            'SLURM_MPI_TYPE', 'PMI_RANK', 'PMI_SIZE', 'PMI_FD', 'PMI_ID', 'PMI_JOBID',
            'PMIX_RANK', 'PMIX_SIZE', 'PMIX_ID', 'PMIX_SERVER_URI2', 'PMIX_VERSION',
            'OMPI_COMM_WORLD_SIZE', 'OMPI_COMM_WORLD_RANK', 'OMPI_MCA_pml', 'OMPI_MCA_btl'
        ]
        for var in mpi_vars:
            os.environ.pop(var, None)

        # Check GPU availability
        tp_size = int(self.config.benchmark_eval_vllm_tensor_parallel)
        cuda_devices = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if cuda_devices:
            num_gpus = len(cuda_devices.split(','))
            if tp_size > num_gpus:
                print(f"[Iter {iter_idx}] Warning: tensor_parallel_size={tp_size} > available GPUs={num_gpus}", flush=True)
                print(f"[Iter {iter_idx}] Reducing tensor_parallel_size to {num_gpus}", flush=True)
                tp_size = num_gpus
        else:
            # Try to detect GPUs
            try:
                import torch
                num_gpus = torch.cuda.device_count()
                if num_gpus > 0 and tp_size > num_gpus:
                    print(f"[Iter {iter_idx}] Warning: tensor_parallel_size={tp_size} > available GPUs={num_gpus}", flush=True)
                    tp_size = num_gpus
            except Exception:
                pass

        from vllm_generator import VLLMGenerator, VLLMConfig
        from concurrent.futures import ProcessPoolExecutor, as_completed

        repo_root = Path(__file__).resolve().parent.parent
        datasets_raw = self.config.benchmark_eval_datasets
        if isinstance(datasets_raw, str):
            datasets = [datasets_raw]
        else:
            datasets = list(datasets_raw or [])
        datasets = [d.strip() for d in datasets if str(d).strip()]
        if not datasets:
            print(f"[Iter {iter_idx}] Benchmark eval skipped: no datasets configured", flush=True)
            return {"ER": 0.0, "AR": 0.0, "total_problems": 0, "successful": 0, "correct": 0}

        data_dir = Path(getattr(self.config, "benchmark_eval_data_dir", "eval/data/testset"))
        if not data_dir.is_absolute():
            data_dir = repo_root / data_dir

        max_problems = getattr(self.config, "benchmark_eval_max_problems", None)
        timeout_s = int(getattr(self.config, "benchmark_eval_timeout_s", 60))
        rtol = float(self.config.benchmark_eval_rtol)
        atol = float(self.config.benchmark_eval_atol)
        save_code = bool(getattr(self.config, "benchmark_eval_save_generated_code", True))

        out_dir = Path(getattr(self.config, "benchmark_eval_output_dir", "eval/results"))
        if not out_dir.is_absolute():
            out_dir = repo_root / out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        eval_temp = float(getattr(self.config, "benchmark_eval_temperature", 0.1))
        eval_top_p = float(getattr(self.config, "benchmark_eval_top_p", 0.95))
        eval_max_new_tokens = int(getattr(self.config, "benchmark_eval_max_new_tokens", self.config.max_new_tokens))

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        solver_name = (self.config.solver or "solver").strip().lower()

        # Verification config
        use_parallel = getattr(self.config, "benchmark_eval_parallel_verify", True)
        num_workers = int(self.config.benchmark_eval_verify_workers)

        print(f"\n[Iter {iter_idx}] === vLLM-Accelerated Benchmark Evaluation ===", flush=True)
        print(f"[Iter {iter_idx}] Model: {model}", flush=True)
        print(f"[Iter {iter_idx}] Datasets: {datasets}", flush=True)

        base_gpu_util = float(getattr(self.config, "benchmark_eval_vllm_gpu_memory_util", 0.5))
        max_model_len = max(8192, eval_max_new_tokens + 1024)

        suffix = f"_iter{iter_idx}" if iter_idx >= 0 else ""
        if step_suffix:
            suffix += f"_{step_suffix}"
        json_path = out_dir / f"benchmark_{solver_name}_vllm{suffix}_{timestamp}.json"
        csv_path = out_dir / f"benchmark_{solver_name}_vllm{suffix}_{timestamp}.csv"

        per_dataset: Dict[str, Dict[str, Any]] = {}
        all_problem_results: Dict[str, Any] = {}
        total_gen_time = 0.0
        total_verify_time = 0.0

        # --- Per-dataset loop: each dataset gets its own vLLM instance ---
        for ds_name_raw in datasets:
            ds_name, ds_path = _resolve_benchmark_dataset(data_dir, str(ds_name_raw))
            if not ds_path.exists():
                print(f"[Iter {iter_idx}]   Warning: Dataset not found: {ds_path}", flush=True)
                continue

            # Phase 1: Collect problems for this dataset
            problems = []
            all_rows = _load_benchmark_dataset(ds_path)
            for line_num, row in enumerate(all_rows, 1):
                if max_problems and (line_num > max_problems):
                    break
                try:
                    question = row.get("en_question") or row.get("question", "")
                    expected_raw = row.get("en_answer")
                    if expected_raw is None:
                        expected_raw = row.get("answer")
                    try:
                        expected = float(expected_raw) if expected_raw is not None else None
                    except (ValueError, TypeError):
                        expected = None
                    prompt = build_solver_query(question, solver=self.config.solver)
                    problems.append({
                        "dataset": ds_name,
                        "index": row.get("index") or row.get("id") or line_num,
                        "prompt": prompt,
                        "expected": expected,
                        "question": question,
                    })
                except Exception as e:
                    print(f"[Iter {iter_idx}]   [{ds_name}] Warning: Failed to parse entry {line_num}: {e}", flush=True)
                    continue

            if not problems:
                print(f"[Iter {iter_idx}]   [{ds_name}] No problems loaded, skipping.", flush=True)
                continue

            print(f"\n[Iter {iter_idx}] --- Dataset: {ds_name} ({len(problems)} problems) ---", flush=True)

            # Phase 2: vLLM batch generation for this dataset
            print(f"[Iter {iter_idx}]   [{ds_name}] Running vLLM generation (tensor_parallel={tp_size})...", flush=True)
            outputs = []
            gen_time = 0.0
            attempt_settings = [
                (tp_size, base_gpu_util),
                (min(tp_size, 1), min(base_gpu_util, 0.4)),
                (1, min(base_gpu_util, 0.3)),
            ]
            dedup_attempt_settings = []
            for tp_attempt, util_attempt in attempt_settings:
                key = (max(1, int(tp_attempt)), round(float(util_attempt), 3))
                if key not in dedup_attempt_settings:
                    dedup_attempt_settings.append(key)

            last_vllm_error: Optional[Exception] = None
            for attempt_idx, (tp_attempt, util_attempt) in enumerate(dedup_attempt_settings, 1):
                vllm_gen = None
                try:
                    print(
                        f"[Iter {iter_idx}]   [{ds_name}] vLLM attempt {attempt_idx}/{len(dedup_attempt_settings)} "
                        f"(tp={tp_attempt}, gpu_memory_utilization={util_attempt})...",
                        flush=True,
                    )
                    self.clear_model_cache()
                    total_gib = _get_min_visible_gpu_total_gib()
                    target_free_gib = max(8.0, total_gib * util_attempt)
                    _wait_for_available_gpu_memory(
                        min_free_gib=target_free_gib,
                        timeout_sec=180,
                        poll_interval_sec=5,
                        label=f"[Benchmark {ds_name} startup]",
                    )
                    vllm_config = VLLMConfig(
                        tensor_parallel_size=tp_attempt,
                        max_model_len=max_model_len,
                        gpu_memory_utilization=util_attempt,
                        enforce_eager=True,
                    )
                    vllm_gen = VLLMGenerator(model, vllm_config)
                    prompts = [p["prompt"] for p in problems]
                    gen_start = time.time()
                    _no_sys = getattr(self.config, "benchmark_eval_no_system_prompt", False)
                    outputs = vllm_gen.generate_batch(
                        prompts=prompts,
                        num_samples_per_prompt=1,
                        temperature=eval_temp,
                        top_p=eval_top_p,
                        max_tokens=eval_max_new_tokens,
                        stop_sequences=[],
                        system_prompt=None if _no_sys else self.SOLVER_SYSTEM_PROMPT,
                    )
                    gen_time = time.time() - gen_start
                    print(f"[Iter {iter_idx}]   [{ds_name}] Generated {len(outputs)} completions in {gen_time:.1f}s", flush=True)

                    # Post-process: keep only the first <answer> block.
                    for item in outputs:
                        item["completion"] = normalize_to_answer_block(item.get("completion", ""))
                    last_vllm_error = None
                    break
                except Exception as e:
                    last_vllm_error = e
                    print(
                        f"[Iter {iter_idx}]   [{ds_name}] vLLM attempt {attempt_idx} failed: {e}",
                        flush=True,
                    )
                finally:
                    if vllm_gen is not None:
                        vllm_gen.unload()
                        del vllm_gen
                    gc.collect()
                    torch.cuda.empty_cache()

            if last_vllm_error is not None:
                raise last_vllm_error

            total_gen_time += gen_time

            # Phase 3: Verification
            print(f"[Iter {iter_idx}]   [{ds_name}] Verifying outputs ({num_workers} workers, parallel={use_parallel})...", flush=True)
            verify_args = [
                (output.get("completion", ""), problem["expected"], rtol, atol, timeout_s)
                for output, problem in zip(outputs, problems)
            ]
            verify_start = time.time()
            if use_parallel and len(verify_args) > 10:
                results = [None] * len(verify_args)
                with ProcessPoolExecutor(max_workers=num_workers) as executor:
                    futures = {executor.submit(_verify_solver_output_worker, args): idx
                               for idx, args in enumerate(verify_args)}
                    for future in as_completed(futures):
                        idx = futures[future]
                        try:
                            results[idx] = future.result()
                        except Exception as e:
                            results[idx] = {"success": False, "is_correct": False, "computed_value": None, "error": str(e)}
            else:
                results = []
                for args in verify_args:
                    try:
                        results.append(_verify_solver_output_worker(args))
                    except Exception as e:
                        results.append({"success": False, "is_correct": False, "computed_value": None, "error": str(e)})

            verify_time = time.time() - verify_start
            total_verify_time += verify_time

            # Phase 4: Per-dataset metrics
            ds_total = len(problems)
            ds_successful = sum(1 for r in results if r.get("success", False))
            ds_correct = sum(1 for r in results if r.get("is_correct", False))
            ds_er = ds_successful / ds_total if ds_total > 0 else 0.0
            ds_ar = ds_correct / ds_total if ds_total > 0 else 0.0

            per_dataset[ds_name] = {
                "ER": ds_er,
                "AR": ds_ar,
                "total_problems": ds_total,
                "successful_problems": ds_successful,
                "correct_problems": ds_correct,
                "gen_time_s": gen_time,
                "verify_time_s": verify_time,
            }

            print(
                f"[Iter {iter_idx}]   [{ds_name}] ER={ds_er:.3f} AR={ds_ar:.3f} "
                f"(total={ds_total}, success={ds_successful}, correct={ds_correct}) "
                f"| gen={gen_time:.1f}s, verify={verify_time:.1f}s",
                flush=True,
            )

            # Accumulate per-problem results
            for problem, result, output in zip(problems, results, outputs):
                prob_idx = problem["index"]
                key = f"{ds_name}_{prob_idx}"
                entry = {
                    "dataset": ds_name,
                    "index": prob_idx,
                    "question": problem["question"][:200] + "..." if len(problem["question"]) > 200 else problem["question"],
                    "expected": problem["expected"],
                    "computed": result.get("computed_value"),
                    "success": result.get("success", False),
                    "correct": result.get("is_correct", False),
                    "error": result.get("error"),
                }
                if save_code:
                    entry["generated_code"] = output.get("completion", "")[:2000]
                all_problem_results[key] = entry

        # --- Aggregate across datasets ---
        if not per_dataset:
            print(f"[Iter {iter_idx}] No datasets evaluated.", flush=True)
            return {"ER": 0.0, "AR": 0.0, "total_problems": 0, "successful": 0, "correct": 0, "per_dataset": {}}

        # Macro-average ER/AR across datasets (each dataset weighted equally)
        avg_er = sum(m["ER"] for m in per_dataset.values()) / len(per_dataset)
        avg_ar = sum(m["AR"] for m in per_dataset.values()) / len(per_dataset)
        total = sum(m["total_problems"] for m in per_dataset.values())
        successful = sum(m["successful_problems"] for m in per_dataset.values())
        correct = sum(m["correct_problems"] for m in per_dataset.values())

        # Save combined results
        summary = {
            "solver": solver_name,
            "model": model,
            "iter_idx": iter_idx,
            "step_suffix": step_suffix,
            "timestamp": timestamp,
            "overall": {
                "avg_ER": avg_er, "avg_AR": avg_ar,
                "total": total, "successful": successful, "correct": correct,
            },
            "per_dataset": per_dataset,
            "config": {
                "datasets": datasets,
                "max_problems": max_problems,
                "timeout_s": timeout_s,
                "rtol": rtol,
                "atol": atol,
                "temperature": eval_temp,
                "top_p": eval_top_p,
                "max_new_tokens": eval_max_new_tokens,
                "use_vllm": True,
                "parallel_verify": use_parallel,
                "verify_workers": num_workers,
            },
            "timing": {
                "total_generation_time_s": total_gen_time,
                "total_verification_time_s": total_verify_time,
            },
            "problems": all_problem_results,
        }

        with open(json_path, "w", encoding="utf-8") as jf:
            json.dump(summary, jf, indent=2, ensure_ascii=False)

        with open(csv_path, "w", encoding="utf-8") as cf:
            cf.write("solver,dataset,er,ar,total_problems,successful,correct,iter_idx,model,use_vllm\n")
            cf.write(
                f"{solver_name},__overall__,{avg_er:.6f},{avg_ar:.6f},"
                f"{total},{successful},{correct},{iter_idx},{model},True\n"
            )
            for ds_name, m in per_dataset.items():
                cf.write(
                    f"{solver_name},{ds_name},{m.get('ER',0.0):.6f},{m.get('AR',0.0):.6f},"
                    f"{m.get('total_problems',0)},{m.get('successful_problems',0)},{m.get('correct_problems',0)},"
                    f"{iter_idx},{model},True\n"
                )

        print(f"\n[Iter {iter_idx}] === Benchmark Eval Summary ===", flush=True)
        for ds_name, m in per_dataset.items():
            print(
                f"[Iter {iter_idx}]   {ds_name}: ER={m['ER']:.3f} AR={m['AR']:.3f} "
                f"(total={m['total_problems']}, success={m['successful_problems']}, correct={m['correct_problems']})",
                flush=True,
            )
        print(
            f"[Iter {iter_idx}]   [Average] ER={avg_er:.3f} AR={avg_ar:.3f} "
            f"(total={total}, success={successful}, correct={correct})",
            flush=True,
        )
        print(f"[Iter {iter_idx}]   Total gen={total_gen_time:.1f}s, verify={total_verify_time:.1f}s", flush=True)
        print(f"[Iter {iter_idx}] Results saved: {json_path}", flush=True)

        return {
            "ER": avg_er, "AR": avg_ar,
            "total_problems": total, "successful": successful, "correct": correct,
            "per_dataset": per_dataset,
        }

    def clear_model_cache(self):
        """Release cached GPU memory between generation, training and evaluation phases."""
        import gc
        import torch
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"    Warning: Could not free GPU memory: {e}")

    def _restore_adaptive_targets(self, start_iter: int) -> None:
        """Reload the Proposer's adaptive structural targets saved before `start_iter`."""
        for k in range(start_iter - 1, -1, -1):
            path = Path(self.config.log_dir) / f"adaptive_targets_iter_{k}.json"
            if not path.exists():
                continue
            with open(path, 'r', encoding='utf-8') as f:
                targets = json.load(f).get("new_targets") or {}
            if all(key in targets for key in ("vars", "cons", "density")):
                from grpo_plugin import restore_adaptive_targets
                restore_adaptive_targets(targets["vars"], targets["cons"], targets["density"])
                print(f"[resume] Adaptive targets restored from {path}", flush=True)
                return
        print("[resume] No saved adaptive targets found; using the initial targets.", flush=True)

    def run(self):
        """Main self-play training loop."""
        print("="*80)
        print("Starting Self-Play GRPO Training for Optimization Tasks")
        print("="*80)
        print(f"Base model: {self.config.base_model}")
        print(f"Iterations: {self.config.num_iterations}")
        print(f"Samples per iteration: {self.config.samples_per_iteration}")
        print("="*80)

        # Reclaim disk space from previous runs early (checkpoint directories are huge)
        self._cleanup_old_checkpoints(keep_paths=[self.current_model])

        start_iter = max(0, int(getattr(self.config, "start_iteration", 0)))
        resume_active = bool(getattr(self, "_resumed_from_checkpoint", False))
        resume_phase = getattr(self, "_resume_phase", None)
        if start_iter:
            print(f"[resume] start_iteration={start_iter} (skipping earlier iterations)", flush=True)
            self._restore_adaptive_targets(start_iter)
        
        for iter_idx in range(start_iter, self.config.num_iterations):
            iter_start_time = time.time()
            print(f"\n{'='*80}")
            print(f"ITERATION {iter_idx + 1}/{self.config.num_iterations}")
            print(f"{'='*80}\n")

            prev_model = self.current_model  # Track previous model for cleanup
            resume_after_proposer = (
                resume_active
                and iter_idx == start_iter
                and resume_phase == "solver"
                and self._is_checkpoint_dir(self.current_model)
            )

            # ============================================================================
            # RESUME AFTER PROPOSER CHECKPOINT: skip proposer retraining and continue
            # ============================================================================
            if resume_after_proposer:
                print(
                    f"\n[Iter {iter_idx}] [RESUME] Reusing proposer checkpoint and continuing with generation/solver...",
                    flush=True,
                )
                proposer_ckpt = self.current_model

            # ============================================================================
            # Stage 1: train the Proposer
            # ============================================================================
            else:
                # Empty responses: GRPO samples completions and ProposerORM scores them online.
                print(f"[Iter {iter_idx}] Step 1: Training proposer GRPO (online structural rewards)...", flush=True)

                num_proposer_examples = max(1, int(getattr(self.config, "samples_per_iteration", 64) or 64))
                proposer_training_data = []

                # Generate diverse training examples: each with different sampled references from buffer
                if not self._reference_buffer:
                    # Empty buffer (first iteration): seed Proposer prompt with K = 0 references
                    proposer_query = load_seed_proposer_prompt(solver=self.config.solver)
                    proposer_training_data = [{"query": proposer_query, "response": ""} for _ in range(num_proposer_examples)]
                else:
                    # Sample different references for each training example to maximize diversity
                    proposer_base_prompt = load_proposer_prompt(solver=self.config.solver)
                    for _ in range(num_proposer_examples):
                        model_refs, story_refs = self._sample_references(self.config.num_references)
                        proposer_query = proposer_base_prompt.replace(
                            "{Model_REFERENCES_FROM_BUFFER}", model_refs
                        ).replace(
                            "{STORY_REFERENCES_FROM_BUFFER}", story_refs
                        )
                        proposer_training_data.append({"query": proposer_query, "response": ""})

                # Make room before proposer training
                self._cleanup_old_checkpoints(keep_paths=[self.current_model])

                proposer_ckpt = self.train_with_grpo(
                    self.current_model,
                    proposer_training_data,
                    iter_idx,
                    role="proposer",
                )

                # Clear model cache before loading new checkpoint
                self.clear_model_cache()

                # Update current model to proposer checkpoint
                self._register_checkpoint(prev_model)
                self.current_model = proposer_ckpt
                self._register_checkpoint(self.current_model)
                self._cleanup_old_checkpoints(keep_paths=[self.current_model, prev_model])

            self.clear_model_cache()

            # Stage 2: generate candidate problems with vLLM
            print(f"[Iter {iter_idx}] Step 2: Generating valid problems with proposer...", flush=True)
            valid_problems = self.generate_problems_vllm_batch(
                self.current_model,
                iter_idx,
                self.config.samples_per_iteration,
                update_reference_buffer=False,  # buffer is updated after pre-scoring
            )
            if not valid_problems:
                print(f"[Iter {iter_idx}] No valid problems generated. Skipping to next iteration.")
                continue

            output_file = f"sample_output/iter_{iter_idx}_valid_problems.jsonl"
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            with open(output_file, 'w', encoding='utf-8') as f:
                for p in valid_problems:
                    f.write(json.dumps(p, ensure_ascii=False) + '\n')

            # Pre-score with H Solver rollouts, update adaptive targets, then update the buffer (Stage 3)
            print(f"[Iter {iter_idx}] Step 3: Scoring and updating reference buffer...", flush=True)
            scored_problems = self._score_valid_problems_vllm(
                valid_problems,
                solver_model_path=self.current_model,
                iter_idx=iter_idx,
                num_rollouts=self.config.pre_score_num_rollouts,
            )
            from grpo_plugin import update_adaptive_targets
            from paper_curriculum import structural_counts
            for problem in scored_problems:
                problem.update(structural_counts(problem.get('parsed', {})))
            adaptive_diag = update_adaptive_targets(scored_problems)
            with open(f"{self.config.log_dir}/adaptive_targets_iter_{iter_idx}.json", 'w') as f:
                json.dump(adaptive_diag, f, indent=2)
            selected_problems = self._select_for_buffer(scored_problems)
            self._update_reference_buffer(selected_problems, iter_idx=iter_idx)

            # Step 4: Train solver with GRPO (skip if checkpoint exists)

            solver_output_dir = f"{self.config.output_dir}/iter_{iter_idx}_solver"
            existing_solver_ckpt = self._find_latest_checkpoint(solver_output_dir)

            if existing_solver_ckpt and os.path.exists(existing_solver_ckpt):
                print(f"[Iter {iter_idx}] Step 4: ✓ Solver checkpoint already exists: {existing_solver_ckpt}", flush=True)
                print(f"[Iter {iter_idx}]   Skipping solver training (resuming from existing checkpoint)", flush=True)
                self.current_model = existing_solver_ckpt
                self._register_checkpoint(self.current_model)
            else:
                # Sample solver training prompts with difficulty weights from new problems and the buffer.
                solver_source_problems = self._sample_solver_training_problems(
                    new_problems=valid_problems,
                    target_count=self.config.solver_samples_per_iteration,
                )
                print(f"[Iter {iter_idx}] Step 4: Training solver with GRPO ({len(solver_source_problems)} problems)...", flush=True)

                # Prepare solver training data (empty responses - GRPO will generate them)
                solver_training_data = []
                for problem in solver_source_problems:
                    if not problem.get('valid'):
                        continue
                    description = (problem.get('parsed', {}).get('description', '')
                                   or problem.get('description', ''))
                    if not description:
                        continue
                    query = build_solver_query(description, solver=self.config.solver)
                    solver_training_data.append({
                        'query': query,
                        'response': '',  # GRPO generates responses during training
                        'reference_obj': problem.get('objective_value', 0.0),
                        'sense': problem.get('sense', 'min'),
                        'problem_id': problem.get('problem_id', ''),
                    })

                if solver_training_data:
                    self._cleanup_old_checkpoints(keep_paths=[self.current_model])
                    prev_solver_model = self.current_model
                    solver_ckpt = self.train_with_grpo(
                        self.current_model,
                        solver_training_data,
                        iter_idx,
                        role="solver",
                    )
                    self.clear_model_cache()
                    self._register_checkpoint(prev_solver_model)
                    self.current_model = solver_ckpt
                    self._register_checkpoint(self.current_model)
                    self._cleanup_old_checkpoints(keep_paths=[self.current_model, prev_solver_model])

                    # --- Annotate buffer with solve rates from ORM log ---
                    solver_orm_log = f"{self.config.log_dir}/iter_{iter_idx}_solver_orm.log"
                    if os.path.exists(solver_orm_log):
                        self._annotate_buffer_from_orm_log(solver_orm_log, iter_idx)

                # --- Evict low-value/unsolvable entries (always runs, even if training was skipped) ---
                max_size = getattr(self.config, 'reference_buffer_max_size', 512)
                self._evict_buffer_entries(max_size)

            # Benchmark evaluation after Solver training.
            if getattr(self.config, "enable_benchmark_eval", True):
                print(f"[Iter {iter_idx}] Running benchmark eval AFTER SOLVER GRPO...", flush=True)
                eval_result = self.evaluate_benchmark(self.current_model, iter_idx, step_suffix="post_solver")
                ar = eval_result.get("AR", 0.0) if eval_result else 0.0
                if ar > self._best_eval_ar:
                    self._best_eval_ar = ar
                    self._best_eval_checkpoint = self.current_model
                    print(f"[Iter {iter_idx}] New best benchmark AR={ar:.4f}, preserving checkpoint: {self.current_model}", flush=True)

            iter_time = time.time() - iter_start_time
            print(f"\n[Iter {iter_idx}] Iteration completed in {iter_time/60:.1f} minutes")
        
        print("\n" + "="*80)
        print("Self-Play Training Completed!")
        print(f"Final model: {self.current_model}")
        print("="*80)


def main():
    """Run the main OPT-Zero self-play experiment with the paper's settings."""
    config = SelfPlayConfig(
        base_model=os.environ.get("SELFPLAY_BASE_MODEL", "Qwen/Qwen3-8B-Base"),
        model_type=os.environ.get("SELFPLAY_MODEL_TYPE", "qwen3"),
        template_type=os.environ.get("SELFPLAY_TEMPLATE_TYPE", "qwen3"),
        solver=os.environ.get("SELFPLAY_SOLVER", "gurobi"),
        num_iterations=int(os.environ.get("SELFPLAY_NUM_ITERATIONS", "15")),
        samples_per_iteration=64,
        solver_samples_per_iteration=64,
        output_dir=os.environ.get("SELFPLAY_OUTPUT_DIR", "output/selfplay"),
        log_dir=os.environ.get("SELFPLAY_LOG_DIR", "logs/selfplay"),
    )
    OptimizationSelfPlay(config).run()


if __name__ == "__main__":
    main()
