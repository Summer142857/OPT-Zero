"""
Custom reward functions (ORMs) for optimization self-play GRPO training.

Proposer reward uses a Hierarchical Gating design:
    R = R_valid × R_correct × R_structure

    Layer 1 – Validity Gate   (R_valid ∈ {0, 1}):
        Binary: does the declared model canonically solve to a finite objective?

    Layer 2 – Correctness Gate (R_correct ∈ {α, 1}):
        Does the proposer's ###code match the canonical objective?
        This ensures the proposer *understands* the problem it generated.

    Layer 3 – Structural Shaping (R_structure ∈ [β, 1]):
        Composite of variable utilization, constraint quality, and coupling.
        Sub-scores: s_vars (0.25), s_cons (0.25), s_density (0.20),
                    s_coverage (0.15), s_connect (0.15).

Solver reward is w_model * r_model + w_code * r_code (defaults: 0.4, 0.6).
"""
import sys
import os
import json
import math
import statistics
from pathlib import Path
from typing import List, Dict, Any, Tuple, Set
from collections import Counter
import re
import signal
import time
from contextlib import contextmanager

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.env.model_structure import variable_tokens
from src.env.canonical_worker import solve_isolated as canonical_build_and_solve
from src.env.validator_v2 import OptimizationVerifier, _autoclose_answer
from src.env.code_extractor import (
    extract_code_block,
    extract_answer_block,
    parse_model_spec,
)
from src.env.canonical_solver import (
    CanonicalBuildError,
    _expand_chained_inequality,
    _expand_grouped_var_bounds,
    _normalize_constraint_text,
    _normalize_indexed_vars,
    _split_constraint_op,
)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(str(raw).strip())
    except Exception:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(str(raw).strip())
    except Exception:
        return default


def _extract_declared_variables(parsed: Dict[str, Any]) -> Tuple[Set[str], Dict[str, str]]:
    declared: Set[str] = set()
    vtypes: Dict[str, str] = {}
    for v in (parsed.get("variables") or []):
        if not isinstance(v, dict):
            continue
        name = (v.get("name") or "").strip()
        if not name:
            continue
        name_n = _normalize_indexed_vars(name)
        declared.add(name_n)
        vtypes[name_n] = str(v.get("type", "C")).strip().upper()
    return declared, vtypes


def _extract_var_tokens(text: str) -> Set[str]:
    if not text:
        return set()
    s = _normalize_indexed_vars(str(text))
    return {_normalize_indexed_vars(t) for t in variable_tokens(s)}


def _expand_atomic_constraints(constraints: List[str]) -> List[str]:
    """
    Best-effort expansion to approximate canonical solver's constraint counting.

    - Split chained inequalities: 0 <= x1 <= 10
    - Split multi-constraints separated by commas/and when they contain multiple comparators
    - Expand grouped var bounds: x1, x2 >= 0
    """
    expanded: List[str] = []
    for raw in constraints or []:
        for c in _expand_chained_inequality(raw):
            c = (c or "").strip()
            if not c:
                continue

            op_count = c.count("<=") + c.count(">=") + c.count("==") + len(
                re.findall(r"(?<![<>!=])=(?![=])", c)
            )
            if op_count > 1 and ("," in c or "，" in c or re.search(r"\band\b", c, flags=re.IGNORECASE)):
                parts = re.split(r"[,，]|\band\b", c, flags=re.IGNORECASE)
                parts = [p.strip() for p in parts if p and p.strip()]
                if parts and all(any(op in p for op in ("<=", ">=", "==", "=")) for p in parts):
                    expanded.extend(parts)
                    continue

            try:
                lhs, op, rhs = _split_constraint_op(c)
                grouped = _expand_grouped_var_bounds(lhs, op, rhs)
                if grouped:
                    expanded.extend(grouped)
                else:
                    expanded.append(c)
            except CanonicalBuildError:
                # Non-constraint metadata lines are ignored for complexity counting.
                continue

    return expanded


# Timeout mechanism for verification
class TimeoutException(Exception):
    pass


def _truncate_to_first_answer(text: str) -> Tuple[str, str]:
    """
    Truncate a completion at the first closing </answer> tag.

    Returns:
        (truncated_text_including_first_</answer>, trailing_text_after_first_</answer>)
    """
    if not text:
        return "", ""
    m = re.search(r"(?is)</answer>", text)
    if not m:
        return text, ""
    end = m.end()
    return text[:end], text[end:]


@contextmanager
def time_limit(seconds):
    """Context manager to enforce timeout on code blocks."""
    def signal_handler(signum, frame):
        raise TimeoutException(f"Verification timeout after {seconds} seconds")
    
    # Set up the signal handler
    signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)  # Disable the alarm


# Initialize the verifier once for reuse
_verifier = None

def get_verifier():
    """Lazy initialization of verifier to avoid issues during import."""
    global _verifier
    if _verifier is None:
        # Generated code runs in a separate Python process with a 60-second limit.
        timeout_s = 60
        _verifier = OptimizationVerifier(timeout=timeout_s)
        print(f"[ORM] Initialized OptimizationVerifier (timeout={timeout_s}s)")
    return _verifier


def _orm_log(line: str):
    """Append a line to the ORM log file if ORM_LOG_FILE is set."""
    log_path = os.environ.get("ORM_LOG_FILE")
    if not log_path:
        return
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        # Fail silently to avoid disrupting training
        pass


def _sat_ratio(x: float, target: float) -> float:
    """Ramp to 1 at target, mild Gaussian decay above (k=0.1).

    Below target: linear ramp.
    Above target: gentle decay — 2× target ≈ 0.90, 3× ≈ 0.67.
    """
    if target <= 0:
        return 1.0
    ratio = float(x) / float(target)
    if ratio <= 1.0:
        return max(0.0, ratio)
    overshoot = ratio - 1.0
    return max(0.0, math.exp(-0.1 * overshoot * overshoot))


def _compute_coupling_metrics(
    normalized_constraints: List[str],
    declared_vars: Set[str],
) -> Dict[str, float]:
    """
    Compute three coupling sub-metrics for structural reward.

    Returns dict with keys:
        avg_density  – avg variables per non-trivial constraint
        var_coverage – fraction of appearing vars shared by >=2 constraints
        connectivity – largest connected component / total non-trivial constraints
    """
    metrics: Dict[str, float] = {"avg_density": 0.0, "var_coverage": 0.0, "connectivity": 0.0}
    if not normalized_constraints or not declared_vars:
        return metrics

    constraint_var_sets: List[Set[str]] = []
    total_vars_in_constraints = 0
    for c in normalized_constraints:
        vs = _extract_var_tokens(c) & declared_vars
        if not vs:
            continue
        constraint_var_sets.append(vs)
        total_vars_in_constraints += len(vs)

    n = len(constraint_var_sets)
    if n == 0:
        return metrics

    # (1) Average density: how many variables per constraint on average
    metrics["avg_density"] = total_vars_in_constraints / float(n)

    # (2) Variable coverage: fraction of appearing vars shared by >=2 constraints
    var_count: Dict[str, int] = {}
    for vs in constraint_var_sets:
        for v in vs:
            var_count[v] = var_count.get(v, 0) + 1
    total_appearing = len(var_count)
    shared = sum(1 for cnt in var_count.values() if cnt >= 2)
    metrics["var_coverage"] = float(shared) / max(1, total_appearing)

    # (3) Connectivity via union-find on constraint-variable bipartite graph
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    var_to_idx: Dict[str, List[int]] = {}
    for ci, vs in enumerate(constraint_var_sets):
        for v in vs:
            if v not in var_to_idx:
                var_to_idx[v] = []
            var_to_idx[v].append(ci)
    for indices in var_to_idx.values():
        for i in range(1, len(indices)):
            union(indices[0], indices[i])

    comp = Counter(find(i) for i in range(n))
    metrics["connectivity"] = float(max(comp.values())) / float(n) if comp else 0.0

    return metrics


class AdaptiveTargets:
    """
    Adaptive structural targets (τ_v, τ_c, τ_d) from pre-scoring results.

    Method: median vars/cons of medium-difficulty problems (solve_rate ∈
    (0.25, 0.75]), EMA-smoothed for stability.
    """

    EMA_ALPHA = 0.3

    # Hard bounds
    VARS_MIN, VARS_MAX = 4, 80
    CONS_MIN, CONS_MAX = 3, 30
    DENSITY_MIN, DENSITY_MAX = 2.0, 10.0

    def __init__(
        self,
        default_vars: int = 5,
        default_cons: int = 5,
        default_density: float = 2.0,
    ):
        self.target_vars = float(default_vars)
        self.target_cons = float(default_cons)
        self.target_density = float(default_density)

    def _clamp(self, val: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, val))

    def update_from_prescoring(self, scored_problems: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Update targets from pre-scoring results.

        Takes the median vars/cons of medium-difficulty problems
        (solve_rate ∈ (0.25, 0.75]) and EMA-smooths with previous targets.
        """
        diag: Dict[str, Any] = {
            "old_targets": {
                "vars": self.target_vars,
                "cons": self.target_cons,
                "density": self.target_density,
            },
        }

        medium = [
            p for p in scored_problems
            if p.get('difficulty_category') == 'medium'
            and p.get('n_vars') is not None
            and p.get('n_cons') is not None
        ]
        diag["n_medium"] = len(medium)

        if len(medium) < 3:
            diag["action"] = "skip (insufficient medium problems)"
            diag["new_targets"] = diag["old_targets"]
            return diag

        vars_list = sorted(p['n_vars'] for p in medium)
        cons_list = sorted(p['n_cons'] for p in medium)

        new_vars = statistics.median(vars_list)
        new_cons = statistics.median(cons_list)
        new_density = float(new_vars) / max(1, new_cons)

        # EMA smooth + clamp
        a = self.EMA_ALPHA
        self.target_vars = self._clamp(
            a * new_vars + (1 - a) * self.target_vars,
            self.VARS_MIN, self.VARS_MAX,
        )
        self.target_cons = self._clamp(
            a * new_cons + (1 - a) * self.target_cons,
            self.CONS_MIN, self.CONS_MAX,
        )
        self.target_density = self._clamp(
            a * new_density + (1 - a) * self.target_density,
            self.DENSITY_MIN, self.DENSITY_MAX,
        )

        diag["action"] = "updated"
        diag["median_raw"] = {"vars": new_vars, "cons": new_cons}
        diag["new_targets"] = {
            "vars": self.target_vars,
            "cons": self.target_cons,
            "density": self.target_density,
        }
        return diag

    def get_targets(self) -> Tuple[float, float, float]:
        """Return current (target_vars, target_cons, target_density)."""
        return (
            self.target_vars,
            self.target_cons,
            self.target_density,
        )


# Module-level singleton
_adaptive_targets = AdaptiveTargets(
    default_vars=_env_float("PROPOSER_TARGET_VARS", 5),
    default_cons=_env_float("PROPOSER_TARGET_CONSTRAINTS", 5),
    default_density=_env_float("PROPOSER_TARGET_DENSITY", 2.0),
)


def _publish_adaptive_targets() -> Tuple[float, float, float]:
    """Expose the current targets via env vars so the ms-swift training subprocess sees them."""
    tv, tc, td = _adaptive_targets.get_targets()
    os.environ["PROPOSER_TARGET_VARS"] = str(tv)
    os.environ["PROPOSER_TARGET_CONSTRAINTS"] = str(tc)
    os.environ["PROPOSER_TARGET_DENSITY"] = str(td)
    return tv, tc, td


def restore_adaptive_targets(target_vars: float, target_cons: float, target_density: float) -> None:
    """Restore targets saved by a previous run (used when resuming training)."""
    _adaptive_targets.target_vars = float(target_vars)
    _adaptive_targets.target_cons = float(target_cons)
    _adaptive_targets.target_density = float(target_density)
    tv, tc, td = _publish_adaptive_targets()
    print(f"[AdaptiveTargets] Restored: vars={tv} cons={tc} density={td}")


def update_adaptive_targets(scored_problems: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Public API: update adaptive targets from pre-scoring results.

    Usage in train_selfplay_grpo.py:
        from grpo_plugin import update_adaptive_targets
        diag = update_adaptive_targets(scored_problems)
    """
    global _adaptive_targets
    diag = _adaptive_targets.update_from_prescoring(scored_problems)
    tv, tc, td = _publish_adaptive_targets()

    print(f"[AdaptiveTargets] Updated: vars={tv} cons={tc} density={td}")
    _orm_log(f"[AdaptiveTargets] diag={json.dumps(diag, default=str)}")
    return diag


class ProposerORM:
    """
    Hierarchical Gating Reward for Proposer (problem generator).

    Design:
        R_final = R_valid × R_correct × R_structure

    Layer 1 – Validity Gate (R_valid ∈ {0, 1}):
        Binary: does the declared model canonically solve to a finite objective via Gurobi?
        If not, R_final = 0 immediately. No partial credit for invalid problems.

    Layer 2 – Correctness Gate (R_correct ∈ {α, 1}):
        Measures whether the proposer *understands* its own problem by checking
        if ###code produces the same objective as canonical solve.
        - Code matches canonical obj (≤1% gap):  1.0
        - Otherwise (no code / crash / wrong):    α (floor, default 0.3)

    Layer 3 – Structural Shaping (R_structure ∈ [β, 1]):
        Composite score of problem quality. Five sub-scores (fixed weights):
        - s_vars     (0.25): active variable utilization vs target
        - s_cons     (0.25): unique non-trivial constraint count vs target
        - s_density  (0.20): avg variables per constraint (coupling depth)
        - s_coverage (0.15): fraction of vars appearing in ≥2 constraints
        - s_connect  (0.15): constraint-variable bipartite graph connectivity
        Multiplicative discount for unused declared variables.

    Key property of multiplicative gating:
        - Invalid problem → R=0 regardless of structure
        - Wrong code × great structure → R severely discounted
        - Model cannot exploit one dimension to compensate for another
    """

    # Gate floors (prevent mode collapse to "never write code")
    CORRECT_FLOOR = 0.3      # α: floor for R_correct when code is missing or mismatches
    STRUCTURE_FLOOR = 0.2    # β: minimum R_structure when valid

    def __init__(self, **kwargs):
        """Initialize the ORM. Accepts any kwargs from ms-swift."""
        pass

    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        """
        Compute proposer rewards using hierarchical gating.

        Args:
            completions: List of generated problem texts
            **kwargs: Ignored

        Returns:
            List of reward scores in [0, 1]
        """
        tv, tc, td = _adaptive_targets.get_targets()
        print(
            f"[ProposerORM] Called with {len(completions)} completions  "
            f"adaptive_targets: vars={tv} cons={tc} density={td}",
            flush=True,
        )
        _orm_log(
            f"[ProposerORM] called completions={len(completions)} "
            f"tgt_vars={tv} tgt_cons={tc} tgt_density={td}"
        )
        verifier = get_verifier()
        rewards = []

        for idx, completion in enumerate(completions):
            try:
                start_time = time.time()
                print(f"[ProposerORM] {idx+1}/{len(completions)}...", end=" ", flush=True)

                completion_trimmed, _ = _truncate_to_first_answer(completion)

                # ==========================================================
                # Layer 1: Validity Gate — R_valid ∈ {0, 1}
                # ==========================================================
                canonical_walltime_s = 65
                with time_limit(canonical_walltime_s):
                    parsed, verification = verifier.verify_proposer_output(completion_trimmed)

                if not verification.success:
                    rewards.append(0.0)
                    elapsed = time.time() - start_time
                    print(f"invalid R=0 ({elapsed:.1f}s)")
                    # Log parsed field presence and raw output for debugging
                    fields_status = (
                        f"family={'Y' if parsed.get('family') else 'N'} "
                        f"sense={'Y' if parsed.get('sense') else 'N'} "
                        f"obj={'Y' if parsed.get('objective') else 'N'} "
                        f"cons={'Y' if parsed.get('constraints') else 'N'} "
                        f"story={'Y' if parsed.get('description') else 'N'} "
                        f"code={'Y' if parsed.get('code') else 'N'} "
                        f"answer={'Y' if parsed.get('has_answer') else 'N'}"
                    )
                    raw_preview = completion_trimmed[:2000].replace('\n', '\\n')
                    _orm_log(
                        f"[ProposerORM] idx={idx} R_valid=0 R=0.000 "
                        f"err={verification.error_message} time={elapsed:.1f}s"
                    )
                    _orm_log(
                        f"[ProposerORM] idx={idx} FIELDS: {fields_status}"
                    )
                    _orm_log(
                        f"[ProposerORM] idx={idx} RAW_OUTPUT: {raw_preview}"
                    )
                    continue

                r_valid = 1.0

                # Anti-gaming: reject sleeps
                code_str = parsed.get("code") or ""
                if "time.sleep" in code_str.lower() or "sleep(" in code_str.lower():
                    rewards.append(0.0)
                    _orm_log(f"[ProposerORM] idx={idx} sleep_detected R=0.000")
                    continue

                # ==========================================================
                # Layer 2: Correctness Gate — R_correct ∈ {α, 1}
                # ==========================================================
                r_correct = self.CORRECT_FLOOR
                has_code = bool(code_str.strip())
                exec_ok = False
                obj_match = False

                if has_code:
                    code_walltime_s = 65
                    try:
                        with time_limit(code_walltime_s):
                            _pc, code_verif = verifier.verify_solver_output(
                                # Apply the same optional format normalization as
                                # the proposer validity gate before checking its code.
                                _autoclose_answer(completion_trimmed),
                                verification.objective_value,
                                (parsed.get("sense") or "min"),
                            )
                        exec_ok = bool(
                            code_verif.success
                            and code_verif.objective_value is not None
                        )
                        if exec_ok:
                            ref_obj = float(verification.objective_value)
                            cand_obj = float(code_verif.objective_value)
                            obj_match = (math.isfinite(cand_obj) and math.isfinite(ref_obj)
                                         and abs(cand_obj - ref_obj) <= max(1e-5, 0.01 * abs(ref_obj)))

                            if obj_match:
                                r_correct = 1.0
                            # else: stays at CORRECT_FLOOR
                    except (TimeoutException, Exception):
                        pass  # stays at CORRECT_FLOOR

                # ==========================================================
                # Layer 3: Structural Shaping — R_structure ∈ [β, 1]
                # Targets are adaptively updated from solver history between
                # iterations (see AdaptiveTargets / update_adaptive_targets).
                # ==========================================================

                tgt_vars, tgt_cons, tgt_density = _adaptive_targets.get_targets()

                # --- Parse structural features ---
                declared_vars, _ = _extract_declared_variables(parsed)
                constraints_raw = parsed.get("constraints") or []
                if not isinstance(constraints_raw, list):
                    constraints_raw = [str(constraints_raw)]

                atomic = _expand_atomic_constraints(list(constraints_raw))
                normalized: List[str] = []
                for c in atomic:
                    norm = _normalize_constraint_text(c)
                    if not norm:
                        continue
                    vs = _extract_var_tokens(norm) & declared_vars
                    if not vs:
                        continue
                    normalized.append(norm)

                unique_cons = list(dict.fromkeys(normalized))
                n_cons = len(unique_cons)
                n_dup = max(0, len(normalized) - n_cons)

                obj_vars = _extract_var_tokens(parsed.get("objective") or "")
                con_vars: Set[str] = set()
                for c in normalized:
                    con_vars |= _extract_var_tokens(c)
                active_vars = (obj_vars | con_vars) & declared_vars

                # Sub-score (a): Variable utilization
                s_vars = _sat_ratio(len(active_vars), tgt_vars)

                # Sub-score (b): Constraint quality (penalized by duplication)
                dup_penalty = float(n_dup) / max(1, len(normalized)) if normalized else 0.0
                s_cons = _sat_ratio(n_cons, tgt_cons) * (1.0 - 0.5 * dup_penalty)

                # Sub-score (c-e): Coupling metrics
                coupling = _compute_coupling_metrics(unique_cons, declared_vars)
                # Density with sqrt saturation for smoother gradient
                s_density = (
                    min(1.0, (coupling["avg_density"] / tgt_density) ** 0.5)
                    if coupling["avg_density"] > 1.1 else 0.0
                )
                s_coverage = coupling["var_coverage"]
                s_connect = coupling["connectivity"]

                # Unused variable discount (multiplicative, at most 30% reduction)
                unused_ratio = float(len(declared_vars - active_vars)) / max(1, len(declared_vars))
                unused_discount = 1.0 - 0.3 * unused_ratio

                # Weighted combination
                r_struct_raw = (
                    0.25 * s_vars
                    + 0.25 * s_cons
                    + 0.20 * s_density
                    + 0.15 * s_coverage
                    + 0.15 * s_connect
                )
                r_structure = max(self.STRUCTURE_FLOOR, r_struct_raw * unused_discount)
                r_structure = min(1.0, r_structure)

                # Final: multiplicative gating
                reward = max(0.0, min(1.0, r_valid * r_correct * r_structure))
                rewards.append(reward)

                # --- Logging ---
                elapsed = time.time() - start_time
                family = (parsed.get("family") or "").upper()
                t_solve = float(verification.execution_time or 0.0)
                _orm_log(
                    f"[ProposerORM] idx={idx} R={reward:.3f} "
                    f"R_valid={r_valid} R_correct={r_correct:.3f} R_struct={r_structure:.3f} "
                    f"vars={len(active_vars)}/{len(declared_vars)} cons={n_cons} dup={n_dup} "
                    f"density={coupling['avg_density']:.2f} coverage={s_coverage:.2f} "
                    f"connect={s_connect:.2f} "
                    f"code={has_code} exec={exec_ok} match={obj_match} "
                    f"family={family} tgt_v={tgt_vars} tgt_c={tgt_cons} tgt_d={tgt_density} "
                    f"solver={t_solve:.2f}s total={elapsed:.1f}s"
                )
                print(
                    f"R={reward:.2f} [v={r_valid} c={r_correct:.2f} s={r_structure:.2f}] "
                    f"vars={len(active_vars)} cons={n_cons} "
                    f"den={coupling['avg_density']:.1f} cov={s_coverage:.2f} "
                    f"match={obj_match} ({elapsed:.1f}s)"
                )

            except TimeoutException:
                rewards.append(0.0)
                print("TIMEOUT R=0")
                _orm_log(f"[ProposerORM] idx={idx} timeout R=0.000")

            except Exception as e:
                rewards.append(0.0)
                print(f"ERROR R=0: {e}")
                _orm_log(f"[ProposerORM] idx={idx} error={e} R=0.000")

        # --- Batch summary ---
        n = len(rewards)
        if n > 0:
            r_arr = rewards
            mean_r = sum(r_arr) / n
            nonzero = sum(1 for r in r_arr if r > 0)
            max_r = max(r_arr)
            min_r = min(r_arr)
            summary = (
                f"[ProposerORM] Done: n={n}  "
                f"mean_R={mean_r:.3f}  min={min_r:.3f}  max={max_r:.3f}  "
                f"nonzero={nonzero}/{n} ({100*nonzero/n:.0f}%)"
            )
        else:
            summary = "[ProposerORM] Done: n=0 (empty batch)"
        print(summary, flush=True)
        _orm_log(summary)
        return rewards


class SolverORM:
    """
    Reward function for solver.
    
    Two-part completion (model + code). Inside <answer> the solver writes the
    model fields (###family / ###sense / ###variables / ###objective /
    ###constraints), then ###code: with a script that prints objective_value=...,
    and ends with ###end.

    Reward = w_model * r_model + w_code * r_code, where:
    - r_model: canonical objective correctness of the declared model (NO code execution)
    - r_code:  correctness of the executed code output objective

    Defaults:
      w_model=0.4, w_code=0.6 (env override: SOLVER_W_MODEL / SOLVER_W_CODE)
    """

    DEFAULT_W_MODEL = 0.4
    DEFAULT_W_CODE = 0.6

    # r_code shaping (sums to 1.0)
    CODE_PARSE_W = 0.1
    CODE_EXEC_W = 0.2
    CODE_OBJ_W = 0.7

    # Canonical model verification timeout (seconds).
    MODEL_TIMEOUT_S = 60
    
    def __init__(self, **kwargs):
        """Initialize the ORM. Accepts any kwargs from ms-swift."""
        self._log_counter = 0
    
    def __call__(self, completions: List[str], reference_obj: List[float], 
                 sense: List[str], **kwargs) -> List[float]:
        """
        Compute solver rewards.
        
        Args:
            completions: List of generated solution texts
            reference_obj: List of reference objective values (ground truth)
            sense: List of optimization senses ('min' or 'max')
            **kwargs: Additional fields
        
        Returns:
            List of reward scores in [0, 1]
        """
        print(f"[SolverORM] Called with {len(completions)} completions")
        _orm_log(f"[SolverORM] called completions={len(completions)}")
        verifier = get_verifier()
        rewards = []

        # Extract problem_ids from kwargs (passed through from training data)
        problem_ids = kwargs.get('problem_id', [''] * len(completions))
        if not isinstance(problem_ids, list):
            problem_ids = [''] * len(completions)

        w_model = _env_float("SOLVER_W_MODEL", float(self.DEFAULT_W_MODEL))
        w_code = _env_float("SOLVER_W_CODE", float(self.DEFAULT_W_CODE))
        if w_model < 0:
            w_model = 0.0
        if w_code < 0:
            w_code = 0.0
        if (w_model + w_code) <= 0:
            w_model, w_code = float(self.DEFAULT_W_MODEL), float(self.DEFAULT_W_CODE)
        else:
            # Normalize to sum to 1 while preserving the ratio.
            s = w_model + w_code
            w_model /= s
            w_code /= s

        _default_full_rtol = _env_float("SOLVER_OBJ_FULL_CREDIT_RTOL", 0.01)

        def _obj_gap_score(obj: float, ref: float, *, full_credit_rtol: float = None) -> float:
            """
            Binary objective correctness score: 1.0 if within full_credit_rtol, else 0.0.

            Threshold configurable via env var SOLVER_OBJ_FULL_CREDIT_RTOL (default 0.01).
            """
            if full_credit_rtol is None:
                full_credit_rtol = _default_full_rtol
            try:
                obj_f = float(obj)
                ref_f = float(ref)
            except Exception:
                return 0.0
            return float(math.isfinite(obj_f) and math.isfinite(ref_f)
                         and abs(obj_f - ref_f) <= max(1e-5, full_credit_rtol * abs(ref_f)))


        def _score_model(model_spec: Dict[str, Any], ref_obj: float, opt_sense: str) -> Tuple[float, Dict[str, Any]]:
            """
            Score the declared model by canonical solving it and comparing objective to reference_obj.

            Failures earlier in the validation pipeline earn fixed partial credit
            (0.05 / 0.10 / 0.15 / 0.20) to give GRPO within-group variance.

            Returns:
                (score in [0,1], debug dict)
            """
            dbg: Dict[str, Any] = {
                "has_model": bool(model_spec),
                "model_valid": bool(model_spec and model_spec.get("valid")),
                "sense_match": False,
                "canonical_ok": False,
                "obj_match_score": 0.0,
                "declared_vars": 0,
                "active_vars": 0,
                "constraints": 0,
                "unique_constraints": 0,
            }

            if not model_spec or not model_spec.get("valid"):
                return 0.0, dbg

            spec_sense = (model_spec.get("sense") or "").strip().lower()
            opt_sense_n = (opt_sense or "min").strip().lower()
            if spec_sense not in ("min", "max") or opt_sense_n not in ("min", "max"):
                return 0.0, dbg
            dbg["sense_match"] = spec_sense == opt_sense_n
            if not dbg["sense_match"]:
                # Partial credit: valid model spec with wrong sense
                return 0.05, dbg

            objective = str(model_spec.get("objective") or "").strip()
            constraints_in = model_spec.get("constraints") or []
            constraints_list = [str(c).strip() for c in constraints_in if str(c).strip()]
            if not objective or not constraints_list:
                # Partial credit: correct sense but missing objective/constraints
                return 0.10, dbg

            # Require explicit variable specs to avoid implicit-variable reward hacks.
            declared_vars, _vtypes = _extract_declared_variables(model_spec)
            dbg["declared_vars"] = len(declared_vars)
            if not declared_vars:
                # Partial credit: has objective+constraints but no declared variables
                return 0.10, dbg

            atomic_constraints = _expand_atomic_constraints(constraints_list)
            atomic_constraints = [c.strip() for c in atomic_constraints if c and str(c).strip()]
            dbg["constraints"] = len(atomic_constraints)

            normalized_constraints = [
                _normalize_constraint_text(c) for c in atomic_constraints if isinstance(c, str) and c.strip()
            ]
            uniq = {c for c in normalized_constraints if c}
            dbg["unique_constraints"] = len(uniq)

            obj_tokens = _extract_var_tokens(objective)
            cons_tokens: Set[str] = set()
            for c in atomic_constraints:
                cons_tokens |= _extract_var_tokens(c)

            active_vars = declared_vars & (obj_tokens | cons_tokens)
            active_in_obj = declared_vars & obj_tokens
            dbg["active_vars"] = len(active_vars)

            # Objective must depend on decision variables (not a constant).
            if not active_in_obj:
                # Partial credit: has vars+constraints but objective doesn't use them
                return 0.15, dbg

            try:
                with time_limit(int(self.MODEL_TIMEOUT_S)):
                    solve = canonical_build_and_solve(
                        {
                            "sense": spec_sense,
                            "objective": objective,
                            "constraints": constraints_list,
                            "variables": model_spec.get("variables") or [],
                        },
                        timeout_s=int(self.MODEL_TIMEOUT_S),
                    )
            except Exception as e:
                dbg["canonical_error"] = str(e)
                # Partial credit: well-formed model but canonical solve failed/timed out
                return 0.20, dbg

            dbg["canonical_ok"] = bool(solve.success and solve.objective_value is not None)
            if not dbg["canonical_ok"]:
                dbg["canonical_status"] = getattr(solve, "status", None)
                dbg["canonical_error"] = getattr(solve, "error_message", None)
                # Partial credit: canonical solve returned but infeasible/unbounded
                return 0.20, dbg

            obj_match_score = _obj_gap_score(float(solve.objective_value), float(ref_obj))
            dbg["obj_match_score"] = obj_match_score

            # r_model = w_obj * nu + (1 - w_obj), with w_obj = 0.7
            score = 0.30 + 0.70 * obj_match_score
            return max(0.0, min(1.0, score)), dbg

        def _score_code(completion_trimmed: str, ref_obj: float, opt_sense: str, parses_ok: bool) -> Tuple[float, Dict[str, Any]]:
            """
            Score the code block by execution and objective closeness.
            Returns:
                (score in [0,1], debug dict)
            """
            dbg: Dict[str, Any] = {
                "has_code": False,
                "parses_ok": bool(parses_ok),
                "exec_ok": False,
                "obj_match_score": 0.0,
                "obj": None,
            }
            code_str = extract_code_block(completion_trimmed) or ""
            dbg["has_code"] = bool(code_str.strip())
            if not dbg["has_code"]:
                return 0.0, dbg

            try:
                with time_limit(65):
                    _parsed, verification = verifier.verify_solver_output(
                        _autoclose_answer(completion_trimmed),
                        ref_obj,
                        (opt_sense or "min"),
                    )
            except Exception as e:
                dbg["exec_error"] = str(e)
                return self.CODE_PARSE_W, dbg

            exec_ok = bool(verification.success and verification.objective_value is not None)
            dbg["exec_ok"] = exec_ok
            dbg["obj"] = verification.objective_value
            dbg["error_message"] = verification.error_message

            if exec_ok:
                # Code ran successfully: score by objective correctness
                score = self.CODE_PARSE_W + self.CODE_EXEC_W
                obj_match_score = _obj_gap_score(float(verification.objective_value), float(ref_obj))
                dbg["obj_match_score"] = obj_match_score
                score += self.CODE_OBJ_W * obj_match_score
            else:
                # Code exists but failed for any reason: fixed partial credit
                score = self.CODE_PARSE_W
                dbg["error_type"] = "exec_failed"

            return max(0.0, min(1.0, score)), dbg
        
        for idx, (completion, ref_obj, opt_sense) in enumerate(zip(completions, reference_obj, sense)):
            try:
                self._log_counter += 1
                log_idx = _env_int('RANK', 0) * 1000000000 + self._log_counter
                pid = problem_ids[idx] if idx < len(problem_ids) else ''
                start_time = time.time()
                print(f"[SolverORM] Verifying completion {idx+1}/{len(completions)}...", end=" ", flush=True)
                _orm_log(f"[SolverORM] verifying idx={idx+1}/{len(completions)} start")
                # log reference objective, sense, and problem_id for buffer annotation
                _orm_log(f"[SolverORM] idx={log_idx} problem_id={pid} reference_obj={ref_obj} sense={opt_sense}")

                completion_trimmed, _ = _truncate_to_first_answer(completion)

                # --------------------------------------------------------------
                # Static analysis: Python parseability (logged for diagnostics)
                # --------------------------------------------------------------
                code_str = extract_code_block(completion_trimmed) or ""
                parses_ok = False
                if code_str.strip():
                    try:
                        import ast
                        ast.parse(code_str)
                        parses_ok = True
                    except SyntaxError:
                        parses_ok = False

                answer_text = extract_answer_block(_autoclose_answer(completion_trimmed)) or ""
                model_spec = parse_model_spec(answer_text)

                r_model, model_dbg = _score_model(model_spec, float(ref_obj), str(opt_sense))
                r_code, code_dbg = _score_code(completion_trimmed, float(ref_obj), str(opt_sense), parses_ok)

                reward = max(0.0, min(1.0, (w_model * r_model) + (w_code * r_code)))
                rewards.append(reward)
                elapsed = time.time() - start_time
                print(
                    f"reward={reward:.3f} r_model={r_model:.3f} r_code={r_code:.3f} "
                    f"model_ok={model_dbg.get('canonical_ok')} "
                    f"code_exec={code_dbg.get('exec_ok')} ({elapsed:.2f}s)"
                )

                objective_success = bool(
                    code_dbg.get('exec_ok') and code_dbg.get('obj_match_score', 0.0) >= 1.0
                )

                snippet = completion.replace("\n", " ")
                _orm_log(
                    f"[SolverORM] idx={log_idx} reward={reward:.4f} w_model={w_model:.3f} w_code={w_code:.3f} "
                    f"r_model={r_model:.4f} r_code={r_code:.4f} "
                    f"parses_ok={code_dbg.get('parses_ok')} exec_ok={code_dbg.get('exec_ok')} "
                    f"code_obj={code_dbg.get('obj')} code_match={code_dbg.get('obj_match_score')} "
                    f"objective_success={objective_success} "
                    f"model_valid={model_dbg.get('model_valid')} model_canon_ok={model_dbg.get('canonical_ok')} "
                    f"model_match={model_dbg.get('obj_match_score')} "
                    f"vars={model_dbg.get('active_vars')}/{model_dbg.get('declared_vars')} "
                    f"cons={model_dbg.get('unique_constraints')}/{model_dbg.get('constraints')} "
                    f"time={elapsed:.2f}s resp='{snippet}'"
                )
                
            except TimeoutException:
                # Timeout - treat as incorrect
                print("TIMEOUT")
                reward = 0.0
                rewards.append(reward)
                _orm_log(f"[SolverORM] idx={log_idx} timeout=True reward={reward}")
                
            except Exception as e:
                print(f"ERROR: {e}")
                reward = 0.0
                rewards.append(reward)
                _orm_log(f"[SolverORM] idx={log_idx} error={str(e)} reward={reward}")
        
        print(f"[SolverORM] Completed: {len(rewards)} rewards computed", flush=True)
        _orm_log(f"[SolverORM] completed rewards={len(rewards)}")
        return rewards

# Register the ORM classes with ms-swift's reward registries.
_registered_targets = []

for _module_name in ("swift.rewards", "swift.rewards.orm"):
    try:
        _module = __import__(_module_name, fromlist=["orms"])
        _orms = getattr(_module, "orms", None)
        if isinstance(_orms, dict):
            _orms["proposer_orm"] = ProposerORM
            _orms["solver_orm"] = SolverORM
            _registered_targets.append(f"{_module_name}.orms")
    except ImportError:
        continue
    except Exception as e:
        print(f"Warning: Failed to register ORMs via {_module_name}.orms ({e})")

if _registered_targets:
    print(f"Successfully registered custom ORM classes with: {', '.join(_registered_targets)}")
else:
    print("Note: No Swift ORM registry was available; ORM classes remain exposed as module variables")

# Export classes as module-level variables for ms-swift to find
proposer_orm = ProposerORM
solver_orm = SolverORM


