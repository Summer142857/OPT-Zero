"""
Validator for optimization problems.
This module can parse proposer outputs, execute code, and verify solutions.
"""
from __future__ import annotations

import re
import os
from decimal import Decimal, InvalidOperation
from typing import Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass

from .code_extractor import (
    parse_proposer_output, 
    parse_solver_output, 
    extract_objective_value
)
from .code_executor import execute_code_safe
from .canonical_worker import solve_isolated as canonical_build_and_solve


_NUMBER_TOKEN_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?")


def _extract_decimals(text: str) -> Set[Decimal]:
    if not text:
        return set()
    # Normalize patterns like "- 5" -> "-5" so we can parse with Decimal.
    s = re.sub(r"([+-])\s+(\d)", r"\1\2", text)
    out: Set[Decimal] = set()
    for tok in _NUMBER_TOKEN_RE.findall(s):
        tok = tok.replace(",", "")
        try:
            out.add(Decimal(tok))
        except InvalidOperation:
            continue
    return out


def _extract_model_numbers(parsed: Dict[str, Any]) -> Set[Decimal]:
    nums: Set[Decimal] = set()
    nums |= _extract_decimals(parsed.get("objective") or "")
    for c in (parsed.get("constraints") or []):
        nums |= _extract_decimals(str(c))
    for v in (parsed.get("variables") or []):
        if not isinstance(v, dict):
            continue
        for key in ("lb", "ub"):
            raw = v.get(key)
            if raw is None:
                continue
            s = str(raw).strip()
            if not s or s.lower() in ("none", "null"):
                continue
            if s.lower() in ("inf", "+inf", "infty", "infinity", "-inf", "-infty", "-infinity"):
                continue
            nums |= _extract_decimals(s)
    return nums


def _story_sense_conflict(sense: str, story: str) -> Optional[str]:
    s = (sense or "").strip().lower()
    story_l = (story or "").lower()
    mentions_max = any(w in story_l for w in ("maximize", "maximise", "maximization")) or ("最大化" in (story or ""))
    mentions_min = any(w in story_l for w in ("minimize", "minimise", "minimization")) or ("最小化" in (story or ""))
    if s.startswith("min") and mentions_max and not mentions_min:
        return "Story suggests maximization but ###sense is min"
    if s.startswith("max") and mentions_min and not mentions_max:
        return "Story suggests minimization but ###sense is max"
    return None


def _check_story_consistency(parsed: Dict[str, Any], *, require_no_extra_numbers: bool) -> Optional[str]:
    story = parsed.get("description") or ""
    if not story or not str(story).strip():
        return "Missing required story/description"

    conflict = _story_sense_conflict(parsed.get("sense") or "", story)
    if conflict:
        return conflict

    model_nums = _extract_model_numbers(parsed)
    story_nums = _extract_decimals(story)

    missing = sorted(model_nums - story_nums)
    if missing:
        preview = ", ".join(str(x) for x in missing[:10])
        more = "" if len(missing) <= 10 else f" (+{len(missing) - 10} more)"
        return f"Story is missing numeric constants from the model: {preview}{more}"

    if require_no_extra_numbers:
        extra = sorted(story_nums - model_nums)
        if extra:
            preview = ", ".join(str(x) for x in extra[:10])
            more = "" if len(extra) <= 10 else f" (+{len(extra) - 10} more)"
            return f"Story contains extra numeric constants not in the model: {preview}{more}"

    return None


@dataclass
class VerificationResult:
    """Result of verifying a proposer's problem or solver's solution."""
    success: bool
    objective_value: Optional[float]
    error_message: Optional[str]
    stdout: Optional[str]
    stderr: Optional[str]
    execution_time: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "objective_value": self.objective_value,
            "error_message": self.error_message,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "execution_time": self.execution_time
        }


def _autoclose_answer(text: str) -> str:
    """Close an unterminated <answer> block.

    Some instruct models emit the full schema and the ###end sentinel but never
    write the closing </answer> tag, so the block cannot be matched even though it
    is unambiguously delimited by ###end. When SELFPLAY_AUTOCLOSE_ANSWER=1 we cut
    at ###end (dropping any trailing chatter) and append the closing tag.
    """
    if os.environ.get("SELFPLAY_AUTOCLOSE_ANSWER", "0").strip().lower() not in ("1", "true", "yes"):
        return text
    if not text or "<answer>" not in text or "</answer>" in text:
        return text
    low = text.lower()
    i = low.rfind("###end")
    if i < 0:
        return text
    return text[:i + len("###end")].rstrip() + "\n</answer>"


class OptimizationVerifier:
    """
    Verifier for optimization problems.
    Can verify both proposer outputs (problem definitions) and solver outputs (solutions).
    """
    
    def __init__(self, timeout: int = 60):
        """
        Args:
            timeout: Maximum execution time in seconds (code always runs in a separate subprocess)
        """
        self.timeout = timeout
        self.require_end_sentinel = os.environ.get("SELFPLAY_REQUIRE_END_SENTINEL", "1") != "0"
        self.require_answer_tag = os.environ.get("SELFPLAY_REQUIRE_ANSWER_TAG", "1") != "0"
        self.require_only_think_and_answer = os.environ.get("SELFPLAY_REQUIRE_ONLY_THINK_ANSWER", "1") != "0"
        self.require_think_tag = os.environ.get("SELFPLAY_REQUIRE_THINK_TAG", "0") != "0"
        # Optional strictness: validate that the story is consistent with the math.
        self.require_story_consistency = os.environ.get("SELFPLAY_REQUIRE_STORY_CONSISTENCY", "0") != "0"
        self.require_story_no_extra_numbers = os.environ.get("SELFPLAY_REQUIRE_STORY_NO_EXTRA_NUMBERS", "0") != "0"
    
    def verify_proposer_output(self, text: str) -> Tuple[Dict[str, Any], VerificationResult]:
        """
        Verify a proposer's output by parsing and canonically solving the declared model.

        IMPORTANT: We do NOT execute proposer-provided Python code, since it is not a
        trustworthy source of ground truth (it can be inconsistent with declared
        constraints/objective or intentionally print a fake objective_value).
        
        Args:
            text: Raw output from proposer
            
        Returns:
            (parsed_data, verification_result)
        """
        import time
        text = _autoclose_answer(text)
        
        # Parse the output
        parsed = parse_proposer_output(text)
        
        # Check if parsing was successful
        if not parsed["valid"]:
            return parsed, VerificationResult(
                success=False,
                objective_value=None,
                error_message="Failed to parse proposer output. Missing required fields.",
                stdout=None,
                stderr=None
            )

        if self.require_answer_tag and not parsed.get("has_answer", False):
            return parsed, VerificationResult(
                success=False,
                objective_value=None,
                error_message="Missing required <answer>...</answer> block",
                stdout=None,
                stderr=None
            )

        if self.require_think_tag and not parsed.get("think"):
            return parsed, VerificationResult(
                success=False,
                objective_value=None,
                error_message="Missing required <think>...</think> block",
                stdout=None,
                stderr=None
            )

        # If we have an explicit <answer> wrapper, enforce that the completion contains
        # no additional text outside <think> and <answer>.
        if self.require_only_think_and_answer and parsed.get("has_answer", False):
            think_m = re.search(r"(?is)<(think|thinking)>.*?</\1>", text)
            answer_m = re.search(r"(?is)<answer>.*?</answer>", text)
            if think_m and answer_m and answer_m.start() < think_m.end():
                return parsed, VerificationResult(
                    success=False,
                    objective_value=None,
                    error_message="<answer> block must come after </think> (no nesting)",
                    stdout=None,
                    stderr=None
                )
            remainder = re.sub(r"(?is)<(think|thinking)>.*?</\1>", "", text)
            remainder = re.sub(r"(?is)<answer>.*?</answer>", "", remainder)
            if remainder.strip():
                return parsed, VerificationResult(
                    success=False,
                    objective_value=None,
                    error_message="Trailing content outside <think>/<answer> blocks",
                    stdout=None,
                    stderr=None
                )

        # Require explicit end sentinel to prevent trailing junk that pollutes training data.
        if self.require_end_sentinel:
            if not parsed.get("has_end", False):
                return parsed, VerificationResult(
                    success=False,
                    objective_value=None,
                    error_message="Missing required end sentinel: ###end",
                    stdout=None,
                    stderr=None
                )
            if parsed.get("trailing_after_end", False):
                return parsed, VerificationResult(
                    success=False,
                    objective_value=None,
                    error_message="Trailing content after end sentinel ###end",
                    stdout=None,
                    stderr=None
                )

        # Filter out "dirty" generations where the story includes chat-template artifacts
        # (e.g., ###system/user blocks) or re-emitted structured fields.
        if parsed.get("dirty", False):
            return parsed, VerificationResult(
                success=False,
                objective_value=None,
                error_message="Filtered proposer output: story contains extra sections/chat artifacts.",
                stdout=None,
                stderr=None
            )

        if self.require_story_consistency:
            err = _check_story_consistency(parsed, require_no_extra_numbers=self.require_story_no_extra_numbers)
            if err:
                return parsed, VerificationResult(
                    success=False,
                    objective_value=None,
                    error_message=err,
                    stdout=None,
                    stderr=None,
                )
        
        start_time = time.time()
        solve = canonical_build_and_solve(parsed, timeout_s=self.timeout)
        execution_time = time.time() - start_time

        if not solve.success or solve.objective_value is None:
            err = solve.error_message or f"Canonical solve failed: {solve.status}"
            return parsed, VerificationResult(
                success=False,
                objective_value=None,
                error_message=err,
                stdout=None,
                stderr=None,
                execution_time=execution_time,
            )

        return parsed, VerificationResult(
            success=True,
            objective_value=solve.objective_value,
            error_message=None,
            stdout=f"objective_value={solve.objective_value:.3f}",
            stderr=None,
            execution_time=execution_time,
        )
    
    def verify_solver_output(
        self, 
        solver_text: str, 
        reference_obj: Optional[float] = None,
        sense: str = "min"
    ) -> Tuple[Dict[str, Any], VerificationResult]:
        """
        Verify a solver's output by executing the code.
        
        Args:
            solver_text: Raw output from solver
            reference_obj: Reference objective value for comparison (if available)
            sense: "min" or "max"
            
        Returns:
            (parsed_data, verification_result)
        """
        import time
        
        # Parse solver output
        parsed = parse_solver_output(solver_text)
        
        if not parsed["valid"]:
            return parsed, VerificationResult(
                success=False,
                objective_value=None,
                error_message="Failed to parse solver output. No code block found.",
                stdout=None,
                stderr=None
            )

        if self.require_answer_tag and not parsed.get("has_answer", False):
            return parsed, VerificationResult(
                success=False,
                objective_value=None,
                error_message="Missing required <answer>...</answer> block",
                stdout=None,
                stderr=None
            )

        if self.require_think_tag and not parsed.get("think"):
            return parsed, VerificationResult(
                success=False,
                objective_value=None,
                error_message="Missing required <think>...</think> block",
                stdout=None,
                stderr=None
            )

        if self.require_only_think_and_answer and parsed.get("has_answer", False):
            think_m = re.search(r"(?is)<(think|thinking)>.*?</\1>", solver_text)
            answer_m = re.search(r"(?is)<answer>.*?</answer>", solver_text)
            if think_m and answer_m and answer_m.start() < think_m.end():
                return parsed, VerificationResult(
                    success=False,
                    objective_value=None,
                    error_message="<answer> block must come after </think> (no nesting)",
                    stdout=None,
                    stderr=None
                )
            remainder = re.sub(r"(?is)<(think|thinking)>.*?</\1>", "", solver_text)
            remainder = re.sub(r"(?is)<answer>.*?</answer>", "", remainder)
            if remainder.strip():
                return parsed, VerificationResult(
                    success=False,
                    objective_value=None,
                    error_message="Trailing content outside <think>/<answer> blocks",
                    stdout=None,
                    stderr=None
                )

        if self.require_end_sentinel:
            if not parsed.get("has_end", False):
                return parsed, VerificationResult(
                    success=False,
                    objective_value=None,
                    error_message="Missing required end sentinel: ###end",
                    stdout=None,
                    stderr=None
                )
            if parsed.get("trailing_after_end", False):
                return parsed, VerificationResult(
                    success=False,
                    objective_value=None,
                    error_message="Trailing content after end sentinel ###end",
                    stdout=None,
                    stderr=None
                )
        
        # Execute the code
        code = parsed["code"]
        start_time = time.time()
        
        success, stdout, stderr = execute_code_safe(code, self.timeout)
        
        execution_time = time.time() - start_time
        
        # Extract objective value
        obj_value = None
        if success and stdout:
            obj_value = extract_objective_value(stdout)
        
        overall_success = success and obj_value is not None
        
        error_msg = None
        if not success:
            error_msg = "Code execution failed"
            if stderr:
                error_msg += f": {stderr}"
        elif obj_value is None:
            error_msg = "Failed to extract objective_value from output"
        
        return parsed, VerificationResult(
            success=overall_success,
            objective_value=obj_value,
            error_message=error_msg,
            stdout=stdout,
            stderr=stderr,
            execution_time=execution_time
        )
    
    def compare_solutions(
        self,
        solver_obj: float,
        reference_obj: float,
        sense: str = "min",
        rtol: float = 1e-3
    ) -> Tuple[bool, float]:
        """
        Compare solver objective with reference objective.
        
        Args:
            solver_obj: Objective value from solver
            reference_obj: Reference objective value from proposer
            sense: "min" or "max"
            rtol: Relative tolerance for comparison
            
        Returns:
            (is_optimal, quality_score)
            quality_score is in [0, 1], where 1 = optimal
        """
        import math
        correct = (math.isfinite(float(solver_obj)) and math.isfinite(float(reference_obj))
                   and abs(solver_obj-reference_obj) <= max(1e-5, rtol*abs(reference_obj)))
        return correct, float(correct)
