"""
Code extraction utilities for parsing proposer and solver outputs.
"""
import re
from typing import Dict, Any, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Array-style variable expansion
# ---------------------------------------------------------------------------
_ARRAY_VAR_RE = re.compile(
    r"^([A-Za-z_]\w*)\[(\d+):(\d+)\]:([A-Za-z]+):([^:]+):(.+)$"
)
_MAX_ARRAY_SIZE = 10_000


def _expand_array_var_specs(var_specs: List[str]) -> List[str]:
    """
    Expand array-style variable declarations into individual specs.

    Example: ``x[0:200]:I:0:1`` -> ``x0:I:0:1``, ``x1:I:0:1``, ..., ``x199:I:0:1``

    Non-matching specs are passed through unchanged.  A safety limit of
    :data:`_MAX_ARRAY_SIZE` prevents accidental memory blow-up.
    """
    expanded: List[str] = []
    for spec in var_specs:
        m = _ARRAY_VAR_RE.match(spec.strip())
        if m:
            name, start_s, end_s, vtype, lb, ub = m.groups()
            start, end = int(start_s), int(end_s)
            if end <= start or end - start > _MAX_ARRAY_SIZE:
                expanded.append(spec)
                continue
            for i in range(start, end):
                expanded.append(f"{name}{i}:{vtype}:{lb}:{ub}")
        else:
            expanded.append(spec)
    return expanded


def extract_end_sentinel(text: str) -> Tuple[bool, bool]:
    """
    Detect the required end sentinel line: "###end".

    Returns:
        (has_end, trailing_non_whitespace_after_end)
    """
    if not text:
        return False, False
    m = re.search(r"(?im)^\s*###end\s*$", text)
    if not m:
        return False, False
    trailing = text[m.end():]
    trailing_non_ws = bool(trailing.strip())
    return True, trailing_non_ws


def clean_story_text(text: str) -> Tuple[str, bool]:
    """
    Clean a story/description field to avoid prompt-injection / chat-template artifacts.

    Returns:
        (cleaned_text, was_truncated)
    """
    if not text:
        return "", False

    story = text.replace("\r\n", "\n").replace("\r", "\n").strip()

    # If the model accidentally starts emitting chat-template markers or new sections
    # after ###story, truncate at the first such marker.
    sentinels = [
        r"^\s*###system\b",
        r"^\s*###assistant\b",
        r"^\s*###human\b",
        r"^\s*user\s*$",
        r"^\s*assistant\s*$",
        r"^\s*User:\b",
        r"^\s*Assistant:\b",
        r"^\s*Prompt:\s*$",
        r"^\s*Response:\s*$",
        r"^\s*Task:\b",
        r"^\s*OUTPUT\s*\(STRICT\)\s*:",
        # Any accidental re-emission of our own structured headers inside story.
        r"^\s*###(?:family|sense|objective|variables|constraints|code)\s*:",
    ]
    sentinel_re = re.compile("|".join(f"(?:{p})" for p in sentinels), re.IGNORECASE | re.MULTILINE)
    m = sentinel_re.search(story)
    if m:
        cleaned = story[: m.start()].strip()
        return cleaned, True

    return story, False


def extract_think_block(text: str) -> Optional[str]:
    """
    Extract content from <thinking>...</thinking> (or <think>...</think>).

    Returns the thinking content without the delimiters.
    """
    think_pattern = r'<(think|thinking)>\s*(.*?)\s*</\1>'
    match = re.search(think_pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(2).strip()
    return None


def extract_answer_block(text: str) -> Optional[str]:
    """
    Extract content from <answer>...</answer> block.
    Returns the answer content without the delimiters.
    """
    answer_pattern = r'<answer>\s*(.*?)\s*</answer>'
    match = re.search(answer_pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def normalize_to_answer_block(text: str, *, ensure_closing_tag: bool = True) -> str:
    """
    If an <answer> block exists, keep only the first <answer>...</answer> span.

    This trims off any free-form text or stray reasoning outside the answer block,
    which is especially helpful for models that emit prose before structured output.
    If no <answer> tag exists, the original text is returned unchanged.
    """
    if not text:
        return ""

    answer_open = re.search(r"(?is)<answer>", text)
    if not answer_open:
        return text

    answer_close = re.search(r"(?is)</answer>", text[answer_open.end():])
    if answer_close:
        end = answer_open.end() + answer_close.end()
        return text[answer_open.start():end].strip()

    answer_only = text[answer_open.start():].strip()
    if ensure_closing_tag and "</answer>" not in answer_only.lower():
        answer_only = answer_only.rstrip() + "\n</answer>"
    return answer_only


def extract_code_block(text: str) -> Optional[str]:
    """
    Extract code from ###code:, <code>...</code> block, or ```python...``` block.
    Returns the code content without the delimiters.
    """
    code = None
    
    # Try ###code: format first
    code_pattern = r'###code:[ \t]*(.*?)(?=^[ \t]*###|\Z)'
    match = re.search(code_pattern, text, re.DOTALL | re.IGNORECASE | re.MULTILINE)
    if match:
        code = match.group(1).strip()
        # Remove optional angle brackets if present
        code = re.sub(r'^<\s*', '', code)
        code = re.sub(r'\s*>$', '', code)
    
    # Fallback: <code>...</code>
    if not code:
        code_pattern = r'<code>\s*(.*?)\s*</code>'
        match = re.search(code_pattern, text, re.DOTALL)
        if match:
            code = match.group(1).strip()
    
    # Fallback: ```python...``` or ```...```
    if not code:
        code_pattern = r'```(?:python)?\s*(.*?)\s*```'
        match = re.search(code_pattern, text, re.DOTALL)
        if match:
            code = match.group(1).strip()
    
    # Clean up any remaining markdown code fences that might be nested
    if code:
        # Remove leading ```python or ``` markers
        code = re.sub(r'^```(?:python)?\s*\n?', '', code, flags=re.MULTILINE)
        # Remove trailing ``` markers
        code = re.sub(r'\n?```\s*$', '', code)
        code = code.strip()
        return code if code else None
    
    return None


def extract_model_block(text: str) -> Optional[str]:
    """
    Extract modeling spec from a ###model: ... block.

    Intended for solver outputs where <answer> contains:
        ###model: ...
        ###code: ...
        ###end
    """
    if not text:
        return None
    m = re.search(r"###model[:：]\s*(.+?)(?=\n###code[:：]|\n###end\s*$|\Z)", text, re.DOTALL | re.IGNORECASE | re.MULTILINE)
    if not m:
        return None
    s = m.group(1).strip()
    return s if s else None


def parse_model_spec(text: str) -> Dict[str, Any]:
    """
    Parse a proposer-style model spec without requiring a story/description.

    Expected fields:
      ###family: <LP|IP|MILP> (optional)
      ###sense: <min|max>
      ###objective: <expression>
      ###variables: <name:type:lb:ub>; ...
      ###constraints: <lhs <= rhs>; ...
    """
    result = {
        "family": None,
        "sense": None,
        "objective": None,
        "variables": [],
        "constraints": [],
        "valid": False,
    }

    if not text:
        return result

    s = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    s = extract_answer_block(s) or s

    family_match = re.search(r'###family[:：]\s*(\w+)', s, re.IGNORECASE)
    if family_match:
        result["family"] = family_match.group(1).upper()

    sense_match = re.search(r'###sense[:：]\s*(\w+)', s, re.IGNORECASE)
    if sense_match:
        result["sense"] = sense_match.group(1).lower()

    obj_match = re.search(r'###objective[:：]\s*(.+?)(?=\n###|$)', s, re.DOTALL)
    if obj_match:
        result["objective"] = obj_match.group(1).strip()

    var_match = re.search(r'###variables[:：]\s*(.+?)(?=\n###|$)', s, re.DOTALL)
    if var_match:
        var_text = var_match.group(1).strip()
        var_text = re.sub(r'#.*', '', var_text)
        var_specs = [v.strip() for v in re.split(r"[;\n,，；]", var_text) if v.strip()]
        # Expand array-style declarations like x[0:200]:I:0:1
        var_specs = _expand_array_var_specs(var_specs)
        for var_spec in var_specs:
            var_spec = re.sub(r"^\s*[-*]\s*", "", var_spec)
            var_spec = var_spec.replace("：", ":")
            parts = var_spec.split(':')
            if len(parts) == 4:
                name, vtype, lb, ub = parts
                result["variables"].append(
                    {
                        "name": name.strip(),
                        "type": vtype.strip(),
                        "lb": lb.strip(),
                        "ub": ub.strip(),
                    }
                )

    const_match = re.search(r'###constraints[:：]\s*(.+?)(?=\n###|$)', s, re.DOTALL)
    if const_match:
        const_text = const_match.group(1).strip()
        const_text = re.sub(r'#.*', '', const_text)
        constraints = [c.strip() for c in re.split(r"[;\n；]", const_text) if c.strip()]
        constraints = [re.sub(r"^\s*[-*]\s*", "", c) for c in constraints]
        result["constraints"] = constraints

    result["valid"] = bool(result.get("sense")) and bool(result.get("objective")) and bool(result.get("constraints"))
    return result


def parse_proposer_output(text: str) -> Dict[str, Any]:
    """
    Parse the proposer output format:
    <thinking>...</thinking>
    ###family: <LP|IP|MILP>
    ###sense: <min|max>
    ###objective: <expression>
    ###variables: <name:type:lb:ub>; ...
    ###constraints: <lhs <= rhs>; ...
    ###story: <text>  (###description: is also accepted)
    """
    result = {
        "family": None,
        "sense": None,
        "objective": None,
        "variables": [],
        "constraints": [],
        "description": None,
        "dirty": False,
        "has_answer": False,
        "has_end": False,
        "trailing_after_end": False,
        "code": None,
        "think": None,
        "valid": False
    }
    
    # Extract thinking block
    think_content = extract_think_block(text)
    if think_content:
        result["think"] = think_content

    answer_text = extract_answer_block(text)
    if answer_text is not None:
        result["has_answer"] = True
    else:
        answer_text = text
    
    # Extract each field (each field ends at the next ### or end of string)
    family_match = re.search(r'###family[:：]\s*(\w+)', answer_text, re.IGNORECASE)
    if family_match:
        result["family"] = family_match.group(1).upper()
    
    sense_match = re.search(r'###sense[:：]\s*(\w+)', answer_text, re.IGNORECASE)
    if sense_match:
        result["sense"] = sense_match.group(1).lower()
    
    # Objective: extract until next ### or end
    obj_match = re.search(r'###objective[:：]\s*(.+?)(?=\n###|$)', answer_text, re.DOTALL)
    if obj_match:
        result["objective"] = obj_match.group(1).strip()
    
    # Variables: extract until next ### or end
    var_match = re.search(r'###variables[:：]\s*(.+?)(?=\n###|$)', answer_text, re.DOTALL)
    if var_match:
        var_text = var_match.group(1).strip()
        # Remove comments
        var_text = re.sub(r'#.*', '', var_text)
        # Split by semicolon/newline/comma (tolerate bullet formatting)
        var_specs = [v.strip() for v in re.split(r"[;\n,，；]", var_text) if v.strip()]
        # Expand array-style declarations like x[0:200]:I:0:1
        var_specs = _expand_array_var_specs(var_specs)
        for var_spec in var_specs:
            var_spec = re.sub(r"^\s*[-*]\s*", "", var_spec)
            var_spec = var_spec.replace("：", ":")
            parts = var_spec.split(':')
            if len(parts) == 4:
                name, vtype, lb, ub = parts
                result["variables"].append({
                    "name": name.strip(),
                    "type": vtype.strip(),
                    "lb": lb.strip(),
                    "ub": ub.strip()
                })
    
    # Constraints: extract until next ### or end
    const_match = re.search(r'###constraints[:：]\s*(.+?)(?=\n###|$)', answer_text, re.DOTALL)
    if const_match:
        const_text = const_match.group(1).strip()
        # Remove comments
        const_text = re.sub(r'#.*', '', const_text)
        # Split by semicolon or newline (tolerate bullet formatting)
        constraints = [c.strip() for c in re.split(r"[;\n；]", const_text) if c.strip()]
        constraints = [re.sub(r"^\s*[-*]\s*", "", c) for c in constraints]
        result["constraints"] = constraints
    
    # End sentinel
    has_end, trailing_after_end = extract_end_sentinel(answer_text)
    result["has_end"] = has_end
    result["trailing_after_end"] = trailing_after_end

    # Story/Description: extract until the next section header (e.g., ###code) or ###end.
    desc_match = re.search(
        r'###story[:：]\s*(.+?)(?=^\s*###(?:end|code)\b|\Z)',
        answer_text,
        re.DOTALL | re.MULTILINE,
    )
    if not desc_match:
        # Also accept ###description:
        desc_match = re.search(
            r'###description[:：]\s*(.+?)(?=^\s*###(?:end|code)\b|\Z)',
            answer_text,
            re.DOTALL | re.MULTILINE,
        )
    if desc_match:
        raw_desc = desc_match.group(1).strip()
        cleaned_desc, truncated = clean_story_text(raw_desc)
        result["dirty"] = truncated
        result["description"] = cleaned_desc if cleaned_desc else None
    
    # Extract code
    code = extract_code_block(answer_text)
    if code:
        result["code"] = code
    
    # Check if valid (has fields required for canonical build+solve)
    result["valid"] = all([
        result["family"],
        result["sense"],
        result["objective"],
        bool(result["constraints"]),
        result["description"],
    ])
    
    return result


def parse_solver_output(text: str) -> Dict[str, Any]:
    """
    Parse the solver output to extract code and thinking.
    Format: <thinking>...</thinking> followed by ###code: ...
    """
    result = {
        "code": None,
        "think": None,
        "model": None,
        "has_answer": False,
        "has_end": False,
        "trailing_after_end": False,
        "valid": False
    }
    
    # Extract thinking block
    think_content = extract_think_block(text)
    if think_content:
        result["think"] = think_content

    answer_text = extract_answer_block(text)
    if answer_text is not None:
        result["has_answer"] = True
    else:
        answer_text = text

    model_block = extract_model_block(answer_text)
    if model_block:
        result["model"] = parse_model_spec(model_block)

    code = extract_code_block(answer_text)
    if code:
        result["code"] = code
        result["valid"] = True

    has_end, trailing_after_end = extract_end_sentinel(answer_text)
    result["has_end"] = has_end
    result["trailing_after_end"] = trailing_after_end
    
    return result


def extract_objective_value(output: str) -> Optional[float]:
    """
    Extract objective value from the format: objective_value=###
    """
    pattern = r'objective_value\s*=\s*(-?\d+\.?\d*)'
    match = re.search(pattern, output)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None
