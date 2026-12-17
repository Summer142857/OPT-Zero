"""
Canonical (trusted) build+solve for proposer-generated optimization problems.

Goal: do NOT execute the proposer's provided Python code. Instead, parse the
declared problem fields (variables/objective/constraints/sense) and build a
canonical solver model to obtain a trustworthy objective value and status.

Current scope:
  - Linear constraints (<=, >=, ==)
  - Linear or quadratic objective (degree <= 2)
  - Variable types: C (continuous), I (integer), B (binary)
  - Backend: Gurobi (gurobipy), with optional COPT (coptpy) fallback
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


class CanonicalBuildError(RuntimeError):
    """Raised when a problem cannot be canonically built/solved."""


@dataclass(frozen=True)
class CanonicalSolveResult:
    success: bool
    objective_value: Optional[float]
    status: str
    error_message: Optional[str] = None


_VAR_NAME_PATTERN = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_IMPLICIT_VAR_NAME_PATTERN = re.compile(r"^[A-Za-z]+[0-9]+$|^[A-Za-z]$")


def _normalize_indexed_vars(text: str) -> str:
    """
    Normalize common variable naming variants.

    Many LLM outputs use x_1 while code/other parts use x1. We normalize only
    the specific "letter(s)_digit(s)" pattern to avoid touching semantic names
    like total_cost.
    """
    # Replace e.g. x_1 -> x1, x_12 -> x12, foo_3 -> foo3
    text = re.sub(r"([A-Za-z]+)_([0-9]+)", r"\1\2", text)
    # Replace e.g. x[1] -> x1
    text = re.sub(r"([A-Za-z]+)\[([0-9]+)\]", r"\1\2", text)
    # Replace e.g. x(1) -> x1 (common indexing variant in LLM math)
    text = re.sub(r"([A-Za-z]+)\(([0-9]+)\)",
                  lambda m: m.group(0) if m.group(1) in
                  {"range", "sum", "len", "min", "max", "abs", "int", "float", "sqrt"}
                  else m.group(1) + m.group(2), text)
    return text


def _normalize_objective_text(text: str) -> str:
    """
    Normalize the objective field into a pure math expression.

    Tolerates common prefixes like "minimize ..." or "z = ...".
    """
    s = (text or "").strip()
    s = _normalize_indexed_vars(s)
    # Strip common leading words (sense is provided separately).
    s = re.sub(r"(?is)^(?:minimize|maximize|min|max)\b\s*[:：]?\s*", "", s)
    s = re.sub(r"(?is)^(?:objective|obj)\b\s*[:：]?\s*", "", s)
    # If the objective is written like "z = expr", keep the RHS.
    if "=" in s and all(op not in s for op in ("<=", ">=", "==")):
        left, right = s.split("=", 1)
        if re.fullmatch(r"\s*[A-Za-z_][A-Za-z0-9_]*\s*", left):
            s = right.strip()
    return s


def _sanitize_math_expr(expr: str) -> str:
    """Make small, safe normalizations for parsing."""
    expr = (expr or "").strip()
    expr = _normalize_indexed_vars(expr)
    # Normalize common unicode operators.
    expr = expr.replace("−", "-").replace("–", "-").replace("—", "-")
    expr = expr.replace("×", "*").replace("·", "*").replace("⋅", "*")
    expr = expr.replace("÷", "/")
    expr = expr.replace("＋", "+").replace("－", "-").replace("＊", "*").replace("／", "/")
    expr = expr.replace("（", "(").replace("）", ")")
    # Treat caret as exponent (common in LLM math). Python uses **.
    expr = expr.replace("^", "**")
    # Strip trailing punctuation that frequently appears at line ends.
    expr = expr.rstrip(" ,;.")
    expr = _insert_implicit_multiplication(expr)
    return expr


_NUM_RE = re.compile(
    r"(?:\d+\.\d*|\d*\.\d+|\d+)(?:[eE][+-]?\d+)?"
)


def _tokenize_math(expr: str) -> List[Tuple[str, str]]:
    """
    Tokenize a math expression into (kind, text) pairs.

    Supported kinds:
      - NUMBER
      - IDENT
      - OP (one of + - * / **)
      - LPAREN, RPAREN
    """
    expr = expr or ""
    i = 0
    tokens: List[Tuple[str, str]] = []
    while i < len(expr):
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue

        if expr.startswith("**", i):
            tokens.append(("OP", "**"))
            i += 2
            continue

        m_num = _NUM_RE.match(expr, i)
        if m_num:
            tokens.append(("NUMBER", m_num.group(0)))
            i = m_num.end()
            continue

        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < len(expr) and (expr[j].isalnum() or expr[j] == "_"):
                j += 1
            tokens.append(("IDENT", expr[i:j]))
            i = j
            continue

        if ch in "+-*/":
            tokens.append(("OP", ch))
            i += 1
            continue
        if ch == "(":
            tokens.append(("LPAREN", ch))
            i += 1
            continue
        if ch == ")":
            tokens.append(("RPAREN", ch))
            i += 1
            continue

        raise CanonicalBuildError(f"Unsupported character in expression: {ch!r} (expr={expr!r})")

    return tokens


def _insert_implicit_multiplication(expr: str) -> str:
    """
    Insert '*' where LLMs often omit it.

    Examples:
      - 3x1 -> 3*x1
      - 3 x1 -> 3*x1
      - (x1+1)x2 -> (x1+1)*x2
      - x1(x2+1) -> x1*(x2+1)
      - x1 x2 -> x1*x2
    """
    expr = (expr or "").strip()
    if not expr:
        return expr

    try:
        tokens = _tokenize_math(expr)
    except CanonicalBuildError:
        # If tokenization fails, don't try to be clever; let the parser raise.
        return expr

    out: List[str] = []
    prev_kind: Optional[str] = None

    def needs_mul(a: Optional[str], b: str) -> bool:
        if a is None:
            return False
        if a in ("NUMBER", "IDENT", "RPAREN") and b in ("NUMBER", "IDENT", "LPAREN"):
            return True
        return False

    for kind, text in tokens:
        if needs_mul(prev_kind, kind):
            out.append("*")
        out.append(text)
        prev_kind = kind

    return "".join(out)


def _normalize_constraint_text(text: str) -> str:
    s = (text or "").strip()
    s = _normalize_indexed_vars(s)
    # Drop leading bullets like "- " used in some outputs.
    s = re.sub(r"^\s*[-*]\s*", "", s)
    # Drop leading numbering like "1) " / "1. " / "(1) ".
    s = re.sub(r"^\s*(?:\(\d+\)|\d+[.)])\s*", "", s)
    # Drop an optional label prefix like "c1:" / "constraint_1:".
    for sep in (":", "："):
        if sep in s:
            _, right = s.split(sep, 1)
            if any(op in right for op in ("<=", ">=", "==", "=", "<", ">")):
                s = right.strip()
            break
    # Unicode operators / punctuation.
    s = s.replace("≤", "<=").replace("≦", "<=").replace("⩽", "<=").replace("﹤", "<")
    s = s.replace("≥", ">=").replace("≧", ">=").replace("⩾", ">=").replace("﹥", ">")
    s = s.replace("＝", "=").replace("﹦", "=")
    s = s.replace("＜", "<").replace("＞", ">")
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    s = s.replace("×", "*").replace("·", "*").replace("⋅", "*")
    s = s.replace("（", "(").replace("）", ")")
    # Treat strict inequalities as non-strict (LLMs often use < > loosely).
    s = re.sub(r"(?<!<)<(?![=])", "<=", s)
    s = re.sub(r"(?<!>)>(?![=])", ">=", s)
    # Collapse whitespace and trim trailing punctuation.
    s = re.sub(r"\s+", " ", s).strip()
    s = s.rstrip(" ,;.")
    return s


def _expand_chained_inequality(constraint: str) -> List[str]:
    s = _normalize_constraint_text(constraint)
    if not s:
        return []
    # Handle chained inequalities like: 0 <= x1 <= 10
    if s.count("<=") == 2 and all(op not in s for op in (">=", "==", "!=")):
        a, b, c = (p.strip() for p in s.split("<=", 2))
        return [f"{a} <= {b}", f"{b} <= {c}"]
    if s.count(">=") == 2 and all(op not in s for op in ("<=", "==", "!=")):
        a, b, c = (p.strip() for p in s.split(">=", 2))
        return [f"{a} >= {b}", f"{b} >= {c}"]
    return [s]


def _expand_grouped_var_bounds(lhs: str, op: str, rhs: str) -> Optional[List[str]]:
    # Expand "x1, x2 >= 0" into ["x1 >= 0", "x2 >= 0"] if lhs is a list of identifiers.
    parts = [p.strip() for p in re.split(r"[,，]", lhs) if p.strip()]
    if len(parts) <= 1:
        return None
    if not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", _normalize_indexed_vars(p)) for p in parts):
        return None
    rhs = rhs.strip()
    return [f"{_normalize_indexed_vars(p)} {op} {rhs}" for p in parts]


def _split_constraint_op(constraint: str) -> Tuple[str, str, str]:
    """
    Split a single (non-chained) constraint into (lhs, op, rhs).

    Assumes `constraint` contains exactly one comparison operator after
    preprocessing.
    """
    c = _normalize_constraint_text(constraint)
    if not c:
        raise CanonicalBuildError("Empty constraint")

    # Reject not-equal constraints explicitly (not supported).
    if "!=" in c or "≠" in c:
        raise CanonicalBuildError(f"Unsupported constraint operator != in: {constraint!r}")

    for op in ("<=", ">=", "=="):
        if op in c:
            lhs, rhs = c.split(op, 1)
            return lhs.strip(), op, rhs.strip()

    # Support single '=' as equality if not part of <= or >=.
    if "=" in c and "<=" not in c and ">=" not in c:
        lhs, rhs = c.split("=", 1)
        return lhs.strip(), "==", rhs.strip()

    raise CanonicalBuildError(f"Unsupported constraint format: {constraint!r}")


def _maybe_extract_var_type_hints(constraints: Sequence[str]) -> Dict[str, str]:
    """
    Extract weak variable type hints from informal lines like:
      - x1, x2 are integer
      - y are binary
    Returns mapping var_name -> {'I'|'B'}.
    """
    hints: Dict[str, str] = {}
    for raw in constraints:
        s = _normalize_indexed_vars((raw or "").strip().lower())
        if "are integer" in s or "is integer" in s or "integer" in s:
            vtype = "I"
        elif "are binary" in s or "is binary" in s or "binary" in s:
            vtype = "B"
        else:
            continue

        for name in _VAR_NAME_PATTERN.findall(raw):
            hints[_normalize_indexed_vars(name)] = vtype
    return hints


def _infer_variables_from_python_code(code: str) -> List[Dict[str, str]]:
    """
    Best-effort extraction of variable specs from proposer-provided code.

    Used only as a fallback when a model spec has no `###variables:` block.
    The code is parsed, never executed.
    """
    if not code or not code.strip():
        return []

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    def _kw_const_str(keywords: Sequence[ast.keyword], key: str) -> Optional[str]:
        for kw in keywords:
            if kw.arg != key:
                continue
            if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                return kw.value.value
        return None

    def _kw_const_num(keywords: Sequence[ast.keyword], key: str) -> Optional[str]:
        for kw in keywords:
            if kw.arg != key:
                continue
            if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                return str(kw.value.value)
        return None

    def _kw_vtype(keywords: Sequence[ast.keyword]) -> Optional[str]:
        for kw in keywords:
            if kw.arg != "vtype":
                continue
            # Expect something like GRB.INTEGER / GRB.BINARY / GRB.CONTINUOUS
            if isinstance(kw.value, ast.Attribute):
                attr = kw.value.attr.upper()
                if attr == "INTEGER":
                    return "I"
                if attr == "BINARY":
                    return "B"
                if attr == "CONTINUOUS":
                    return "C"
            return None
        return None

    specs: List[Dict[str, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        call = node.value
        if not isinstance(call.func, ast.Attribute) or call.func.attr != "addVar":
            continue

        # Assignment target name (x1 = model.addVar(...))
        target_name: Optional[str] = None
        if node.targets and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id

        name = _kw_const_str(call.keywords, "name") or target_name
        if not name:
            continue
        name = _normalize_indexed_vars(name)

        vtype = _kw_vtype(call.keywords) or "C"
        lb = _kw_const_num(call.keywords, "lb") or "None"
        ub = _kw_const_num(call.keywords, "ub") or "None"

        specs.append({"name": name, "type": vtype, "lb": lb, "ub": ub})

    # Deduplicate by name (keep first)
    seen: Set[str] = set()
    uniq: List[Dict[str, str]] = []
    for s in specs:
        if s["name"] in seen:
            continue
        seen.add(s["name"])
        uniq.append(s)
    return uniq


@dataclass(frozen=True)
class _Expr:
    value: Any
    degree: int  # 0=constant, 1=linear, 2=quadratic


_BUILTIN_NAMES = frozenset({"sum", "range", "len", "min", "max", "abs", "int", "float"})


def _collect_names_from_expr(expr: str) -> Set[str]:
    # For expressions with generator syntax, skip sanitization (it would crash).
    if _contains_generator_syntax(expr):
        clean = (expr or "").strip().rstrip(" ,;.")
    else:
        clean = _sanitize_math_expr(expr)
        clean = _strip_trailing_unknown_identifiers(clean, {})
    try:
        tree = ast.parse(clean, mode="eval")
    except SyntaxError:
        return {_normalize_indexed_vars(n) for n in _VAR_NAME_PATTERN.findall(clean)}

    # Collect loop variable names so we can exclude them.
    loop_vars: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.comprehension) and isinstance(node.target, ast.Name):
            loop_vars.add(node.target.id)

    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in _BUILTIN_NAMES and node.id not in loop_vars:
            names.add(_normalize_indexed_vars(node.id))
    return names


# ---------------------------------------------------------------------------
# Helpers for evaluating sum()/range() generator expressions
# ---------------------------------------------------------------------------
_MAX_LOOP_ITERATIONS = 10_000


def _const_int(node: ast.AST) -> int:
    """Extract a constant integer from an AST node."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_const_int(node.operand)
    raise CanonicalBuildError(f"Expected integer constant, got: {ast.dump(node)}")


def _extract_range_args(node: ast.AST) -> Tuple[int, int]:
    """Extract ``(start, stop)`` from ``range(stop)`` or ``range(start, stop)``."""
    if not isinstance(node, ast.Call):
        raise CanonicalBuildError("Loop iterable must be a range() call")
    func = node.func
    if not (isinstance(func, ast.Name) and func.id == "range"):
        raise CanonicalBuildError("Only range() is supported as loop iterable")
    args = node.args
    if len(args) == 1:
        return 0, _const_int(args[0])
    if len(args) == 2:
        return _const_int(args[0]), _const_int(args[1])
    raise CanonicalBuildError("range() supports 1 or 2 integer arguments")


def _eval_generator_sum(gen: ast.GeneratorExp, var_map: Dict[str, Any]) -> "_Expr":
    """
    Evaluate ``sum(expr for var in range(n))`` by expanding the loop.

    Only a single ``for`` clause without ``if`` filters is supported.
    """
    if len(gen.generators) != 1:
        raise CanonicalBuildError("Only single-loop generator expressions are supported in sum()")
    comp = gen.generators[0]
    if comp.ifs:
        raise CanonicalBuildError("Conditional filters in sum() generator are not supported")
    if not isinstance(comp.target, ast.Name):
        raise CanonicalBuildError("Loop variable must be a simple name")
    loop_var = comp.target.id

    start, stop = _extract_range_args(comp.iter)
    n_iters = stop - start
    if n_iters <= 0:
        return _Expr(0.0, 0)
    if n_iters > _MAX_LOOP_ITERATIONS:
        raise CanonicalBuildError(f"Loop too large: {n_iters} iterations (max {_MAX_LOOP_ITERATIONS})")

    accumulator = _Expr(0.0, 0)
    for i in range(start, stop):
        local_map = dict(var_map)
        local_map[loop_var] = float(i)
        term = _eval_ast(gen.elt, local_map)
        accumulator = _Expr(accumulator.value + term.value, max(accumulator.degree, term.degree))
    return accumulator


def _eval_ast(node: ast.AST, var_map: Dict[str, Any]) -> _Expr:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return _Expr(float(node.value), 0)

    if isinstance(node, ast.Name):
        name = _normalize_indexed_vars(node.id)
        if name not in var_map:
            raise CanonicalBuildError(f"Unknown variable: {name}")
        val = var_map[name]
        # Plain number (e.g. loop variable bound as constant) → degree 0
        if isinstance(val, (int, float)):
            return _Expr(float(val), 0)
        return _Expr(val, 1)

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _eval_ast(node.operand, var_map)
        if isinstance(node.op, ast.USub):
            return _Expr(-inner.value, inner.degree)
        return inner

    if isinstance(node, ast.BinOp):
        left = _eval_ast(node.left, var_map)
        right = _eval_ast(node.right, var_map)

        if isinstance(node.op, (ast.Add, ast.Sub)):
            deg = max(left.degree, right.degree)
            if isinstance(node.op, ast.Add):
                return _Expr(left.value + right.value, deg)
            return _Expr(left.value - right.value, deg)

        if isinstance(node.op, ast.Mult):
            deg = left.degree + right.degree
            if deg > 2:
                raise CanonicalBuildError("Only degree<=2 expressions are supported")
            return _Expr(left.value * right.value, deg)

        if isinstance(node.op, ast.Div):
            if right.degree != 0:
                raise CanonicalBuildError("Division by non-constant is not supported")
            denom = float(right.value)
            if abs(denom) < 1e-12:
                raise CanonicalBuildError("Division by zero")
            return _Expr(left.value * (1.0 / denom), left.degree)

        if isinstance(node.op, ast.Pow):
            if right.degree != 0:
                raise CanonicalBuildError("Exponent must be a constant")
            exp = float(right.value)
            if abs(exp - round(exp)) > 1e-9:
                raise CanonicalBuildError("Exponent must be an integer")
            exp_i = int(round(exp))
            if exp_i < 0 or exp_i > 2:
                raise CanonicalBuildError("Only exponents 0,1,2 are supported")

            base = left
            if exp_i == 0:
                return _Expr(1.0, 0)
            if exp_i == 1:
                return base
            # exp_i == 2
            deg = base.degree * 2
            if deg > 2:
                raise CanonicalBuildError("Only degree<=2 expressions are supported")
            return _Expr(base.value * base.value, deg)

        raise CanonicalBuildError(f"Unsupported operator: {ast.dump(node.op)}")

    if isinstance(node, ast.Expr):
        return _eval_ast(node.value, var_map)

    # --- Subscript: x[i] → resolve to flat variable name x{idx} ---
    if isinstance(node, ast.Subscript):
        if not isinstance(node.value, ast.Name):
            raise CanonicalBuildError(f"Subscript base must be a simple name: {ast.dump(node)}")
        base_name = node.value.id
        idx_expr = _eval_ast(node.slice, var_map)
        if idx_expr.degree != 0:
            raise CanonicalBuildError("Subscript index must evaluate to a constant")
        idx_val = int(round(float(idx_expr.value)))
        flat_name = f"{base_name}{idx_val}"
        if flat_name not in var_map:
            raise CanonicalBuildError(f"Unknown variable: {flat_name}")
        val = var_map[flat_name]
        if isinstance(val, (int, float)):
            return _Expr(float(val), 0)
        return _Expr(val, 1)

    # --- Call: only sum() with generator expression is allowed ---
    if isinstance(node, ast.Call):
        func = node.func
        if not (isinstance(func, ast.Name) and func.id == "sum"):
            raise CanonicalBuildError(
                f"Only sum() function calls are supported, got: {ast.dump(func)}"
            )
        if len(node.args) != 1 or node.keywords:
            raise CanonicalBuildError("sum() requires exactly one positional argument")
        arg = node.args[0]
        if isinstance(arg, ast.GeneratorExp):
            return _eval_generator_sum(arg, var_map)
        raise CanonicalBuildError("sum() argument must be a generator expression")

    # Disallow everything else (attributes, comparisons, etc.)
    raise CanonicalBuildError(f"Unsupported expression syntax: {ast.dump(node)}")


def _contains_generator_syntax(expr: str) -> bool:
    """Detect if an expression contains generator/comprehension syntax (e.g. ``for i in``)."""
    return bool(re.search(r"\bfor\s+\w+\s+in\s+", expr))


def _parse_expr(expr: str, var_map: Dict[str, Any]) -> _Expr:
    # Expressions with generator syntax (sum(... for i in range(...))) must NOT go
    # through _sanitize_math_expr / _tokenize_math which would choke on brackets,
    # 'for', 'in', etc.
    if _contains_generator_syntax(expr):
        clean = (expr or "").strip().rstrip(" ,;.")
    else:
        clean = _sanitize_math_expr(expr)
        clean = _strip_trailing_unknown_identifiers(clean, var_map)
    try:
        tree = ast.parse(clean, mode="eval")
    except SyntaxError as e:
        raise CanonicalBuildError(f"Failed to parse expression: {clean!r} ({e})") from e
    return _eval_ast(tree.body, var_map)


def _strip_trailing_unknown_identifiers(expr: str, var_map: Dict[str, Any]) -> str:
    """
    Heuristic cleanup: drop trailing unknown identifier tokens like unit markers.

    Examples:
      - "10 units" -> "10"
      - "10*kg" -> "10"

    Only removes identifiers that are:
      - not declared in var_map
      - and not a plausible variable name (x1, y2, or a single-letter name)
    """
    expr = (expr or "").strip()
    if not expr:
        return expr
    try:
        tokens = _tokenize_math(expr)
    except CanonicalBuildError:
        return expr

    while tokens and tokens[-1][0] == "IDENT":
        ident = _normalize_indexed_vars(tokens[-1][1])
        if ident in var_map:
            break
        if _IMPLICIT_VAR_NAME_PATTERN.match(ident):
            break
        # Drop the unknown identifier and an immediately preceding '*' if present.
        tokens.pop()
        if tokens and tokens[-1] == ("OP", "*"):
            tokens.pop()

    # Also drop a trailing parenthetical "(units)" / "(kg)" group if it contains
    # only unknown identifiers (common for inline unit markers / comments).
    while tokens and tokens[-1][0] == "RPAREN":
        depth = 0
        j = len(tokens) - 1
        while j >= 0:
            kind, _ = tokens[j]
            if kind == "RPAREN":
                depth += 1
            elif kind == "LPAREN":
                depth -= 1
                if depth == 0:
                    break
            j -= 1
        if j < 0:
            break

        inner = tokens[j + 1 : -1]
        if not inner:
            strip_group = True
        else:
            # If the group looks like a real expression, keep it.
            if any(k in ("OP", "LPAREN", "RPAREN", "NUMBER") for k, _ in inner):
                strip_group = False
            else:
                strip_group = True
                for k, t in inner:
                    if k != "IDENT":
                        strip_group = False
                        break
                    ident = _normalize_indexed_vars(t)
                    if ident in var_map or _IMPLICIT_VAR_NAME_PATTERN.match(ident):
                        strip_group = False
                        break

        if not strip_group:
            break

        tokens = tokens[:j]
        if tokens and tokens[-1] == ("OP", "*"):
            tokens.pop()

    return "".join(t[1] for t in tokens).strip()


def canonical_build_and_solve(
    parsed: Dict[str, Any],
    timeout_s: int = 10,
) -> CanonicalSolveResult:
    """
    Build and solve a problem from parsed proposer fields (canonical oracle).

    Returns:
        CanonicalSolveResult with OPTIMAL objective_value on success.
    """
    backend = "gurobi"
    gp = None  # type: ignore[assignment]
    GRB = None  # type: ignore[assignment]
    cp = None  # type: ignore[assignment]
    COPT = None  # type: ignore[assignment]

    # Prefer Gurobi (fast, mature) but allow COPT as a fallback when gurobipy is unavailable.
    try:
        import gurobipy as gp  # type: ignore[no-redef]
        from gurobipy import GRB  # type: ignore[no-redef]
    except Exception as gurobi_e:
        try:
            import coptpy as cp  # type: ignore[no-redef]
            from coptpy import COPT  # type: ignore[no-redef]
            backend = "copt"
        except Exception as copt_e:
            return CanonicalSolveResult(
                success=False,
                objective_value=None,
                status="NO_SOLVER",
                error_message=f"No canonical solver backend available. gurobipy error: {gurobi_e}; coptpy error: {copt_e}",
            )

    sense_raw = (parsed.get("sense") or "").strip().lower()
    if sense_raw.startswith("min"):
        sense = "min"
    elif sense_raw.startswith("max"):
        sense = "max"
    else:
        return CanonicalSolveResult(
            success=False,
            objective_value=None,
            status="PARSE_ERROR",
            error_message=f"Invalid sense: {sense_raw!r}",
        )

    objective = _normalize_objective_text(parsed.get("objective") or "")
    constraints_in = parsed.get("constraints") or []
    if not isinstance(constraints_in, list):
        constraints_in = [str(constraints_in)]

    # Expand constraints into atomic comparisons (handles chained inequalities,
    # comma-separated constraints, etc.).
    constraints: List[str] = []
    for raw in constraints_in:
        for c in _expand_chained_inequality(raw):
            c = c.strip()
            if not c:
                continue
            # If there are multiple comparison operators, attempt to split on common separators.
            op_count = c.count("<=") + c.count(">=") + c.count("==") + len(
                re.findall(r"(?<![<>!=])=(?![=])", c)
            )
            if op_count > 1 and ("," in c or "，" in c or re.search(r"\band\b", c, flags=re.IGNORECASE)):
                parts = re.split(r"[,，]|\band\b", c, flags=re.IGNORECASE)
                parts = [p.strip() for p in parts if p and p.strip()]
                if parts and all(any(op in p for op in ("<=", ">=", "==", "=")) for p in parts):
                    constraints.extend(parts)
                    continue
            # Expand grouped bounds like "x1, x2 >= 0".
            try:
                lhs, op, rhs = _split_constraint_op(c)
                expanded = _expand_grouped_var_bounds(lhs, op, rhs)
                if expanded:
                    constraints.extend(expanded)
                    continue
            except CanonicalBuildError:
                pass
            constraints.append(c)

    # Variable specs: prefer explicit ###variables, then infer from code, then infer from expressions.
    var_specs: List[Dict[str, str]] = []
    raw_specs = parsed.get("variables") or []
    if isinstance(raw_specs, list) and raw_specs:
        for v in raw_specs:
            if isinstance(v, dict) and v.get("name"):
                var_specs.append(
                    {
                        "name": _normalize_indexed_vars(str(v.get("name"))),
                        "type": str(v.get("type", "C")),
                        "lb": str(v.get("lb", "None")),
                        "ub": str(v.get("ub", "None")),
                    }
                )

    if not var_specs:
        code = parsed.get("code") or ""
        var_specs = _infer_variables_from_python_code(code)

    name_hints = _maybe_extract_var_type_hints(constraints)

    # Determine all variable names referenced by objective/constraints (for completeness).
    names: Set[str] = set()
    names |= _collect_names_from_expr(objective)
    for c in constraints:
        try:
            lhs, _, rhs = _split_constraint_op(c)
            names |= _collect_names_from_expr(lhs)
            names |= _collect_names_from_expr(rhs)
        except CanonicalBuildError:
            # Ignore non-constraint lines (may be metadata like integrality).
            continue

    explicit_var_block = bool(raw_specs)
    spec_by_name: Dict[str, Dict[str, str]] = {s["name"]: s for s in var_specs if s.get("name")}

    # If the proposer provided an explicit ###variables block, treat it as authoritative:
    # any variable referenced by objective/constraints must be declared.
    if explicit_var_block:
        missing = sorted(n for n in names if n not in spec_by_name)
        # Allow array base names: if "x" is missing but "x0", "x1", … exist,
        # it is a valid array-style reference (e.g. from ``x[i]`` in a sum).
        truly_missing = []
        for n in missing:
            if any(v.startswith(n) and len(v) > len(n) and v[len(n):].isdigit() for v in spec_by_name):
                continue
            truly_missing.append(n)
        if truly_missing:
            return CanonicalSolveResult(
                success=False,
                objective_value=None,
                status="VAR_ERROR",
                error_message=f"Undeclared variables referenced: {', '.join(truly_missing)}",
            )
    else:
        # Without an explicit variable block, only allow common short variable names to
        # avoid accidentally treating units/words as variables (e.g., 'units', 'dollars').
        filtered = {n for n in names if _IMPLICIT_VAR_NAME_PATTERN.match(n)}
        for n in sorted(filtered):
            if n not in spec_by_name:
                spec_by_name[n] = {"name": n, "type": name_hints.get(n, "C"), "lb": "None", "ub": "None"}

    # Build canonical model.
    try:
        if backend == "gurobi":
            m = gp.Model("canonical_oracle")
            m.Params.OutputFlag = 0
            m.Params.TimeLimit = max(1, int(timeout_s))
            # Allow non-convex quadratic objectives when present.
            m.Params.NonConvex = 2
        else:
            env = cp.Envr()
            m = env.createModel("canonical_oracle")
            tlim = max(1, int(timeout_s))
            try:
                m.setParam(COPT.Param.TimeLimit, tlim)
            except Exception:
                try:
                    m.setParam("TimeLimit", tlim)
                except Exception:
                    pass
            try:
                m.setParam(COPT.Param.Logging, 0)
            except Exception:
                try:
                    m.setParam("Logging", 0)
                except Exception:
                    pass
    except Exception as e:
        return CanonicalSolveResult(
            success=False,
            objective_value=None,
            status="SOLVER_INIT_ERROR",
            error_message=str(e),
        )

    def _parse_vtype(vtype: str) -> str:
        t = (vtype or "C").strip().upper()
        if t in ("C", "CONTINUOUS"):
            return GRB.CONTINUOUS if backend == "gurobi" else COPT.CONTINUOUS
        if t in ("I", "INTEGER", "INT"):
            return GRB.INTEGER if backend == "gurobi" else COPT.INTEGER
        if t in ("B", "BINARY", "BIN"):
            return GRB.BINARY if backend == "gurobi" else COPT.BINARY
        raise CanonicalBuildError(f"Invalid variable type: {vtype!r}")

    def _parse_bound(raw: str, is_lb: bool) -> float:
        inf = GRB.INFINITY if backend == "gurobi" else float(COPT.INFINITY)
        if raw is None:
            return -inf if is_lb else inf
        s = str(raw).strip()
        if not s or s.lower() in ("none", "null"):
            return -inf if is_lb else inf
        if s.lower() in ("inf", "+inf", "infty", "infinity"):
            return inf
        if s.lower() in ("-inf", "-infty", "-infinity"):
            return -inf
        return float(s)

    var_map: Dict[str, Any] = {}
    for name, spec in sorted(spec_by_name.items()):
        try:
            vtype = _parse_vtype(spec.get("type", "C"))
            lb = _parse_bound(spec.get("lb", "None"), is_lb=True)
            ub = _parse_bound(spec.get("ub", "None"), is_lb=False)
            if backend == "gurobi":
                inf = GRB.INFINITY
                binary = GRB.BINARY
            else:
                inf = float(COPT.INFINITY)
                binary = COPT.BINARY

            if vtype == binary:
                if lb == -inf:
                    lb = 0.0
                if ub == inf:
                    ub = 1.0
                if lb < 0.0 or ub > 1.0:
                    raise CanonicalBuildError(f"Binary bounds must be within [0, 1] for {name}: lb={lb} ub={ub}")
            if ub < lb:
                raise CanonicalBuildError(f"Invalid bounds for {name}: lb={lb} ub={ub}")
            var_map[name] = m.addVar(lb=lb, ub=ub, vtype=vtype, name=name)
        except Exception as e:
            return CanonicalSolveResult(
                success=False,
                objective_value=None,
                status="VAR_ERROR",
                error_message=str(e),
            )

    # Objective (allow degree <= 2).
    try:
        obj_expr = _parse_expr(objective, var_map)
        if obj_expr.degree > 2:
            raise CanonicalBuildError("Objective degree > 2 is not supported")
        if backend == "gurobi":
            m.setObjective(obj_expr.value, GRB.MINIMIZE if sense == "min" else GRB.MAXIMIZE)
        else:
            m.setObjective(obj_expr.value, COPT.MINIMIZE if sense == "min" else COPT.MAXIMIZE)
    except Exception as e:
        return CanonicalSolveResult(
            success=False,
            objective_value=None,
            status="OBJ_ERROR",
            error_message=str(e),
        )

    # Constraints (require linear).
    for raw_c in constraints:
        try:
            lhs_s, op, rhs_s = _split_constraint_op(raw_c)
        except CanonicalBuildError:
            # Skip lines that aren't valid constraints (e.g., "x1,x2 are integer").
            continue

        try:
            lhs = _parse_expr(lhs_s, var_map)
            rhs = _parse_expr(rhs_s, var_map)
            if lhs.degree > 1 or rhs.degree > 1:
                raise CanonicalBuildError("Quadratic constraints are not supported (must be linear)")
            if op == "<=":
                m.addConstr(lhs.value <= rhs.value)
            elif op == ">=":
                m.addConstr(lhs.value >= rhs.value)
            else:  # ==
                m.addConstr(lhs.value == rhs.value)
        except Exception as e:
            return CanonicalSolveResult(
                success=False,
                objective_value=None,
                status="CONSTR_ERROR",
                error_message=f"{e} (constraint={raw_c!r})",
            )

    try:
        if backend == "gurobi":
            m.optimize()
        else:
            if hasattr(m, "solve"):
                m.solve()
            else:
                m.optimize()
    except Exception as e:
        return CanonicalSolveResult(
            success=False,
            objective_value=None,
            status="SOLVE_ERROR",
            error_message=str(e),
        )

    if backend == "gurobi":
        status_code = int(getattr(m, "Status", -1))
        if status_code == GRB.OPTIMAL:
            return CanonicalSolveResult(success=True, objective_value=float(m.ObjVal), status="OPTIMAL")
        if status_code == GRB.INFEASIBLE:
            return CanonicalSolveResult(
                success=False, objective_value=None, status="INFEASIBLE", error_message="Infeasible"
            )
        if status_code == GRB.UNBOUNDED:
            return CanonicalSolveResult(
                success=False, objective_value=None, status="UNBOUNDED", error_message="Unbounded"
            )
    else:
        status_code = int(getattr(m, "status", getattr(m, "Status", -1)))
        if status_code == getattr(COPT, "OPTIMAL", -999999):
            # Retrieve objective value from the COPT model.
            obj: Optional[float] = None
            for attr in ("objval", "objVal", "ObjVal"):
                if hasattr(m, attr):
                    try:
                        obj = float(getattr(m, attr))
                        break
                    except Exception:
                        obj = None
            if obj is None:
                for meth in ("getObjVal", "getObjValue"):
                    if hasattr(m, meth):
                        try:
                            obj = float(getattr(m, meth)())
                            break
                        except Exception:
                            obj = None
            if obj is None:
                try:
                    obj = float(m.getInfo(COPT.Info.ObjVal))
                except Exception:
                    obj = None
            if obj is None:
                return CanonicalSolveResult(
                    success=False,
                    objective_value=None,
                    status="OBJ_ERROR",
                    error_message="Solved but could not retrieve objective value",
                )
            return CanonicalSolveResult(success=True, objective_value=obj, status="OPTIMAL")

        if status_code == getattr(COPT, "INFEASIBLE", -999999):
            return CanonicalSolveResult(
                success=False, objective_value=None, status="INFEASIBLE", error_message="Infeasible"
            )
        if status_code == getattr(COPT, "UNBOUNDED", -999999):
            return CanonicalSolveResult(
                success=False, objective_value=None, status="UNBOUNDED", error_message="Unbounded"
            )

    return CanonicalSolveResult(
        success=False,
        objective_value=None,
        status=f"STATUS_{status_code}",
        error_message=f"Non-optimal solve status: {status_code}",
    )

