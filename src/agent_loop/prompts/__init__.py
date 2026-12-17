"""
Prompts for proposer and solver agents.
"""
from pathlib import Path


def _get_solver_import(solver: str) -> str:
    """Get the import statement for the specified solver."""
    solver_lower = solver.lower()
    if solver_lower == "gurobi":
        return "from gurobipy import *"
    elif solver_lower == "cplex":
        return "from docplex.mp.model import Model"
    elif solver_lower == "ortools":
        return "from ortools.linear_solver import pywraplp"
    elif solver_lower == "copt":
        # COPT's python API is exposed via coptpy.
        return "import coptpy as cp\nfrom coptpy import COPT"
    elif solver_lower == "scip":
        return "from pyscipopt import Model, quicksum"
    else:
        return f"# Import for {solver}"

def _get_solver_lib(solver: str) -> str:
    """Get the python module name for the specified solver."""
    solver = solver.replace(" ", "")
    solver_lower = solver.lower()
    if solver_lower == "gurobi":
        return "gurobipy"
    elif solver_lower == "cplex":
        return "docplex"
    elif solver_lower == "ortools":
        return "ortools"
    elif solver_lower == "copt":
        return "coptpy"
    elif solver_lower == "scip":
        return "pyscipopt"
    return solver_lower


def _get_solver_display_name(solver: str) -> str:
    """Get the user-facing solver display name."""
    solver_lower = solver.lower()
    if solver_lower == "ortools":
        return "OR-Tools"
    if solver_lower == "copt":
        return "COPT"
    if solver_lower == "scip":
        return "SCIP"
    return solver.capitalize()


# Export prompt file paths
PROMPTS_DIR = Path(__file__).parent

proposer_system = PROMPTS_DIR / "proposer_system.md"
seed_proposer = PROMPTS_DIR / "seed_proposer.md"
solver_system = PROMPTS_DIR / "solver_system.md"


def load_proposer_prompt(solver: str = "gurobi") -> str:
    """Load proposer system prompt from markdown file (with references)."""
    with open(proposer_system, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    # Replace solver placeholder
    solver_name = _get_solver_display_name(solver)
    content = content.replace("{SOLVER}", solver_name)
    content = content.replace("{SOLVER_LIB}", _get_solver_lib(solver))
    content = content.replace("{SOLVER_IMPORT}", _get_solver_import(solver))
    return content


def load_seed_proposer_prompt(solver: str = "gurobi") -> str:
    """Load seed proposer prompt from markdown file (no references)."""
    with open(seed_proposer, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    # Replace solver placeholder
    solver_name = _get_solver_display_name(solver)
    content = content.replace("{SOLVER}", solver_name)
    content = content.replace("{SOLVER_LIB}", _get_solver_lib(solver))
    content = content.replace("{SOLVER_IMPORT}", _get_solver_import(solver))
    return content


def load_solver_prompt(solver: str = "gurobi") -> str:
    """Load the solver prompt template (contains a {PROBLEM_STORY} placeholder)."""
    with open(solver_system, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    solver_name = _get_solver_display_name(solver)
    content = content.replace("{SOLVER}", solver_name)
    content = content.replace("{SOLVER_LIB}", _get_solver_lib(solver))
    content = content.replace("{SOLVER_IMPORT}", _get_solver_import(solver))
    return content


def build_solver_query(description: str, solver: str = "gurobi") -> str:
    """Build the full solver user prompt for a natural-language problem description."""
    return load_solver_prompt(solver=solver).replace("{PROBLEM_STORY}", description)


def build_proposer_query(model_refs: str, story_refs: str, solver: str = "gurobi") -> str:
    """
    Build the full proposer user prompt with reference injections.
    """
    template = load_proposer_prompt(solver=solver)
    return (template
            .replace("{Model_REFERENCES_FROM_BUFFER}", model_refs)
            .replace("{STORY_REFERENCES_FROM_BUFFER}", story_refs))


__all__ = [
    "proposer_system",
    "seed_proposer",
    "solver_system",
    "PROMPTS_DIR",
    "load_proposer_prompt",
    "load_seed_proposer_prompt",
    "load_solver_prompt",
    "build_solver_query",
    "build_proposer_query",
]
