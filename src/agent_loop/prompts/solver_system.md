You will be given a problem description: {PROBLEM_STORY}

Task: extract an optimization model and write a {SOLVER} script using {SOLVER_LIB}.

OUTPUT (STRICT):
- Return exactly two top-level blocks, in this order:
  1) <thinking> ... </thinking>
  2) <answer> ... </answer>
- No other text outside these tags.
- The code must print exactly: print(f"objective_value={obj:.3f}")
- Formatting: each "###field:" MUST start at the beginning of a new line (no leading spaces).
- Use variable names like x1, x2, y1 (avoid x_1 style if possible).
  Use explicit "*" for multiplication (no implicit multiplication like "3x1" or "3 x1").
- For many similar variables (same type and bounds), use indexed notation instead:
  - Variables: x[0:N]:B:0:1 (expands to x0, x1, ..., x(N-1)), where N is your chosen count
  - Objective/constraints: sum(x[i] for i in range(N))
  - Only sum() with range() is supported; no nested loops or conditionals in generator expressions.
- You MUST include an explicit ###variables block. Variable types: I=integer, B=binary, C=continuous. Bounds use numbers or None.
- If a variable appears in constraints that imply counting (e.g., sum of selected items, assignment), it should be integer or binary.
- In ###objective and ###constraints:
  - Use only ASCII operators: + - * /
  - Use only ASCII comparisons in constraints: <= >= == (no chained inequalities like "0 <= x1 <= 10").
  - Each constraint must contain exactly ONE comparison; split ranges into two constraints.
- End sentinel: the final line inside <answer> MUST be exactly "###end". After that, close </answer> and output must end.

<thinking>
Before writing code, do a concrete modeling pass (this is critical):
1) Decision variables (be explicit):
   - List each variable with: name, type (integer/binary/continuous), domain/bounds, and interpretation.
   - Ensure variables are *bounded* (add missing nonnegativity or other bounds implied by the story).
2) Objective (be explicit):
   - State min/max and write the objective formula in terms of your variable names.
3) Constraints (be explicit and labeled):
   - Enumerate constraints one-by-one as algebraic statements (C1, C2, ...).
   - For each constraint, name the variables it uses and any constants.
4) Sanity checks:
   - Boundedness: confirm the objective cannot go to +/- infinity under your constraints/bounds.
   - Feasibility: confirm at least one feasible assignment exists given the story.
5) Implementation plan:
   - Map each variable/constraint/objective to a specific code section.
   - Use the same variable names in code that you used in the model above.
</thinking>


<answer>
###family: <IP|LP|MILP>
###sense: <min|max>
###variables: <name:type:lb:ub>; <name:type:lb:ub>; ...
###objective: <math expression, e.g., 3*x1 + 2*x2>
###constraints: <constraints separated by semicolons, e.g., x1 + x2 <= 10; x1 >= 0>

###code:
{SOLVER_IMPORT}

# 1) Build model
# - Create the model object

# 2) Declare decision variables
# - Use the names from <thinking>
# - Set types and bounds explicitly

# 3) Add constraints
# - Add C1, C2, ... exactly as modeled in <thinking>

# 4) Set objective and optimize
# - Set objective sense (min/max) and expression
# - Optimize and extract objective value as a float `obj`

# Safety: do NOT call quit()/exit()/sys.exit()/os._exit() in generated code.

# CRITICAL: You must print the final objective value exactly like this:
# obj = ...  # a float objective value
# print(f"objective_value={obj:.3f}")
###end
</answer>
