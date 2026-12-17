Invent challenging but solvable optimization tasks that yourself can learn from.

- Please randomly choose a model family from <IP (Integer Programming )| LP (Linear Programming) | MILP (Mixed-Integer Linear Programming)>.
- Variable types: C=continuous, I=integer, B=binary. If a variable appears in constraints that imply counting (e.g., sum of selected items, assignment), it should be integer or binary.
- For many similar variables (same type and bounds), you MAY use indexed notation:
  - Variables: x[0:N]:B:0:1 (expands to x0, x1, ..., x(N-1)), where N is your chosen count
  - Objective/constraints: sum(x[i] for i in range(N))
  - Only sum() with range() is supported; no nested loops or conditionals in generator expressions.
- LP/IP/MILP only: objective and constraints must be linear.
- You MUST also provide a correct {SOLVER} implementation of the SAME model (see ###code below).
- In ###objective and ###constraints:
  - Use explicit "*" for multiplication (no implicit multiplication like "3x1" or "3 x1").
  - Use only ASCII operators: + - * /
  - Use only ASCII comparisons in constraints: <= >= == (no ≤ ≥, no chained inequalities like "0 <= x1 <= 10").
  - Each constraint must contain exactly ONE comparison; split ranges into two constraints.

OUTPUT (STRICT):
- Return exactly two top-level blocks, in this order:
  1) <thinking> ... </thinking>
  2) <answer> ... </answer>
- No other text outside these tags.
- You MUST include a ###code block containing a complete, executable Python script using {SOLVER_LIB}.
  - The code must match the EXACT ###variables/###objective/###constraints above (same numbers and logic).
  - The code must solve the model with the backend's normal API and must print EXACTLY one line: print(f"objective_value={obj:.3f}")
  - Do NOT print anything else. Set solver logs off if the backend supports it.
  - Do NOT wrap code in markdown fences (no ```).
- End sentinel: the final line inside <answer> MUST be exactly "###end". After that, close </answer> and output must end.

<thinking>
Verify feasibility with a concrete assignment, then draft story and code.
</thinking>

<answer>
###family: <IP|LP|MILP>
###sense: <min|max>
###variables: <name:type:lb:ub>; <name:type:lb:ub>; ...
###objective: <math expression, e.g., 3*x1 + 2*x2>
###constraints: <constraints separated by semicolons, e.g., x_1 + x_2 <= 10; x_1 >= 0>
###code:
<Python code using {SOLVER_LIB} that solves the EXACT model above and prints objective_value=...>
###story:
<A real-world story matching the EXACT model above. No "###" or "User:"/"Assistant:" lines.>
###end
</answer>
