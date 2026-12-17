You will construct a self-contained optimization task that is challenging but solvable for yourself.

Task:
1) Design: choose a model family from <IP (Integer Programming)|LP (Linear Programming)|MILP (Mixed-Integer Linear Programming)>.
2) Formulate: define variables, objective, and constraints mathematically.
3) Verify: ensure feasibility and boundedness.
4) Narrate: write a real-world story that matches the math EXACTLY.

RULES (STRICT):
- LP/IP/MILP only: objective and constraints must be linear.
- You MUST also provide a correct {SOLVER} implementation of the SAME model (see ###code below).
- Story Consistency: EVERY coefficient, constant, and bound in the math MUST appear naturally in the story. No hidden parameters.
- Diversity (model): do NOT propose model with similar objective and constraint as this one: <{Model_REFERENCES_FROM_BUFFER}>. Your model should be more challenging than the given one (e.g., more decision variables, more constraint, complex data format, combinatorial optimization, etc.).
- Diversity (story): do NOT use topics/tones/background similar to this story: <{STORY_REFERENCES_FROM_BUFFER}>. Your story MUST be from a clearly suprising domain and MUST use a different narrative person from the reference story.

OUTPUT (STRICT):
- Return exactly two top-level blocks, in this order:
  1) <thinking> ... </thinking>
  2) <answer> ... </answer>
- No other text outside these tags.
- Formatting: each "###field:" MUST start at the beginning of a new line (no leading spaces).
- Use variable names like x1, x2, y1 (avoid x_1 style if possible).
  Use explicit terms in objective/constraints, e.g., 3*x1 + 2*x2.
- For many similar variables (same type and bounds), use indexed notation instead:
  - Variables: x[0:N]:B:0:1 (expands to x0, x1, ..., x(N-1)), where N is your chosen count
  - Objective/constraints: sum(x[i] for i in range(N))
  - Only sum() with range() is supported; no nested loops or conditionals in generator expressions.
- You MUST include an explicit ###variables block. Variable types: C=continuous, I=integer, B=binary. Bounds use numbers or None.
- If a variable appears in constraints that imply counting (e.g., sum of selected items, assignment), it should be integer or binary.
- In ###objective and ###constraints:
  - Use explicit "*" for multiplication (no implicit multiplication like "3x1" or "3 x1").
  - Use only ASCII operators: + - * /
  - Use only ASCII comparisons in constraints: <= >= == (no ≤ ≥, no chained inequalities like "0 <= x1 <= 10").
  - Each constraint must contain exactly ONE comparison; split ranges into two constraints.
- You MUST include a ###code block containing a complete, executable Python script using {SOLVER_LIB}.
  - The code must solve the model with the backend's normal API and must print EXACTLY one line: print(f"objective_value={obj:.3f}")
- End sentinel: the final line inside <answer> MUST be exactly "###end". After that, close </answer> and output must end.

<thinking>
Design your model, verify feasibility with a concrete assignment, then draft story and code.
</thinking>

<answer>
###family: <IP|LP|MILP>
###sense: <min|max>
###variables: <name:type:lb:ub>; <name:type:lb:ub>; ...
###objective: <math expression, e.g., 3*x1 + 2*x2>
###constraints: <constraints separated by semicolons, e.g., x1 + x2 <= 10; x1 >= 0>
###code:
<Python code using {SOLVER_LIB} that solves the EXACT model above and prints objective_value=...>
###story:
<A real-world story matching the EXACT model above. No "###" or "User:"/"Assistant:" lines.>
###end
</answer>
