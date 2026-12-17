import math
import random


def structural_counts(parsed):
    from grpo_plugin import (_extract_declared_variables, _extract_var_tokens,
                             _expand_atomic_constraints, _normalize_constraint_text)
    declared, _ = _extract_declared_variables(parsed)
    constraints = []
    active = _extract_var_tokens(parsed.get('objective', '')) & declared
    for c in _expand_atomic_constraints(parsed.get('constraints', [])):
        norm = _normalize_constraint_text(c)
        used = _extract_var_tokens(norm) & declared
        if used:
            constraints.append(norm)
            active |= used
    return {'n_vars': len(active), 'n_cons': len(set(constraints))}


def sample_solver_problems(new_problems, buffer, target_count, rng=None):
    rng = rng or random
    weight = {'easy': .2, 'medium': .3, 'hard': .5}

    def eligible(pool):
        return [p for p in pool if p.get('valid') and p.get('difficulty_category') in weight
                and p.get('solve_rate') is not None and 0 < p['solve_rate'] < 1
                and math.isfinite(float(p.get('objective_value', float('nan'))))
                and ((p.get('parsed') or {}).get('description') or p.get('description'))]

    def draw(pool, n):
        if not pool:
            raise RuntimeError('No informative pre-scored self-play problems; cannot train paper curriculum')
        # Prefer distinct questions. A small frontier can still supply the exact
        # prompt budget through weighted replay, with the repeat count logged.
        left = list(pool)
        out = []
        while left and len(out) < n:
            selected = rng.choices(range(len(left)), weights=[weight[p['difficulty_category']] for p in left])[0]
            out.append(left.pop(selected))
        if len(out) < n:
            out += rng.choices(pool, weights=[weight[p['difficulty_category']] for p in pool], k=n-len(out))
        return out

    new_pool, buffer_pool = eligible(new_problems), eligible(buffer)
    n_new = int(target_count * .8)
    n_buffer = target_count - n_new
    # B_t includes newly admitted questions, as in Algorithm 1.
    selected = draw(new_pool, n_new) + draw(buffer_pool, n_buffer)
    print(f'[PaperSampling] new={n_new} replay={n_buffer} total={len(selected)} '
          f'unique={len({p["problem_id"] for p in selected})}', flush=True)
    rng.shuffle(selected)
    return selected
