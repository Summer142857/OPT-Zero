"""Run the canonical mathematical model verifier in its own Python process."""
from dataclasses import asdict
import json
import subprocess
import sys
from .canonical_solver import CanonicalSolveResult, canonical_build_and_solve


def solve_isolated(parsed, timeout_s=60):
    try:
        result = subprocess.run([sys.executable, '-m', 'src.env.canonical_worker'],
                                input=json.dumps({'parsed': parsed, 'timeout': timeout_s}),
                                text=True, capture_output=True, timeout=timeout_s)
        if result.returncode != 0:
            return CanonicalSolveResult(False, None, 'WORKER_ERROR', result.stderr[-2000:])
        payload = next(x[len('CANONICAL_RESULT='):] for x in reversed(result.stdout.splitlines())
                       if x.startswith('CANONICAL_RESULT='))
        return CanonicalSolveResult(**json.loads(payload))
    except subprocess.TimeoutExpired:
        return CanonicalSolveResult(False, None, 'TIMEOUT', f'Canonical subprocess exceeded {timeout_s}s')
    except Exception as exc:
        return CanonicalSolveResult(False, None, 'WORKER_ERROR', str(exc))


if __name__ == '__main__':
    request = json.load(sys.stdin)
    value = canonical_build_and_solve(request['parsed'], timeout_s=request['timeout'])
    print('CANONICAL_RESULT='+json.dumps(asdict(value)))
