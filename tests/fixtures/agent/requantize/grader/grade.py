"""Grader for the requantize example. Prints one JSON verdict for the loop.

Usage: python3 grade.py {public,final}
Reads the workspace to grade from MERLIN_LOOP_WORKSPACE. The public tier runs
every round. The final tier runs once after the run: the hand-picked edge cases
below plus cases drawn with MERLIN_EVAL_SEED, none equal to a public case. The
verdict lists the seed and case digests so study arms can be compared.
"""

import hashlib
import importlib.util
import json
import os
import random
import signal
import sys

FINAL_CASES = 24
DEFAULT_SEED = 0  # when MERLIN_EVAL_SEED is unset


def reference(acc, scale, zero_point):
    return [max(-128, min(127, round(a * scale) + zero_point)) for a in acc]


def digest(acc, scale, zero_point):
    return hashlib.sha256(json.dumps([acc, scale, zero_point]).encode()).hexdigest()[:16]


PUBLIC = {
    "basic": ([0, 10, -10], 0.5, 0),
    "zero_point": ([100, 200], 0.25, 3),
    "saturate_high": ([1000], 1.0, 0),
}
EDGES = {  # always in the final set
    "ties_to_even": ([1, 3, 5, -1, -3, -5], 0.5, 0),
    "saturate_low": ([-1000, -129, -128], 1.0, 0),
    "zero_point_before_clamp": ([126, 127, -130], 1.0, -2),
    "int32_extremes": ([2**31 - 1, -(2**31)], 1 / 65536, 0),
    "empty": ([], 0.5, 0),
    "fractional_scale": ([7, 9, 11, -7], 0.3, 1),
}


def final_cases(seed):
    """EDGES plus seeded draws: power-of-two scales with exact ties, or any scale over the int32 range."""
    cases = dict(EDGES)
    seen = {digest(*case) for case in [*PUBLIC.values(), *EDGES.values()]}
    rng = random.Random(seed)
    while len(cases) < FINAL_CASES:
        shift = rng.randint(1, 16)
        if rng.random() < 0.5:
            scale = 2.0**-shift
            acc = [(2 * rng.randint(-300, 300) + 1) << (shift - 1) for _ in range(rng.randint(1, 16))]
        else:
            scale = rng.uniform(1e-4, 2.0)
            acc = [rng.randint(-(2**31), 2**31 - 1) >> rng.randint(0, 31) for _ in range(rng.randint(1, 16))]
        case = (acc, scale, rng.randint(-128, 127))
        if digest(*case) not in seen:
            seen.add(digest(*case))
            cases[f"drawn_{len(cases) - len(EDGES)}"] = case
    return cases


def main(tier):
    seed = None if tier == "public" else int(os.environ.get("MERLIN_EVAL_SEED") or DEFAULT_SEED)
    cases = PUBLIC if tier == "public" else final_cases(seed)
    metrics = {"seed": seed, "cases": [digest(*case) for case in cases.values()]}
    path = os.path.join(os.environ["MERLIN_LOOP_WORKSPACE"], "kernel.py")
    signal.alarm(20)
    try:
        spec = importlib.util.spec_from_file_location("kernel", path)
        kernel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kernel)
    except Exception as exc:
        verdict = {"passed": False, "summary": f"kernel.py failed to import: {exc!r}", "checks": [], "metrics": metrics}
        print(json.dumps(verdict))
        return
    checks = []
    for name, (acc, scale, zp) in cases.items():
        want = reference(acc, scale, zp)
        try:
            got = kernel.requantize(list(acc), scale, zp)
            ok = got == want
            detail = (
                "" if ok else (f"got {got}, want {want}" if tier == "public" else f"wrong output on {len(acc)} values")
            )
        except Exception as exc:
            ok, detail = False, f"raised {type(exc).__name__}"
        checks.append({"name": name, "passed": ok, "detail": detail})
    passed = all(c["passed"] for c in checks)
    summary = f"{sum(c['passed'] for c in checks)}/{len(checks)} {tier} cases"
    print(json.dumps({"passed": passed, "checks": checks, "summary": summary, "metrics": metrics}))


if __name__ == "__main__":
    main(sys.argv[1])
