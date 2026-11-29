"""Grade gemmini_matmul against the Gemmini design's own reference.

    {python} grade.py public|hidden

The public tier uses the matrix cases the design declares (`app.py`); the hidden
tier adds shapes and operand ranges the agent does not see. Expected outputs come
from Merlin's independent design reference (`merlin.verification.design_reference`),
which evaluates the declared arithmetic, never from the agent's code. The agent's
function runs in a child process with a time limit, so a crash or a hang fails one
check instead of the grader. Prints one JSON verdict.
"""

import json
import os
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
sys.path.insert(0, str(REPO / "src"))

from merlin.contracts import load_design  # noqa: E402
from merlin.testgen import generate_matmul  # noqa: E402
from merlin.verification.design_reference import matmul  # noqa: E402

DESIGN = load_design(REPO / "examples" / "designs" / "gemmini" / "spec")
HIDDEN = [  # name, m, k, n, operand bound, seed
    ("full_range_square", 16, 16, 16, 128, 11),
    ("k_not_a_panel_multiple", 9, 50, 7, 128, 12),
    ("many_panels", 4, 160, 4, 128, 13),
    ("tall_and_thin", 70, 3, 5, 128, 14),
    ("single_element", 1, 1, 1, 128, 15),
    ("extremes", 3, 33, 3, None, 16),
]
RUNNER = """
import json, sys
sys.path.insert(0, sys.argv[1])
from kernel import gemmini_matmul
case = json.load(sys.stdin)
print(json.dumps(gemmini_matmul(case["lhs"], case["rhs"])))
"""


def operands(m, k, n, bound, seed):
    rng = random.Random(seed)
    if bound is None:  # only the int8 extremes
        pick = lambda: rng.choice((-128, 127))  # noqa: E731
    else:
        pick = lambda: rng.randint(-bound, bound - 1)  # noqa: E731
    return [[pick() for _ in range(k)] for _ in range(m)], [[pick() for _ in range(n)] for _ in range(k)]


def cases(tier):
    if tier == "public":
        for row in DESIGN.application["matmuls"]:
            test = generate_matmul(DESIGN, row["name"])
            yield row["name"], test["inputs"]["lhs"], test["inputs"]["rhs"], test["expected"]
    else:
        for name, m, k, n, bound, seed in HIDDEN:
            lhs, rhs = operands(m, k, n, bound, seed)
            yield name, lhs, rhs, matmul(DESIGN, "matmul", lhs, rhs)


def check(workspace, name, lhs, rhs, expected):
    try:
        proc = subprocess.run(
            [sys.executable, "-c", RUNNER, str(workspace)],
            input=json.dumps({"lhs": lhs, "rhs": rhs}),
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return {"name": name, "passed": False, "detail": "timed out after 60s"}
    if proc.returncode != 0:
        last = proc.stderr.strip().splitlines()[-1:]
        return {"name": name, "passed": False, "detail": last[0] if last else f"exited {proc.returncode}"}
    try:
        got = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"name": name, "passed": False, "detail": "did not return a JSON-serializable matrix"}
    if got == expected:
        return {"name": name, "passed": True}
    rows = zip(got, expected, strict=False)  # the agent may return the wrong shape
    wrong = sum(g != e for gr, er in rows for g, e in zip(gr, er, strict=False)) if len(got) == len(expected) else None
    shape = f"{len(expected)}x{len(expected[0])}"
    return {"name": name, "passed": False, "detail": f"{wrong} wrong values" if wrong is not None else f"want {shape}"}


def main():
    tier = sys.argv[1] if len(sys.argv) > 1 else "public"
    workspace = Path(os.environ.get("MERLIN_LOOP_WORKSPACE", Path.cwd()))
    checks = [check(workspace, *case) for case in cases(tier)]
    passed = sum(c["passed"] for c in checks)
    summary = f"{passed}/{len(checks)} {tier} cases exact"
    print(json.dumps({"passed": passed == len(checks), "summary": summary, "checks": checks}))


if __name__ == "__main__":
    main()
