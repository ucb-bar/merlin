"""Grade gemmini_matmul against the Gemmini design's own reference.

    {python} grade.py public|final

The public tier (every round) uses the matrix cases the design declares
(`app.py`). The final tier (once, after the run) uses the hand-picked edge cases
below plus cases drawn from the design's ranges with `MERLIN_EVAL_SEED`, none
equal to a public case; its verdict lists the seed and case digests so every arm
of a study can be shown to have faced the same cases. Expected outputs come from
Merlin's independent design reference (`merlin.verification.design_reference`),
which evaluates the declared arithmetic, never from the agent's code. The agent's
function runs in a child process with a time limit, so a crash or a hang fails one
check instead of the grader. The child gets neither the seed nor the mark of the
final tier. Prints one JSON verdict.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
sys.path.insert(0, str(REPO / "src"))

from merlin.contracts import load_design  # noqa: E402
from merlin.testgen import case_digest, case_operands, declared_digests, draw_cases, generate_matmul  # noqa: E402
from merlin.verification.design_reference import matmul  # noqa: E402

DESIGN = load_design(REPO / "examples" / "designs" / "gemmini" / "spec")
FINAL_CASES = 24
DEFAULT_SEED = 0  # when MERLIN_EVAL_SEED is unset
HIDDEN = ("MERLIN_EVAL_SEED", "MERLIN_FINAL")
EDGES = [  # always in the final set: name, m, k, n, operand bound (None: only -128 and 127), seed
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


def final_cases(seed):
    edges = [dict(zip(("name", "m", "k", "n", "bound", "seed"), row, strict=True)) for row in EDGES]
    for case in edges:
        case["digest"] = case_digest(case["m"], case["k"], case["n"], case["bound"], case["seed"])
    exclude = declared_digests(DESIGN) + [case["digest"] for case in edges]
    return edges + draw_cases(DESIGN, seed, FINAL_CASES - len(edges), exclude=exclude)


def cases(tier, seed):
    """Yield (name, lhs, rhs, expected, digest) for the tier."""
    if tier == "public":
        for row, digest in zip(DESIGN.application["matmuls"], declared_digests(DESIGN), strict=True):
            test = generate_matmul(DESIGN, row["name"])
            yield row["name"], test["inputs"]["lhs"], test["inputs"]["rhs"], test["expected"], digest
    else:
        for case in final_cases(seed):
            lhs, rhs = case_operands(DESIGN, case)
            yield case["name"], lhs, rhs, matmul(DESIGN, "matmul", lhs, rhs), case["digest"]


def check(workspace, name, lhs, rhs, expected):
    environment = {key: value for key, value in os.environ.items() if key not in HIDDEN}
    try:
        proc = subprocess.run(
            [sys.executable, "-c", RUNNER, str(workspace)],
            input=json.dumps({"lhs": lhs, "rhs": rhs}),
            env=environment,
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
    seed = None if tier == "public" else int(os.environ.get("MERLIN_EVAL_SEED") or DEFAULT_SEED)
    workspace = Path(os.environ.get("MERLIN_LOOP_WORKSPACE", Path.cwd()))
    selected = list(cases(tier, seed))
    checks = [check(workspace, *case[:4]) for case in selected]
    passed = sum(c["passed"] for c in checks)
    summary = f"{passed}/{len(checks)} {tier} cases exact"
    metrics = {"seed": seed, "cases": [case[4] for case in selected]}
    print(json.dumps({"passed": passed == len(checks), "summary": summary, "checks": checks, "metrics": metrics}))


if __name__ == "__main__":
    main()
