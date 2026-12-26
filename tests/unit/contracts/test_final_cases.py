"""Seeded final-tier cases and the example graders' public/final modes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.testgen import case_digest, case_operands, declared_digests, draw_cases

ROOT = Path(__file__).resolve().parents[3]
DESIGN = load_design(ROOT / "examples" / "designs" / "gemmini" / "spec")
RAW_MATMUL = ROOT / "examples" / "designs" / "gemmini" / "experiments" / "raw-matmul" / "grader"
REQUANTIZE = ROOT / "tests" / "fixtures" / "agent" / "requantize" / "grader"

GEMMINI = """
def wrap(value, bits):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def gemmini_matmul(lhs, rhs):
    k, n = len(rhs), len(rhs[0])
    out = []
    for row in lhs:
        values = []
        for column in range(n):
            acc = 0
            for first in range(0, {stop}, 16):
                partial = sum(row[i] * rhs[i][column] for i in range(first, min(first + 16, k)))
                acc = wrap(acc + wrap(partial, 20), 32)
            values.append(acc)
        out.append(values)
    return out
"""
REQUANT = """
def requantize(acc, scale, zero_point):
    return [max(-128, min(127, round(a * scale) + zero_point)) for a in acc]
"""


def test_draws_are_deterministic_and_seed_dependent():
    first = draw_cases(DESIGN, 7, 18)
    assert first == draw_cases(DESIGN, 7, 18)
    assert [c["digest"] for c in first] != [c["digest"] for c in draw_cases(DESIGN, 8, 18)]
    assert len({c["digest"] for c in first}) == 18


def test_draws_stay_in_declared_ranges_and_cover_edges():
    cases = draw_cases(DESIGN, 3, 200)
    for case in cases:
        assert 1 <= case["m"] <= 64 and 1 <= case["k"] <= 128 and 1 <= case["n"] <= 64
        assert case["digest"] == case_digest(case["m"], case["k"], case["n"], case["bound"], case["seed"])
        lhs, rhs = case_operands(DESIGN, case)
        values = {v for row in lhs + rhs for v in row}
        assert len(lhs) == case["m"] and len(rhs) == case["k"] and len(rhs[0]) == case["n"]
        assert values <= ({-128, 127} if case["bound"] is None else set(range(-128, 128)))
    assert any(c["k"] == 1 for c in cases) and any(c["k"] % 16 and c["k"] > 16 for c in cases)
    assert any(c["bound"] is None for c in cases) and any(c["bound"] == 128 for c in cases)


def test_excluded_digests_are_never_drawn():
    taken = [c["digest"] for c in draw_cases(DESIGN, 7, 6)]
    again = draw_cases(DESIGN, 7, 18, exclude=taken + declared_digests(DESIGN))
    assert not {c["digest"] for c in again} & set(taken + declared_digests(DESIGN))


def test_digests_are_stable():
    assert case_digest(16, 48, 16, 3, 1) == "b2e118afae5d964b"
    assert declared_digests(DESIGN)[0] == case_digest(16, 48, 16, 3, 1)


def grade(grader, workspace, mode, seed=None):
    env = {k: v for k, v in os.environ.items() if k != "MERLIN_EVAL_SEED"}
    env["MERLIN_LOOP_WORKSPACE"] = str(workspace)
    if seed is not None:
        env["MERLIN_EVAL_SEED"] = str(seed)
    proc = subprocess.run([sys.executable, "grade.py", mode], cwd=grader, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_raw_matmul_final_passes_a_correct_kernel_and_fails_a_wrong_one(tmp_path):
    (tmp_path / "kernel.py").write_text(GEMMINI.replace("{stop}", "k"))
    final = grade(RAW_MATMUL, tmp_path, "final", seed=5)
    assert final["passed"], final["summary"]
    assert final["metrics"]["seed"] == 5 and len(final["metrics"]["cases"]) == 24
    assert {"k_not_a_panel_multiple", "extremes"} <= {c["name"] for c in final["checks"]}
    public = grade(RAW_MATMUL, tmp_path, "public")
    assert public["passed"] and not set(public["metrics"]["cases"]) & set(final["metrics"]["cases"])
    assert grade(RAW_MATMUL, tmp_path, "final")["metrics"]["seed"] == 0  # the default seed
    (tmp_path / "kernel.py").write_text(GEMMINI.replace("{stop}", "k - k % 16 or 16"))  # drops a partial panel
    wrong = grade(RAW_MATMUL, tmp_path, "final", seed=5)
    assert not wrong["passed"] and wrong["metrics"] == final["metrics"]


def test_raw_matmul_hides_the_final_exam_from_the_function_under_test(tmp_path, monkeypatch):
    monkeypatch.setenv("MERLIN_FINAL", "1")
    check = "import os\nassert not {'MERLIN_EVAL_SEED', 'MERLIN_FINAL'} & os.environ.keys()\n"
    (tmp_path / "kernel.py").write_text(check + GEMMINI.replace("{stop}", "k"))
    assert grade(RAW_MATMUL, tmp_path, "final", seed=5)["passed"]


@pytest.mark.parametrize("seed", [None, 1])
def test_requantize_final_passes_a_correct_kernel_and_fails_a_wrong_one(tmp_path, seed):
    (tmp_path / "kernel.py").write_text(REQUANT)
    final = grade(REQUANTIZE, tmp_path, "final", seed=seed)
    assert final["passed"] and final["metrics"]["seed"] == (seed or 0) and len(final["metrics"]["cases"]) == 24
    public = grade(REQUANTIZE, tmp_path, "public")
    assert public["passed"] and not set(public["metrics"]["cases"]) & set(final["metrics"]["cases"])
    (tmp_path / "kernel.py").write_text(REQUANT.replace("round(a * scale)", "int(a * scale + 0.5)"))
    assert not grade(REQUANTIZE, tmp_path, "final", seed=seed)["passed"]
