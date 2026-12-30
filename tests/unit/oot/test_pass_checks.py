"""How the versions of a compiler, one pass more each time, are turned into one outcome per pass."""

import pytest

from merlin.oot.grading import pass_checks
from merlin.oot.grading.pass_checks import UNCHANGED, Outcome, ProgramPasses, Version, compare, summarize, unverified


@pytest.fixture
def results(monkeypatch):
    """A version is the result its program computes; one that starts with ``?`` cannot be compared."""
    def judge(_, before, after):
        if before is after:
            return "unused", ""
        if "?" in (before.binary, after.binary):
            return "undecided", "unknown"
        before, after = before.binary, after.binary
        return ("same", "") if before == after else ("wrong", f"{after} instead of {before}")

    monkeypatch.setattr(pass_checks, "judge", judge)
    return lambda *traces: [(o.passes, o.status) for o in compare(
        None, [list("abcd"[:n]) for n in range(len(traces))], [t if type(t) is str else Version([], [], *t, None) for t in traces])]


def test_each_pass_has_its_own_outcome(results):
    assert results(["x"], ["x"], ["y"], ["y"]) == [(["a"], "same"), (["b"], "wrong"), (["c"], "same")]


def test_a_pass_completed_by_a_later_one_is_judged_with_it(results):
    assert results(["x"], ["y"], ["x"], ["x"]) == [(["a", "b"], "same"), (["c"], "same")]
    assert results(["x"], ["y"], ["?"], ["y"]) == [(["a"], "wrong"), (["b"], "undecided"), (["c"], "undecided")]
    assert results(["x"], ["y"], ["?"], ["x"]) == [(["a", "b", "c"], "same")]


def test_a_mistake_nothing_repairs_stays_with_its_pass(results):
    assert results(["x"], ["y"], ["z"]) == [(["a"], "wrong"), (["b"], "wrong")]


def test_a_version_that_does_not_compile_is_left_out(results):
    assert results(["x"], "refused", ["x"]) == [(["a", "b"], "same")]
    assert results("refused", ["x"], ["x"]) == [(["a"], "undecided"), (["b"], "same")]
    assert results(["x"], ["x"], "refused") == [(["a"], "same"), (["b"], "undecided")]
    assert results("refused", "refused") == [(["a"], "undecided")] and results("refused") == []


def test_only_a_proven_difference_fails_a_program():
    same, unknown, wrong = Outcome(["a"], "same"), Outcome(["b"], "undecided", "why"), Outcome(["c"], "wrong", "byte 0")
    assert [summarize(o).status for o in ([same], [same, unknown], [same, unknown, wrong])] == ["pass", "not_run", "fail"]


def test_a_pass_that_changed_no_program_is_not_verified():
    unused = lambda name: Outcome([name], "unused", UNCHANGED)  # noqa: E731
    programs = [ProgramPasses("p", [unused("a"), Outcome(["b", "c"], "same"), Outcome(["d"], "undecided", "why")]),
                ProgramPasses("q", [unused("a"), unused("b"), unused("d")])]
    assert unverified(list("abcd"), programs) == {"a": UNCHANGED, "d": "why"}
    programs.append(ProgramPasses("r", [Outcome(["a"], "same"), Outcome(["d"], "wrong")]))
    assert unverified(list("abcd"), programs) == {}


def test_native_compiler_has_no_pass_variants(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import json

    monkeypatch.setenv("MERLIN_COMPILER_PROFILE", "native")
    monkeypatch.setenv("MERLIN_NATIVE_TARGET", "test")
    out = tmp_path / "passes"
    programs = [SimpleNamespace(name="main"), SimpleNamespace(name="tail")]
    checks, missing = pass_checks.check_passes(tmp_path, programs, None, 1, out, tools=None)
    assert not missing
    assert [(c.id, c.status) for c in checks] == [("pass_results", "not_run")] * 2
    assert json.loads((out / "passes.json").read_text())["programs"] == {"main": [], "tail": []}
