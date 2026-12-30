"""One row for each core operation: the device's by the author's compiler, the others by Merlin, neither dropped."""

import json

import numpy as np
import pytest

from tests.assertions import raises

from merlin.common.digest import sha256_file
from merlin.oot import cli
from merlin.oot.grading import operators
from merlin.verification.numerical import load_program

DEVICE = "aten.on_device.default"


def _bundle(root, programs):
    """A bundle with a program for each ``{name: (result, more fields)}``."""
    rows = []
    for name, (value, more) in programs.items():
        (root / name).mkdir(parents=True)
        (root / name / "model.mlir").write_text("module {}\n")
        np.savez(root / name / "outputs.npz", out0=value)
        files = {f.name: {"sha256": sha256_file(f), "bytes": f.stat().st_size} for f in sorted((root / name).iterdir())}
        kind = {"f": "f", "i": "i", "b": "i"}[value.dtype.kind] + ("1" if value.dtype == bool else str(8 * value.itemsize))
        rows.append({"name": name, "dir": name, "entry": "forward", "arguments": [], "files": files,
                     "results": [{"index": 0, "dtype": kind, "shape": list(value.shape), "golden": "outputs.npz",
                                  "key": "out0"}], **more})
    root.mkdir(parents=True, exist_ok=True)
    (root / "bundle.json").write_text(json.dumps({"format": "as_authored", "bindings": [], "programs": rows}))


def _suites(root, cases, core, shared):
    """A derived suite of ``{case: refusal or None}`` for DEVICE, and a core suite of ``{overload: result or refusal}``."""
    _bundle(root / "derived/programs", {name: (np.arange(3.0, dtype=np.float32), {}) for name, no in cases.items()
                                         if not no and name not in shared})
    rows = [{"overload": DEVICE, "directory": f"cases/{shared.get(name, name)}", "status": "supported", "frontend_refusal": no}
            for name, no in cases.items()]
    (root / "derived/support.json").write_text(json.dumps(
        {"schema": "merlin.design_support", "matched_overloads": [DEVICE] if cases else [], "cases": rows}))
    captured = {name: value if isinstance(value, tuple) else (value, {}) for name, value in core.items()
                if not isinstance(value, str)}
    _bundle(root / "core/programs", captured)
    (root / "core/core.json").write_text(json.dumps({"operators": [
        {"overload": name, "refused": []} | ({"program": name} if name in captured else {"refusal": core[name]})
        for name in core]}))
    return root / "derived", root / "core"


@pytest.fixture
def check(tmp_path, monkeypatch):
    """Run the check with a compiler and a simulator that return ``wrong`` where it names a program.

    On the ``blind`` sides a corrupted reference passes. ``broken`` says for a side how the control's run ends instead."""
    def run(cases, core, wrong=(), blind=(), device=None, broken=None, shared=None, growth=()):
        derived, suite = _suites(tmp_path, cases, core, shared or {})
        broken = broken or {}
        kept = {name: value[0] if isinstance(value, tuple) else value for name, value in core.items()}

        def qualify(repo, bundle, *, program, **options):
            assert options["private_inputs"] == (derived, suite)  # Both hold the references, not only the graded bundle.
            assert options["limit_host_work"] and options["exact_float"] and options["fidelity"] == "functional"
            checks = [*growth] if options.get("limit_code_growth") else []
            for name in sorted(program):
                right = load_program(bundle, name, io_only=True).goldens[0].tolist() == [0, 1, 2] or "device" in blind
                passed, detail = right and name not in wrong, "1 output elements wrong; first: ?"
                if not right and "device" in broken:
                    passed, detail = broken["device"]
                checks.append({"name": name, "passed": passed, "detail": "9 cycles" if passed else detail})
            return {"checks": checks}

        def host(bundle, out, **options):
            name = json.loads((bundle / "bundle.json").read_text())["programs"][0]["name"]
            if name in wrong:
                raise RuntimeError("the program trapped")
            if "cpu" in broken and out.name == "run" and out.parent.name == "control-cpu":
                raise OSError(broken["cpu"])
            return tuple(load_program(bundle, name, io_only=True).goldens) if "cpu" in blind else (kept[name],)

        monkeypatch.setattr(operators, "qualify_phase", qualify)
        monkeypatch.setattr(operators, "run_host_session", host)
        return operators.check_operators(tmp_path / "compiler", derived, suite, tmp_path / "out", device=device, jobs=2)

    return run


VALUE = np.array([1.0, 2.0], dtype=np.float32)


def test_the_derived_suite_decides_the_side_and_every_operation_has_a_row(check, tmp_path):
    result = check({"case_0": None, "case_1": None}, {DEVICE: VALUE, "aten.on_cpu.default": VALUE})
    assert [(row["operation"], row["side"], row["programs"], row["failed"]) for row in result["rows"]] == [
        (DEVICE, "device", 2, []), ("aten.on_cpu.default", "cpu", 1, [])]
    assert result["passed"] and all(control["passed"] for control in result["controls"]) and len(result["controls"]) == 2
    assert json.loads((tmp_path / "out/operators.json").read_text()) == result
    assert operators.table(result).endswith("device: 1 of 1\ncpu: 1 of 1\ntotal: 2 of 2 operations pass")


def test_a_list_decides_the_side_instead_of_the_derived_suite(check):
    core = {DEVICE: VALUE, "aten.a_cpu.default": VALUE, "aten.uncovered.default": VALUE}
    result = check({"case_0": None}, core, wrong={"case_0"}, device=["aten.uncovered.default"])
    assert [(row["operation"], row["side"], row["failed"]) for row in result["rows"]] == [
        (DEVICE, "cpu", []), ("aten.a_cpu.default", "cpu", []),
        ("aten.uncovered.default", "device", ["not in the bundle: the derived suite does not cover it"])]
    assert (result["passing"], result["passed"]) == (2, False)


def test_a_list_with_an_operation_that_is_not_in_the_core_suite_is_refused(check):
    with raises(ValueError, contains="not an operation of the core suite: aten.typo.default"):
        check({}, {DEVICE: VALUE}, device=[DEVICE, "aten.typo.default"])


def test_one_wrong_or_refused_derived_program_fails_its_operation(check):
    result = check({"case_0": None, "case_1": None, "case_2": "C06: element type"}, {DEVICE: VALUE}, wrong={"case_1"})
    row, = result["rows"]
    assert row["failed"] == ["case_1: 1 output elements wrong; first: ?", "not in the bundle: C06: element type"] and row["programs"] == 3
    assert not result["passed"] and result["passing"] == 0


def test_a_refused_call_does_not_make_its_operation_one_of_the_device(tmp_path):
    derived, _ = _suites(tmp_path, {"case_0": None}, {}, {})
    report = json.loads((derived / "support.json").read_text())
    report["cases"].append({"overload": "aten.on_cpu.default", "directory": "cases/case_1", "status": "checked",
                            "host_only": "region_refused:not_linear"})
    (derived / "support.json").write_text(json.dumps(report))
    assert operators._derived_programs(derived, {DEVICE, "aten.on_cpu.default"}) == {DEVICE: [("case_0", None)]}


def test_a_program_that_two_calls_share_counts_once(check):
    result = check({"case_0": None, "case_1": None}, {DEVICE: VALUE, "aten.on_cpu.default": VALUE}, wrong={"case_0"},
                   shared={"case_1": "case_0"})
    row = result["rows"][0]
    assert (row["programs"], len(row["failed"])) == (1, 1)


def test_a_compiler_whose_code_grows_fails_though_every_operation_passes(check):
    grown = {"name": "code growth of dispatch", "passed": False, "detail": "9 times"}
    result = check({"case_0": None}, {DEVICE: VALUE}, growth=[grown])
    assert result["passing"] == 1 and not result["passed"]
    assert "code growth of dispatch: FAIL, 9 times" in operators.table(result)


def test_a_program_that_was_not_captured_or_did_not_run_is_a_failure(check):
    result = check({}, {"aten.good.default": VALUE, "aten.none.default": "no lowering", "aten.trap.default": VALUE},
                   wrong={"aten.trap.default"})
    assert {row["operation"]: row["failed"] for row in result["rows"]} == {
        "aten.good.default": [], "aten.none.default": ["not captured: no lowering"],
        "aten.trap.default": ["RuntimeError: the program trapped"]}
    assert (result["passing"], result["operations"], result["passed"]) == (1, 3, False)


@pytest.mark.parametrize("side", ["device", "cpu"])
def test_a_check_that_accepts_a_corrupted_reference_does_not_pass(check, side):
    result = check({"case_0": None}, {DEVICE: VALUE, "aten.on_cpu.default": VALUE}, blind={side})
    assert result["passing"] == 2 and not result["passed"]
    assert [control["passed"] for control in result["controls"]] == [side == "device", side == "cpu"]


@pytest.mark.parametrize("side,end", [
    ("device", (None, "not measured: time limit")),
    ("device", (False, "compile: 1 output elements wrong")),
    ("device", (False, "spike exit 1 with no result (a trap, hang or crash)")),
    ("cpu", "No space left on device"),
])
def test_a_control_that_fails_for_another_reason_than_a_value_proves_nothing(check, side, end):
    result = check({"case_0": None}, {DEVICE: VALUE, "aten.on_cpu.default": VALUE}, broken={side: end})
    assert result["passing"] == 2 and not result["passed"]
    assert [control["passed"] for control in result["controls"]] == [side == "device", side == "cpu"]
    assert "NOT DETECTED" in operators.table(result)


def test_uninitialized_results_are_compared_by_type_and_shape_and_not_used_as_the_control(check):
    stored = np.array([7, 7], dtype=np.int64)
    result = check({}, {"aten.a_raw.default": (stored, {"comparison": "metadata"}), "aten.b.default": VALUE})
    assert result["passed"]


@pytest.mark.parametrize("actual,expected,same", [
    (np.int64([1, 2]), np.int64([1, 3]), False),
    (np.float32([1000.0]), np.float32([1000.05]), True),
    (np.float32([1000.0]), np.float32([1000.2]), False),
    (np.float32([np.nan, np.inf]), np.float32([np.nan, np.inf]), True),
    (np.float32([1.0]), np.float32([np.inf]), False),
    (np.float32([np.inf]), np.float32([1.0]), False),
    (np.zeros((0, 1), np.int64), np.zeros((2, 1), np.int64), False),
    (np.int32([1]), np.int64([1]), False),
])
def test_integers_are_exact_and_floats_have_a_tolerance(actual, expected, same):
    assert (operators.difference(actual, expected) is None) == same


def test_the_output_directory_must_be_empty(tmp_path):
    (tmp_path / "old").write_text("")
    with raises(FileExistsError, contains="empty output directory"):
        operators.check_operators(tmp_path, tmp_path, tmp_path, tmp_path)


@pytest.mark.parametrize("passed", [True, False])
def test_the_command_reads_the_device_list_and_exits_with_the_verdict(monkeypatch, capsys, tmp_path, passed):
    row = {"operation": "aten.x.default", "side": "cpu", "programs": 1, "failed": [] if passed else ["why"]}
    result = {"passed": passed, "operations": 1, "passing": int(passed), "rows": [row], "controls": [], "code_growth": {}}
    given = []
    monkeypatch.setattr(operators, "check_operators", lambda *paths, **options: given.append(options["device"]) or result)
    (tmp_path / "device").write_text("aten.x.default\naten.y.default\n")
    args = ["check-operators", "repo", "--derived", "d", "--core", "c", "--out", "o", "--design", "g"]
    assert cli.main(args) == cli.main([*args, "--device", str(tmp_path / "device")]) == (0 if passed else 1)
    assert given == [None, ["aten.x.default", "aten.y.default"]]
    assert f"total: {int(passed)} of 1" in capsys.readouterr().out
