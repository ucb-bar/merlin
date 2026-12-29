"""Advisory RTL checks on recorded Gemmini command streams (``merlin oot rtl-checks``).

The traces in ``data/rtlchecks`` were captured by ``merlin oot rtl-checks`` from the Gemmini
fixture compiler (``gemmini_fixture.py``), whose programs are correct on the GemminiRocketConfig
RTL; ``spike-commit.log`` is a slice of a real ``spike -l --log-commits`` log of a trace harness.
Faults are injected into the recorded streams.
"""

import copy
import json
import re
import sys
from pathlib import Path

import pytest

from tests.assertions import product_tensors, raises

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemmini_fixture import make_gemmini_compiler  # noqa: E402

from merlin.oot import cli  # noqa: E402
from merlin.oot.grading import command_checks  # noqa: E402
from merlin.oot.grading import rtlchecks as R  # noqa: E402
from merlin.oot.grading.run import Param  # noqa: E402
from merlin.verification.command_stream import Abstained, Refuted, check_matmul  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "rtlchecks"
DESIGNS = Path(__file__).resolve().parents[3] / "examples" / "designs"
GEMMINI = command_checks.load("gemmini", DESIGNS / "gemmini")


def recorded(name: str) -> R.Trace:
    return R.Trace.from_json(json.loads((DATA / f"{name}.json").read_text()))


def checks(trace, policy=None):
    return {c.id: c for c in command_checks.screen(GEMMINI, trace, policy)}


def failing(trace):
    return {name: c for name, c in checks(trace).items() if c.status != "pass"}


def commands(trace, name: str, form=None, **fields) -> list[dict]:
    """The recorded events of every command with this name, form and field values."""
    return [trace.events[c.event] for c in command_checks.decoded(GEMMINI, trace.events)
            if c.name == name and form in (None, c.form) and fields.items() <= c.fields.items()]


def test_the_commit_log_gives_each_command_its_operands():
    params = [Param("lhs", "i8", (16,)), Param("rhs", "i8", (16,)), Param("out", "i32", (4,), output=True)]
    with (DATA / "spike-commit.log").open() as lines:
        trace = R.parse_log(lines, 0x800020D6, params, "trial")
    assert trace.returned and not trace.error
    assert [p["address"] for p in trace.params] == [0x800029C0, 0x80002980, 0x80002B40]
    rocc = [e for e in trace.events if e["op"] == "rocc"]
    assert [(e["insn"], e["rs1"], e["rs2"]) for e in rocc] == [
        (0x00E7B07B, 0x3F80000000010004, 1 << 48),
        (0x04F5307B, 0x800029C0, 0xE0007FFF | 4 << 32 | 4 << 48),
    ]
    # The skipped commands' handler is not part of forward(); its fence, then its one store to out, are.
    assert [e["op"] for e in trace.events] == ["rocc", "rocc", "fence", "store"]
    assert trace.events[-1] == {"op": "store", "pc": 0x80002106, "addr": 0x80002B40, "size": 4}


@pytest.mark.parametrize("inside, error", [
    (["0x44 (0x00000013)", "3 0x44 (0x00000013) x8 0x7", "3 0x48 (0x00000013) x8 0x5"], ""),  # changed and restored
    (["0x44 (0x00000013)", "3 0x44 (0x00000013) x8 0x7"], "changed a register its caller keeps"),
    (["0x44 (0xf12025f3)"], "accesses a control register at 0x44"),
])
def test_a_routine_leaves_the_machine_to_its_caller(inside, error):
    lines = ["3 0x10 (0x00000013) x8 0x5", "3 0x10 (0x00000013) x1 0x100", "0x20 (0x00000013)", "3 0x20 (0x00000013) x1 0x24",
             "0x40 (0x00000013)", *inside, "0x24 (0x0100000f)", "0x28 (0x0ff0000f)", "0x100 (0x00000013)"]
    trace = R.parse_log([f"core   0: {line} text" for line in lines], 0x20, [], "p", routines=frozenset([0x40]))
    assert error in trace.error and bool(trace.error) == bool(error)
    assert [(e["op"], e["pc"]) for e in trace.events] == [("fence", 0x28)]  # `pause` orders nothing


@pytest.mark.parametrize("name", ["matmul_0_40x17x23", "matmul_bias_0_2x5x5"])
def test_a_correct_stream_passes(name):
    trace = recorded(name)
    assert {c.status for c in checks(trace).values()} == {"pass"}, failing(trace)


def test_a_bad_funct_is_found():
    trace = recorded("matmul_0_40x17x23")
    trace.events[5]["insn"] = (trace.events[5]["insn"] & 0x1FFFFFF) | (30 << 25)
    bad = failing(trace)
    assert bad["decode_clean"].status == "fail" and "1 command(s) do not decode" in bad["decode_clean"].message


def test_an_out_of_bounds_scratchpad_row_is_found():
    trace = recorded("matmul_0_40x17x23")
    mvin = commands(trace, "MVIN")[0]
    mvin["rs2"] = (mvin["rs2"] & ~0xFFFFFFFF) | 16380  # 16 rows from row 16380
    bad = failing(trace)
    assert list(bad) == ["local_address_bounds"]
    assert "scratchpad access reaches row 16396 of 16384" in bad["local_address_bounds"].message


def test_an_accumulator_row_past_its_depth_aliases():
    trace = recorded("matmul_0_40x17x23")
    preload = commands(trace, "PRELOAD")[0]
    preload["rs2"] |= 1 << 12  # an accumulator row bit the 1024-row accumulator drops
    assert "accumulator access reaches row" in failing(trace)["local_address_bounds"].message


def test_the_no_op_address_is_not_an_access():
    trace = recorded("matmul_0_40x17x23")
    for preload in commands(trace, "PRELOAD"):
        preload["rs2"] = (preload["rs2"] & ~0xFFFFFFFF) | 0xE0007FFF  # accumulator flags, every row bit set
    assert checks(trace)["local_address_bounds"].status == "not_run"  # where such a product goes is not described


def test_a_missing_fence_is_found():
    trace = recorded("matmul_0_40x17x23")
    trace.events = [e for e in trace.events if e["op"] != "fence"]
    bad = failing(trace)
    assert (
        list(bad) == ["fence_before_return"]
        and "no fence follows the last command" in bad["fence_before_return"].message
    )


def test_host_reads_before_the_fence_are_found():
    trace = recorded("matmul_bias_0_2x5x5")
    fence = next(i for i, e in enumerate(trace.events) if e["op"] == "fence")
    trace.events.append(trace.events.pop(fence))  # the bias is added before the fence
    message = failing(trace)["fence_before_return"].message
    assert "host access(es) to an output while MVOUT" in message and "no fence follows" not in message


def test_a_missing_store_configuration_is_found():
    trace = recorded("matmul_0_40x17x23")
    config = commands(trace, "CONFIG", "store")[0]
    trace.events.remove(config)
    bad = failing(trace)
    assert bad["set_before_use"].status == "fail"
    assert "MVOUT #" in bad["set_before_use"].message and "CONFIG.store has set" in bad["set_before_use"].message
    assert bad["output_store_coverage"].status == "not_run"  # the pitch is unknown, which is not a pass
    assert set(bad) == {"set_before_use", "local_address_bounds", "output_store_coverage"}
    assert bad["local_address_bounds"].status == "not_run"


def test_a_load_state_needs_its_own_configuration():
    trace = recorded("matmul_0_40x17x23")
    state1 = commands(trace, "CONFIG", "load", state=1)[0]
    state1["rs1"] &= ~(3 << 3)  # configures state 0 twice; MVIN2 reads state 1
    assert re.search(r"MVIN2 #\d+ uses .* no CONFIG.load 1 has set", failing(trace)["set_before_use"].message)


def test_compute_before_any_preload_is_found():
    trace = recorded("matmul_0_40x17x23")
    preloads = commands(trace, "PRELOAD")
    trace.events = [e for e in trace.events if e not in preloads]
    assert failing(trace)["set_before_use"].status == "fail"


def test_uncovered_outputs_are_found():
    trace = recorded("matmul_0_40x17x23")
    trace.events.remove(commands(trace, "MVOUT")[-1])
    check = failing(trace)["output_store_coverage"]
    assert check.status == "fail" and check.ratio < 1 and "first unstored" in check.message


def test_int8_readout_of_int32_results_is_found():
    trace = recorded("matmul_0_40x17x23")
    for mvout in commands(trace, "MVOUT"):
        mvout["rs2"] &= ~(1 << 29)  # not full accumulator rows: one byte per element
    check = failing(trace)["output_store_coverage"]
    assert check.ratio < 0.5 and "element width" in check.fix_hint  # a quarter of each row


def test_a_store_past_the_output_is_found():
    trace = recorded("matmul_0_40x17x23")
    mvout = commands(trace, "MVOUT")[-1]
    mvout["rs2"] = (mvout["rs2"] & ~(0xFFFF << 48)) | (16 << 48)  # 16 rows from the last tile's first row
    assert "run past its end" in failing(trace)["output_store_coverage"].message


def test_float_outputs_are_sized_by_their_element_width():
    """residual and conv programs return f32 results: covered by the same bytes as i32 ones."""
    trace = recorded("matmul_0_40x17x23")
    for param in trace.params:
        if param["output"]:
            assert param["element"] == "i32"
            param["element"] = "f32"
    assert checks(trace)["output_store_coverage"].status == "pass"


def test_host_stores_into_two_outputs_are_not_past_either():
    """Repeated executions of one host instruction may write different outputs."""
    trace = recorded("matmul_bias_0_2x5x5")
    out = next(p for p in trace.params if p["output"])
    second = dict(out, name="out1", address=out["address"] + 4096)
    trace.params.append(second)
    host_store = next(e for e in trace.events if e["op"] == "store" and
                      out["address"] <= e["addr"] < out["address"] + 40)
    for i in range(10):  # the host writes every element of the second [2, 5] output, one word at a time
        trace.events.insert(-1, dict(host_store, addr=second["address"] + 4 * i, size=4))
    assert checks(trace)["output_store_coverage"].status == "pass"
    trace.events.insert(-1, dict(host_store, addr=second["address"] + 36, size=8))
    check = failing(trace)["output_store_coverage"]
    assert "out0" not in check.message and "out1" in check.message
    assert f"run past its end (host @0x{host_store['pc']:x})" in check.message


def test_no_accelerator_command_is_a_finding():
    trace = recorded("matmul_bias_0_2x5x5")
    trace.events = [e for e in trace.events if e["op"] != "rocc"]
    bad = failing(trace)
    assert list(bad) == ["decode_clean"] and "no accelerator command" in bad["decode_clean"].message


def test_the_verdict_is_advisory_and_answer_free():
    good, bad = recorded("matmul_bias_0_2x5x5"), recorded("matmul_0_40x17x23")
    bad.events = [e for e in bad.events if e["op"] != "fence"]
    report = R.Report("gemmini", 7, results=[
        R.ProgramChecks(good.program, "matmul_bias", {}, command_checks.screen(GEMMINI, good), commands=9),
        R.ProgramChecks(bad.program, "matmul", {}, command_checks.screen(GEMMINI, bad), commands=58),
        R.ProgramChecks("matmul_2", "matmul", {}, error="compile: boom"),
    ])  # fmt: skip
    verdict = R.verdict(report)
    assert verdict["advisory"] is True and verdict["passed"] is False and verdict["seed"] == 7
    names = {c["name"]: c for c in verdict["checks"]}
    assert names["matmul_bias_0_2x5x5/output_store_coverage"]["passed"]
    fence = names["matmul_0_40x17x23/fence_before_return"]
    assert not fence["passed"] and "expected" in fence["detail"] and "fix:" in fence["detail"]
    assert names["matmul_2/trace"]["detail"] == "not run: compile: boom"
    assert verdict["metrics"]["findings"] == 1 and verdict["metrics"]["not_run"] == 1
    assert [e["verdict"] for e in verdict["rtl_checks"]] == ["pass", "fail", "error"]
    assert "Does NOT gate" in verdict["rtl_checks_note"]


def _gate_report() -> R.Report:
    """One clean program, one with its fence removed, one with an out-of-bounds row, one that did not compile."""
    good, nofence, bounds = recorded("matmul_bias_0_2x5x5"), recorded("matmul_0_40x17x23"), recorded("matmul_0_40x17x23")
    nofence.events = [e for e in nofence.events if e["op"] != "fence"]
    mvin = commands(bounds, "MVIN")[0]
    mvin["rs2"] = (mvin["rs2"] & ~0xFFFFFFFF) | 16380  # 16 rows from row 16380: past the scratchpad's end
    return R.Report("gemmini", 7, programs=[{"name": n} for n in ("good", "nofence", "bounds", "broken")],
                    results=[R.ProgramChecks("good", "matmul_bias", {}, command_checks.screen(GEMMINI, good)),
                             R.ProgramChecks("nofence", "matmul", {}, command_checks.screen(GEMMINI, nofence)),
                             R.ProgramChecks("bounds", "matmul", {}, command_checks.screen(GEMMINI, bounds)),
                             R.ProgramChecks("broken", "matmul", {}, error="compile: boom")])  # fmt: skip


def test_gated_rules_fail_the_tier_and_the_others_stay_advisory():
    gate = ("fence_before_return", "output_store_coverage")
    report = _gate_report()
    verdict = R.gated(R.verdict(report), gate)
    assert verdict["passed"] is False and verdict["advisory"] is False and verdict["gate"] == list(gate)
    assert "1 gating finding(s)" in verdict["summary"] and "advisory finding(s)" in verdict["summary"]
    names = {c["name"] for c in verdict["checks"] + verdict["observations"]}
    assert {"nofence/fence_before_return", "bounds/local_address_bounds", "broken/trace"} <= names
    assert not next(c for c in verdict["observations"] if c["name"] == "bounds/local_address_bounds")["passed"]
    # Without the fence fault the program that was never traced still fails the tier.
    report.results = [r for r in report.results if r.program != "nofence"]
    unchecked = R.gated(R.verdict(report), gate)
    assert unchecked["decided"]["fence_before_return"] == {"passed": 2, "failed": 0, "undecided": 0}
    assert unchecked["passed"] is False and "1 not checked" in unchecked["summary"]
    # Without it only the advisory finding is left: it is listed, and the tier passes.
    report.results = [r for r in report.results if r.program != "broken"]
    clean = R.gated(R.verdict(report), gate)
    assert clean["passed"] is True and any(not c["passed"] for c in clean["observations"])
    assert all(c["passed"] for c in clean["checks"])
    # Below the tier's level only the gated rules are reported (and why a program has none).
    below = R.gated(R.verdict(_gate_report()), gate, advisory=False)
    assert {c["name"].rsplit("/", 1)[-1] for c in below["checks"]} == {*gate, "trace"}
    assert below["passed"] is False and "advisory finding" not in below["summary"]
    # A gated rule that applied to no program has checked nothing, so the tier fails.
    absent = R.gated(R.verdict(report), (*gate, "program_result"))
    assert absent["passed"] is False and "never applied: program_result" in absent["summary"]


def test_no_declared_passes_preserves_program_proof_in_the_agent_verdict():
    import json

    from merlin.agent.nodes.steps.grade import parse_verdict

    program = R.ProgramChecks("probe", "renamed", {}, [
        command_checks.Check("program_result", "error", "pass", "proved"),
        command_checks.Check("pass_results", "error", "not_run", "no declared passes to compare"),
    ])
    report = R.Report("renamed", 7, programs=[{"name": "probe"}], results=[program])
    result = R.gated(R.verdict(report), ("program_result", "pass_results"))
    grade = parse_verdict(json.dumps(result))
    assert grade.passed and len(grade.checks) == 1 and grade.metrics["undecided"] == 1
    assert result["observations"][0]["name"] == "probe/pass_results"
    assert not R.gated(R.verdict(report), ("pass_results",))["passed"]


def test_required_proof_and_internal_failure_are_distinct(tmp_path, monkeypatch):
    program = R.ProgramChecks("probe", "renamed", {}, [
        command_checks.Check("program_result", "error", "not_run", "external storage")])
    report = R.Report("renamed", 7, programs=[{"name": "probe"}], results=[program])
    result = R.gated(R.verdict(report), ("program_result",))
    assert not result["passed"] and result["decided"]["program_result"]["undecided"] == 1
    # An internal exception must reach the grader, never a candidate verdict.
    elf = tmp_path / "probe.elf"
    elf.touch()
    elf.with_suffix(".map").touch()
    monkeypatch.delenv("MERLIN_EXECUTION_RECEIPTS", raising=False)

    def broken(*args):
        raise AttributeError("missing implementation")

    monkeypatch.setattr(command_checks.whole_program, "verify", broken)
    with pytest.raises(AttributeError, match="missing implementation"):
        command_checks.program_result(None, "", elf)


def test_the_command_rules_read_the_design_spec():
    design = command_checks.load("gemmini")
    trace = recorded("matmul_0_40x17x23")
    assert command_checks.transfer_limits(design, trace).status == "pass"
    assert check_matmul(design, command_checks.stream(design, trace.events), **product_tensors(trace.params))
    trace.events = [e for n, e in enumerate(trace.events) if e["op"] != "rocc" or n % 9]
    with pytest.raises(Refuted):
        check_matmul(design, command_checks.stream(design, trace.events), **product_tensors(trace.params))


def test_a_host_write_hides_only_the_elements_it_covers():
    design = command_checks.load("gemmini")
    check = lambda trace: check_matmul(design, command_checks.stream(design, trace.events), **product_tensors(trace.params))  # noqa: E731
    first = {"op": "store", "pc": 0, "addr": recorded("matmul_0_40x17x23").params[2]["address"], "size": 4}
    before, after, broken = (recorded("matmul_0_40x17x23") for _ in range(3))
    before.events.insert(0, first)  # the accelerator overwrites it
    after.events.append(first)  # element [0, 0] now holds something this checker cannot see
    check(before)
    with pytest.raises(Abstained):
        check(after)
    last = max(i for i, e in enumerate(broken.events) if e["op"] == "rocc" and command_checks.decode(
        design.isa["instructions"], e["insn"])[0] == "PRELOAD")
    del broken.events[last:last + 2]
    broken.events.append(first)
    with pytest.raises(Refuted):
        check(broken)


def test_gate_names_known_rules_and_runs_below_the_level(tmp_path, capsys, monkeypatch):
    repo = _repo(tmp_path)
    assert cli.main(["rtl-checks", str(repo), "--verdict", "--gate", "fence"]) == 2
    assert "--gate names no rule: fence" in capsys.readouterr().err
    (tmp_path / "grant.json").write_text(json.dumps({"level": "EL2"}))
    monkeypatch.setenv("MERLIN_LOOP_RUN_DIR", str(tmp_path))
    argv = ["rtl-checks", str(repo), "--verdict", "--min-level", "4", "--gate", "fence_before_return",
            "--design", str(tmp_path)]  # fmt: skip
    assert cli.main(argv) == 2  # the gated rules still run below the level, so they need the spec
    assert "no design spec" in capsys.readouterr().err


def test_traces_round_trip():
    trace = recorded("matmul_bias_0_2x5x5")
    assert R.Trace.from_json(copy.deepcopy(trace.to_json())) == trace


def _repo(tmp_path) -> Path:
    return make_gemmini_compiler(tmp_path / "r")


def test_a_target_without_a_spec_is_a_grader_error(tmp_path, capsys):
    repo = _repo(tmp_path)
    raw = json.loads((repo / "merlin-oot.json").read_text())
    raw["target"] = "radiance"
    (repo / "merlin-oot.json").write_text(json.dumps(raw))
    assert cli.main(["rtl-checks", str(repo), "--verdict"]) == 2
    assert "no design spec" in capsys.readouterr().err


def test_below_its_level_the_tier_checks_nothing(tmp_path, capsys, monkeypatch):
    (tmp_path / "grant.json").write_text(json.dumps({"level": "EL2"}))
    monkeypatch.setenv("MERLIN_LOOP_RUN_DIR", str(tmp_path))
    argv = ["rtl-checks", str(_repo(tmp_path)), "--verdict", "--min-level", "4"]
    assert cli.main(argv) == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["advisory"] and verdict["passed"] and verdict["checks"] == [] and "EL2" in verdict["summary"]


def test_a_forbidden_command_is_a_policy_violation(monkeypatch):
    monkeypatch.setenv("MERLIN_EXCLUDE_HW_CTRL", "1")
    from merlin.oot.grading import forbidden

    policy = forbidden.load(design=Path(__file__).resolve().parents[3] / "examples" / "designs" / "gemmini")
    trace = recorded("matmul_0_40x17x23")
    assert checks(trace, policy)["forbidden_instructions"].status == "pass"
    last = max(i for i, e in enumerate(trace.events) if e["op"] == "rocc")
    trace.events.insert(last, {**trace.events[last], "insn": (8 << 25) | (3 << 12) | 0x7B, "rs1": 0, "rs2": 0})
    found = checks(trace, policy)
    bad = found["forbidden_instructions"]
    assert (bad.status, bad.severity) == ("fail", "error")
    assert "issue LOOP_WS, forbidden by isa.LOOP_WS.hw_ctrl" in bad.message
    assert bad.got[0].startswith("LOOP_WS #") and bad.got[0].endswith(f" @0x{trace.events[last]['pc']:x}")
    coverage = found["output_store_coverage"]
    assert coverage.status == "not_run"
    assert coverage.message.endswith("the design forbids them (forbidden_instructions)")
    assert "forbidden_instructions" not in checks(trace)
    monkeypatch.setenv("MERLIN_EXCLUDE_HW_CTRL", "0")
    mx = forbidden.load(design=Path(__file__).resolve().parents[3] / "examples" / "designs" / "mx_gemmini")
    assert "LOOP_WS" not in mx.rules
    assert checks(trace, mx)["forbidden_instructions"].status == "pass"


def test_forbidden_policy_uses_all_instruction_bits():
    from merlin.oot.grading.forbidden import Policy
    from merlin.contracts.isa.policy import Rule

    trace = recorded("matmul_0_40x17x23")
    index = next(i for i, event in enumerate(trace.events) if event["op"] == "rocc")
    word = trace.events[index]["insn"]
    policy = Policy("test", {"RESTRICTED": Rule("RESTRICTED", "full encoding")},
                    [{"id": "RESTRICTED", "width": 32, "mask": 0xFFFFFFFF, "match": word}], {})

    def verdict():
        return checks(trace, policy)["forbidden_instructions"].status

    assert verdict() == "fail"
    for event in trace.events:
        if event["op"] == "rocc" and event["insn"] == word:
            event["insn"] ^= 1 << 7  # Same opcode and funct7, different rd.
    assert verdict() == "pass"


def test_product_flow_requires_actual_output_bytes_and_rejects_clobber():
    from merlin.oot.grading.dispatch_trace import product_flow

    trace = recorded("matmul_0_40x17x23")
    address = next(p["address"] for p in trace.params if p["output"])
    with pytest.raises(ValueError, match="no product row"):
        product_flow(GEMMINI, trace)
    trace.events.append({"op": "device_store", "addr": address, "size": 4})
    # A store after the fence cannot substantiate an earlier readout.
    with pytest.raises(ValueError, match="no product row"):
        product_flow(GEMMINI, trace)
    store = trace.events.pop()
    command = next(c for c in command_checks.footprints(GEMMINI, trace.events)
                   if command_checks.writes_host(c) and c.touch.write.at == address)
    trace.events.insert(command.event + 1, store)
    assert product_flow(GEMMINI, trace)["direct_output_bytes"] == 4
    trace.events.append({"op": "store", "addr": address, "size": 4})
    with pytest.raises(ValueError, match="no product row"):
        product_flow(GEMMINI, trace)
