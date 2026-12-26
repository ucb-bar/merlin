"""Advisory RTL checks on recorded Gemmini command streams (``merlin oot rtl-checks``).

The traces in ``data/rtlchecks`` were captured by ``merlin oot rtl-checks`` from the Gemmini
fixture compiler (``gemmini_fixture.py``), whose programs are correct on the GemminiRocketConfig
RTL; ``spike-commit.log`` is a slice of a real ``spike -l --log-commits`` log of a trace harness.
Faults are injected into the recorded streams.
"""

import copy
import json
import sys
from pathlib import Path

import pytest

from tests.assertions import raises

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemmini_fixture import make_gemmini_compiler  # noqa: E402

from merlin.oot import cli  # noqa: E402
from merlin.oot.grading import rtlchecks as R  # noqa: E402
from merlin.oot.grading.run import Param  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "rtlchecks"
# The protocol is data in the design, not code: examples/designs/gemmini/rtl-checks.json.
GEMMINI = R.protocol_for("gemmini", Path(__file__).resolve().parents[3] / "examples" / "designs" / "gemmini")
NAMES = {0: "CONFIG_CMD", 1: "LOAD2_CMD", 2: "LOAD_CMD", 3: "STORE_CMD", 4: "COMPUTE_AND_FLIP_CMD",
         5: "COMPUTE_AND_STAY_CMD", 6: "PRELOAD_CMD", 7: "FLUSH_CMD"}  # fmt: skip
# The GemminiRocketConfig values of `merlin circt extract` facts (merlin.circt_facts).
CIRCT = {
    "schema": "merlin.circt_facts", "design": "Gemmini", "top": "Gemmini", "inputs": {},
    "facts": [
        {"id": "command.io_cmd_bits_inst_funct", "kind": "command", "summary": "", "evidence": [],
         "value": {"accepted": [{"value": v, "name": NAMES.get(v)} for v in [*range(26), 126]]}},
        {"id": "storage.ScratchpadBank.mem", "kind": "storage", "summary": "", "evidence": [],
         "value": {"paths": [f"Gemmini/spad/spad_mems_{i}" for i in range(4)], "instances": 4, "banks": 1,
                   "depth": 4096, "width": 128}},
        {"id": "storage.TwoPortSyncMem.mem", "kind": "storage", "summary": "", "evidence": [],
         "value": {"paths": ["Gemmini/spad/acc_mems_0/mem", "Gemmini/spad/acc_mems_1/mem"], "instances": 2,
                   "banks": 1, "depth": 512, "width": 512}},
        {"id": "compute.MacUnit.mesh", "kind": "compute", "summary": "", "evidence": [],
         "value": {"unit": "MacUnit", "shape": [16, 16]}},
    ],
}  # fmt: skip


@pytest.fixture
def facts(tmp_path) -> R.RtlFacts:
    path = tmp_path / "facts.json"
    path.write_text(json.dumps(CIRCT))
    return R.load_facts(path, GEMMINI)


def recorded(name: str) -> R.Trace:
    return R.Trace.from_json(json.loads((DATA / f"{name}.json").read_text()))


def statuses(trace: R.Trace, facts: R.RtlFacts) -> dict[str, str]:
    return {c.id: c.status for c in R.screen(trace, facts, GEMMINI)}


def failing(trace: R.Trace, facts: R.RtlFacts) -> dict[str, R.Check]:
    return {c.id: c for c in R.screen(trace, facts, GEMMINI) if c.status != "pass"}


def commands(trace: R.Trace, facts: R.RtlFacts, cls: str) -> list[dict]:
    """The recorded events of every command of class ``cls``."""
    return [trace.events[c.event] for c in R.decode(trace, facts, GEMMINI) if c.cls == cls]


def test_the_circt_facts_give_the_bounds(tmp_path, facts):
    assert (facts.scratchpad_rows, facts.accumulator_rows, facts.dim) == (16384, 1024, 16)
    assert (facts.input_bytes, facts.accumulator_bytes) == (1, 4)
    assert set(facts.functs) == {*range(26), 126}
    for other in ({}, {**CIRCT, "schema": "merlin.circt_facts.v1"}, {"schema_version": "2.0", "facts": {}}):
        (tmp_path / "bad.json").write_text(json.dumps(other))
        with raises(R.FactsMissing, contains="is not merlin.circt_facts"):
            R.load_facts(tmp_path / "bad.json", GEMMINI)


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


@pytest.mark.parametrize("name", ["matmul_0_40x17x23", "matmul_bias_0_2x5x5"])
def test_a_correct_stream_passes(facts, name):
    trace = recorded(name)
    assert set(statuses(trace, facts).values()) == {"pass"}, failing(trace, facts)


def test_a_bad_funct_is_found(facts):
    trace = recorded("matmul_0_40x17x23")
    trace.events[5]["insn"] = (trace.events[5]["insn"] & 0x1FFFFFF) | (30 << 25)
    bad = failing(trace, facts)
    assert list(bad) == ["funct_legal"] and "funct [30]" in bad["funct_legal"].message


def test_an_out_of_bounds_scratchpad_row_is_found(facts):
    trace = recorded("matmul_0_40x17x23")
    mvin = commands(trace, facts, "MVIN")[0]
    mvin["rs2"] = (mvin["rs2"] & ~0xFFFFFFFF) | 16380  # 16 rows from row 16380
    bad = failing(trace, facts)
    assert list(bad) == ["local_address_bounds"]
    assert "scratchpad access reaches row 16396 of 16384" in bad["local_address_bounds"].message


def test_an_accumulator_row_past_its_depth_aliases(facts):
    trace = recorded("matmul_0_40x17x23")
    preload = commands(trace, facts, "PRELOAD")[0]
    preload["rs2"] |= 1 << 12  # an accumulator row bit the 1024-row accumulator drops
    assert "aliases a lower row" in failing(trace, facts)["local_address_bounds"].message


def test_the_no_op_address_is_not_an_access(facts):
    trace = recorded("matmul_0_40x17x23")
    for preload in commands(trace, facts, "PRELOAD"):
        preload["rs2"] = (preload["rs2"] & ~0xFFFFFFFF) | 0xE0007FFF  # accumulator flags, every row bit set
    assert statuses(trace, facts)["local_address_bounds"] == "pass"


def test_operands_are_sliced_where_the_isa_puts_their_fields(facts):
    # GemminiISA.scala: MvinRs2 holds 5 row bits and 7 column bits; ConfigMvinRs1 a 14-bit block stride.
    assert GEMMINI.rows["MVIN", "rs2"] == R.Count(48, 5, 16)
    assert GEMMINI.columns["MVIN", "rs2"] == R.Count(32, 7, 64)
    assert GEMMINI.block_stride == R.Count(16, 14, (1 << 14) - 1)
    assert (GEMMINI.shrink_bit, GEMMINI.request_bytes) == (2, 64)
    trace = recorded("matmul_0_40x17x23")
    for mvin in commands(trace, facts, "MVIN"):
        mvin["rs2"] |= 1 << 60  # a spacer bit above the row count, which the RTL bundle drops
    assert set(statuses(trace, facts).values()) == {"pass"}, failing(trace, facts)


def test_a_move_of_more_rows_than_a_tile_is_found(facts):
    trace = recorded("matmul_0_40x17x23")
    mvin = commands(trace, facts, "MVIN")[0]
    mvin["rs2"] = (mvin["rs2"] & ~(0x1F << 48)) | (17 << 48)  # the load controller counts 16 rows
    bad = failing(trace, facts)
    assert list(bad) == ["move_shape"]
    assert bad["move_shape"].expected == {"largest": {"MVIN": {"rows": 16, "columns": 64}}}


@pytest.mark.parametrize("columns, shrink, found", [(16, 0, False), (17, 0, True), (64, 0, True), (64, 1, False)])
def test_a_full_width_accumulator_load_fits_one_dma_request(facts, columns, shrink, found):
    trace = recorded("matmul_bias_0_2x5x5")
    config = commands(trace, facts, "CONFIG_LD#0")[0]
    config["rs1"] = (config["rs1"] & ~(1 << 2)) | (shrink << 2)
    mvin = commands(trace, facts, "MVIN")[0]
    mvin["rs2"] = (mvin["rs2"] & ~(0x7F << 32)) | (columns << 32) | (1 << 31)  # into the accumulator
    bad = failing(trace, facts)
    assert ("move_shape" in bad) == found
    if found:
        assert "more than 16 columns" in bad["move_shape"].message
        assert bad["move_shape"].expected["full_width_accumulator_columns"] == 16


def test_an_accumulator_load_before_its_configuration_is_not_sized(facts):
    trace = recorded("matmul_bias_0_2x5x5")
    trace.events.remove(commands(trace, facts, "CONFIG_LD#0")[0])  # the shrink bit of MVIN's load state is unknown
    commands(trace, facts, "MVIN")[0]["rs2"] |= 1 << 31
    assert statuses(trace, facts)["move_shape"] == "not_run"


def test_the_loops_read_the_configurations_their_moves_use():
    # LoopMatmul.scala issues LOAD_CMD, LOAD2_CMD, LOAD3_CMD and STORE_CMD without configuring them.
    assert {"CONFIG_LD#0", "CONFIG_LD#1", "CONFIG_LD#2", "CONFIG_ST", "CONFIG_EX"} <= set(GEMMINI.uses["LOOP_WS"])
    # LoopConv.scala writes its own load configurations and stores under the program's.
    assert "CONFIG_ST" in GEMMINI.uses["LOOP_CONV_WS"]
    assert not {"CONFIG_LD#0", "CONFIG_LD#1", "CONFIG_LD#2"} & set(GEMMINI.uses["LOOP_CONV_WS"])


def test_a_missing_fence_is_found(facts):
    trace = recorded("matmul_0_40x17x23")
    trace.events = [e for e in trace.events if e["op"] != "fence"]
    bad = failing(trace, facts)
    assert (
        list(bad) == ["fence_before_return"]
        and "no fence follows the last command" in bad["fence_before_return"].message
    )


def test_host_reads_before_the_fence_are_found(facts):
    trace = recorded("matmul_bias_0_2x5x5")
    fence = next(i for i, e in enumerate(trace.events) if e["op"] == "fence")
    trace.events.append(trace.events.pop(fence))  # the bias is added before the fence
    message = failing(trace, facts)["fence_before_return"].message
    assert "host access(es) to an output while MVOUT" in message and "no fence follows" not in message


def test_a_missing_store_configuration_is_found(facts):
    trace = recorded("matmul_0_40x17x23")
    config = commands(trace, facts, "CONFIG_ST")[0]
    trace.events.remove(config)
    bad = failing(trace, facts)
    assert bad["config_before_use"].status == "fail"
    assert "MVOUT #" in bad["config_before_use"].message and "CONFIG_ST" in bad["config_before_use"].fix_hint
    assert bad["output_store_coverage"].status == "not_run"  # the pitch is unknown, which is not a pass
    assert set(bad) == {"config_before_use", "output_store_coverage"}


def test_a_load_state_needs_its_own_configuration(facts):
    trace = recorded("matmul_0_40x17x23")
    state1 = commands(trace, facts, "CONFIG_LD#1")[0]
    state1["rs1"] &= ~(3 << 3)  # configures state 0 twice; MVIN2 reads state 1
    assert "MVIN2 #" in failing(trace, facts)["config_before_use"].message


def test_compute_before_any_preload_is_found(facts):
    trace = recorded("matmul_0_40x17x23")
    preloads = commands(trace, facts, "PRELOAD")
    trace.events = [e for e in trace.events if e not in preloads]
    assert failing(trace, facts)["preload_before_compute"].status == "fail"


def test_uncovered_outputs_are_found(facts):
    trace = recorded("matmul_0_40x17x23")
    trace.events.remove(commands(trace, facts, "MVOUT")[-1])
    check = failing(trace, facts)["output_store_coverage"]
    assert check.status == "fail" and check.ratio < 1 and "first unstored" in check.message


def test_int8_readout_of_int32_results_is_found(facts):
    trace = recorded("matmul_0_40x17x23")
    for mvout in commands(trace, facts, "MVOUT"):
        mvout["rs2"] &= ~(1 << 29)  # not full accumulator rows: one byte per element
    check = failing(trace, facts)["output_store_coverage"]
    assert check.ratio < 0.5 and "full accumulator rows" in check.fix_hint  # a quarter of each row


def test_a_store_past_the_output_is_found(facts):
    trace = recorded("matmul_0_40x17x23")
    mvout = commands(trace, facts, "MVOUT")[-1]
    mvout["rs2"] = (mvout["rs2"] & ~(0xFFFF << 48)) | (16 << 48)  # 16 rows from the last tile's first row
    assert "run past its end" in failing(trace, facts)["output_store_coverage"].message


def test_float_outputs_are_sized_by_their_element_width(facts):
    """residual and conv programs return f32 results: covered by the same bytes as i32 ones."""
    trace = recorded("matmul_0_40x17x23")
    for param in trace.params:
        if param["output"]:
            assert param["element"] == "i32"
            param["element"] = "f32"
    assert statuses(trace, facts)["output_store_coverage"] == "pass"


def test_host_stores_into_two_outputs_are_not_past_either(facts):
    """Repeated executions of one host instruction may write different outputs."""
    trace = recorded("matmul_bias_0_2x5x5")
    out = next(p for p in trace.params if p["output"])
    second = dict(out, name="out1", address=out["address"] + 4096)
    trace.params.append(second)
    host_store = next(e for e in trace.events if e["op"] == "store" and
                      out["address"] <= e["addr"] < out["address"] + 40)
    for i in range(10):  # the host writes every element of the second [2, 5] output, one word at a time
        trace.events.insert(-1, dict(host_store, addr=second["address"] + 4 * i, size=4))
    assert statuses(trace, facts)["output_store_coverage"] == "pass"
    trace.events.insert(-1, dict(host_store, addr=second["address"] + 36, size=8))
    check = failing(trace, facts)["output_store_coverage"]
    assert "out0" not in check.message and "out1" in check.message
    assert f"run past its end (host @0x{host_store['pc']:x})" in check.message


def test_no_accelerator_command_is_a_finding(facts):
    trace = recorded("matmul_bias_0_2x5x5")
    trace.events = [e for e in trace.events if e["op"] != "rocc"]
    bad = failing(trace, facts)
    assert list(bad) == ["decode_clean"] and "no accelerator command" in bad["decode_clean"].message


def test_the_verdict_is_advisory_and_answer_free(facts):
    good, bad = recorded("matmul_bias_0_2x5x5"), recorded("matmul_0_40x17x23")
    bad.events = [e for e in bad.events if e["op"] != "fence"]
    report = R.Report("gemmini", 7, facts, results=[
        R.ProgramChecks(good.program, "matmul_bias", {}, R.screen(good, facts, GEMMINI), commands=9),
        R.ProgramChecks(bad.program, "matmul", {}, R.screen(bad, facts, GEMMINI), commands=58),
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
    assert verdict["facts"]["sha256"] == facts.sha256


def _gate_report(facts) -> R.Report:
    """One clean program, one with its fence removed, one with an out-of-bounds row, one that did not compile."""
    good, nofence, bounds = recorded("matmul_bias_0_2x5x5"), recorded("matmul_0_40x17x23"), recorded("matmul_0_40x17x23")
    nofence.events = [e for e in nofence.events if e["op"] != "fence"]
    mvin = commands(bounds, facts, "MVIN")[0]
    mvin["rs2"] = (mvin["rs2"] & ~0xFFFFFFFF) | 16380  # 16 rows from row 16380: past the scratchpad's end
    return R.Report("gemmini", 7, facts, programs=[{"name": n} for n in ("good", "nofence", "bounds", "broken")],
                    results=[R.ProgramChecks("good", "matmul_bias", {}, R.screen(good, facts, GEMMINI)),
                             R.ProgramChecks("nofence", "matmul", {}, R.screen(nofence, facts, GEMMINI)),
                             R.ProgramChecks("bounds", "matmul", {}, R.screen(bounds, facts, GEMMINI)),
                             R.ProgramChecks("broken", "matmul", {}, error="compile: boom")])  # fmt: skip


def test_gated_rules_fail_the_tier_and_the_others_stay_advisory(facts):
    gate = ("fence_before_return", "output_store_coverage")
    report = _gate_report(facts)
    verdict = R.gated(R.verdict(report), gate)
    assert verdict["passed"] is False and verdict["advisory"] is False and verdict["gate"] == list(gate)
    assert "2 gating finding(s)" in verdict["summary"] and "advisory finding(s)" in verdict["summary"]
    names = {c["name"] for c in verdict["checks"]}
    assert {"nofence/fence_before_return", "bounds/local_address_bounds", "broken/trace"} <= names
    assert not next(c for c in verdict["checks"] if c["name"] == "bounds/local_address_bounds")["passed"]
    report.results = [r for r in report.results if r.program != "nofence"]
    assert R.gated(R.verdict(report), gate)["passed"] is False
    # Without the program that does not compile only the advisory finding is left: it is listed, and the tier passes.
    report.results = [r for r in report.results if r.program != "broken"]
    clean = R.gated(R.verdict(report), gate)
    assert clean["passed"] is True and any(not c["passed"] for c in clean["checks"])
    # Below the tier's level only the gated rules are reported (and why a program has none).
    below = R.gated(R.verdict(_gate_report(facts)), gate, advisory=False)
    assert {c["name"].rsplit("/", 1)[-1] for c in below["checks"]} == {*gate, "trace"}
    assert below["passed"] is False and "advisory finding" not in below["summary"]


def test_gate_names_known_rules_and_runs_below_the_level(tmp_path, capsys, monkeypatch):
    repo = _repo(tmp_path)
    assert cli.main(["rtl-checks", str(repo), "--verdict", "--gate", "fence", "--facts", str(tmp_path)]) == 2
    assert "--gate names no rule: fence" in capsys.readouterr().err
    (tmp_path / "grant.json").write_text(json.dumps({"level": "EL2"}))
    monkeypatch.setenv("MERLIN_LOOP_RUN_DIR", str(tmp_path))
    argv = ["rtl-checks", str(repo), "--verdict", "--min-level", "4", "--gate", "fence_before_return",
            "--facts", str(tmp_path / "x")]  # fmt: skip
    assert cli.main(argv) == 2  # the gated rules still run below the level, so they need the facts
    assert "RTL facts" in capsys.readouterr().err


def test_traces_round_trip(facts):
    trace = recorded("matmul_bias_0_2x5x5")
    assert R.Trace.from_json(copy.deepcopy(trace.to_json())) == trace


def _repo(tmp_path) -> Path:
    return make_gemmini_compiler(tmp_path / "r")


def test_missing_facts_are_a_grader_error(tmp_path, capsys):
    argv = ["rtl-checks", str(_repo(tmp_path)), "--verdict", "--facts", str(tmp_path / "none")]
    assert cli.main(argv) == 2
    assert "RTL facts" in capsys.readouterr().err


def test_facts_are_the_extract_directory(tmp_path):
    (tmp_path / "facts.json").write_text(json.dumps(CIRCT))
    assert R.facts_path(tmp_path) == tmp_path / "facts.json"
    with raises(R.FactsMissing, contains="not a merlin circt extract output directory"):
        R.facts_path(tmp_path / "facts.json")
    (tmp_path / "empty").mkdir()
    with raises(R.FactsMissing, contains="no facts.json"):
        R.facts_path(tmp_path / "empty")


def test_a_target_without_a_protocol_is_a_grader_error(tmp_path, capsys):
    repo = _repo(tmp_path)
    raw = json.loads((repo / "merlin-oot.json").read_text())
    raw["target"] = "radiance"
    (repo / "merlin-oot.json").write_text(json.dumps(raw))
    (tmp_path / "facts.json").write_text(json.dumps(CIRCT))
    assert cli.main(["rtl-checks", str(repo), "--verdict", "--facts", str(tmp_path)]) == 2
    assert "no RTL-check protocol" in capsys.readouterr().err


def test_below_its_level_the_tier_checks_nothing(tmp_path, capsys, monkeypatch):
    (tmp_path / "grant.json").write_text(json.dumps({"level": "EL2"}))
    monkeypatch.setenv("MERLIN_LOOP_RUN_DIR", str(tmp_path))
    argv = ["rtl-checks", str(_repo(tmp_path)), "--verdict", "--min-level", "4", "--facts", str(tmp_path / "x")]
    assert cli.main(argv) == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["advisory"] and verdict["passed"] and verdict["checks"] == [] and "EL2" in verdict["summary"]


def test_a_forbidden_command_is_a_policy_violation(tmp_path):
    from merlin.oot.grading import forbidden

    policy = forbidden.load(design=Path(__file__).resolve().parents[3] / "examples" / "designs" / "gemmini")
    named = copy.deepcopy(CIRCT)
    named["facts"][0]["value"]["accepted"][8]["name"] = "LOOP_WS"
    (tmp_path / "facts.json").write_text(json.dumps(named))
    rtl = R.load_facts(tmp_path / "facts.json", GEMMINI)
    trace = recorded("matmul_0_40x17x23")
    assert {c.id: c.status for c in R.screen(trace, rtl, GEMMINI, policy)}["forbidden_instructions"] == "pass"
    last = max(i for i, e in enumerate(trace.events) if e["op"] == "rocc")
    trace.events.insert(last, {**trace.events[last], "insn": (8 << 25) | (3 << 12) | 0x7B, "rs1": 0, "rs2": 0})
    checks = {c.id: c for c in R.screen(trace, rtl, GEMMINI, policy)}
    bad = checks["forbidden_instructions"]
    assert (bad.status, bad.severity) == ("fail", "error")
    assert "issue LOOP_WS, forbidden by isa.LOOP_WS.compiler_use" in bad.message
    assert bad.got[0].endswith(f"LOOP_WS @0x{trace.events[last]['pc']:x}")
    coverage = checks["output_store_coverage"]
    assert coverage.status == "not_run"
    assert coverage.message.endswith("the design forbids them (forbidden_instructions)")
    assert "forbidden_instructions" not in {c.id for c in R.screen(trace, rtl, GEMMINI)}
    mx = forbidden.load(design=Path(__file__).resolve().parents[3] / "examples" / "designs" / "mx_gemmini")
    assert mx is None  # MX-Gemmini allows its loops: nothing to screen a LOOP_WS for
    assert "forbidden_instructions" not in {c.id for c in R.screen(trace, rtl, GEMMINI, mx)}


def test_forbidden_policy_uses_all_instruction_bits(facts):
    from merlin.oot.grading.forbidden import Policy
    from merlin.contracts.isa.policy import Rule

    trace = recorded("matmul_0_40x17x23")
    index = next(i for i, event in enumerate(trace.events) if event["op"] == "rocc")
    word = trace.events[index]["insn"]
    policy = Policy("test", {"RESTRICTED": Rule("RESTRICTED", "full encoding")},
                    [{"id": "RESTRICTED", "width": 32, "mask": 0xFFFFFFFF, "match": word}], {})

    def verdict():
        return next(c.status for c in R.screen(trace, facts, GEMMINI, policy)
                    if c.id == "forbidden_instructions")

    assert verdict() == "fail"
    for event in trace.events:
        if event["op"] == "rocc" and event["insn"] == word:
            event["insn"] ^= 1 << 7  # Same opcode and funct7, different rd.
    assert verdict() == "pass"
