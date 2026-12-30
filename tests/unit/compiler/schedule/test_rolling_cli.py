"""Review an emitted rolling schedule against the placed convolution."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
from xdsl.dialects import builtin

from merlin.cli import main
from merlin.common.digest import sha256_text
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import outlined
from merlin.compiler.target.common.pipeline.program_limits import AddressWindow
from merlin.compiler.target.systolic.spatial.rolling_window import (
    materialize_grouped_rolling_window,
    propose_rolling_window,
    rolling_effects,
    rolling_window_text,
    verify_grouped_rolling_window,
)
from merlin.contracts import load_design
from merlin.oot.grading.families import conv_program


def test_rolling_cli_checks_the_saved_plan_and_actual_payload(tmp_path, capsys):
    pytest.importorskip("z3")
    repo = Path(__file__).resolve().parents[4]
    design = load_design(repo / "examples/designs/gemmini/spec")
    program = conv_program({"c": 16, "f": 19, "kernel": 3, "stride": 2, "h": 7, "w": 9})
    prepared = FrontendProgram.from_prepared_ir("forward", program)
    policy = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["direct_convolution"]}}}}
    lowered = lower_prepared(prepared, [design], policy, outlined=True)
    dispatch, = outlined.dispatches(ir.parse(lowered.text))
    window = dispatch.window().window
    plan = propose_rolling_window(window, AddressWindow("scratchpad", 0, 8192), slots=5,
                                  source_identity=sha256_text(ir.print_custom(dispatch.function)))
    module = materialize_grouped_rolling_window(plan, output_rows=2)
    proof = verify_grouped_rolling_window(module, plan, output_rows=2)
    recipe = {"plan": asdict(plan), "proof": proof}
    compiled = {"input_sha256": sha256_text(lowered.text), "dispatches": [
        {"sites": list(dispatch.sites), "rolling_window": recipe}
    ]}
    source = tmp_path / "placed.mlir"
    source.write_text(lowered.text)
    schedule = tmp_path / "rolling.mlir"
    schedule.write_text(rolling_window_text(module))
    record = tmp_path / "compile-record.json"
    record.write_text(json.dumps(compiled))
    argv = ["schedule", "rolling", str(source), str(schedule), "--compile-record", str(record)]

    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out) == proof
    effects = rolling_effects(schedule.read_text(), plan, output_rows=2)
    assert sum(kind == "stage_row" for kind, _ in effects) == proof["dynamic_stage_rows"]
    assert [row["output_y"] for kind, row in effects if kind == "consume_group"] == [0, 2]
    assert effects[-1] == ("complete", {})
    with pytest.raises(ValueError, match="expansion budget"):
        rolling_effects(schedule.read_text(), plan, output_rows=2, limit=1)

    compiled["input_sha256"] = "0" * 64
    record.write_text(json.dumps(compiled))
    with pytest.raises(ValueError, match="bind the placed MLIR"):
        main(argv)
    compiled["input_sha256"] = sha256_text(lowered.text)

    recipe["plan"]["window"]["dilation"] = [2, 1]
    record.write_text(json.dumps(compiled))
    with pytest.raises(ValueError, match="placed convolution geometry"):
        main(argv)
    recipe["plan"] = asdict(plan)
    record.write_text(json.dumps(compiled))

    schema, = module.attributes
    module.attributes[schema] = builtin.StringAttr("0" * 64)
    schedule.write_text(rolling_window_text(module))
    with pytest.raises(ValueError, match="source/layout identity"):
        main(argv)


def test_admission_uses_the_placed_window_and_declared_storage(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from merlin.oot.repository.rolling import compare_transport

    monkeypatch.setenv("MERLIN_AGENT_AUTHORS_LOWERING", "1")
    root = Path(__file__).resolve().parents[4]
    design = load_design(root / "examples/designs/gemmini/spec")
    program = conv_program({"c": 16, "f": 19, "kernel": 3, "stride": 2, "h": 7, "w": 9})
    prepared = FrontendProgram.from_prepared_ir("forward", program)
    policy = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["direct_convolution"]}}}}
    lowered = lower_prepared(prepared, [design], policy, outlined=True)
    dispatch, = outlined.dispatches(ir.parse(lowered.text))
    memory = {"bytes": 8192, "address_unit": {"bytes": 16}}
    other = SimpleNamespace(name="other_array", software={
        "mappings": {dispatch.mapping: {"operand_storage": "local"}},
        "memories": {"local": memory},
    })
    result = compare_transport(dispatch, other, tmp_path)
    assert result["status"] == "checked" and not result["target_qualification"]
    assert result["additional_cache_bytes"] == 2 * 9 * 16
    assert result["transport_groups_removed"] > 0
    assert result["grouped"]["dynamic_stage_rows"] == result["rolling"]["dynamic_stage_rows"]
    assert "transport_fences_removed" not in result
    memory["bytes"] = result["rolling"]["cache_bytes"]
    refusal = compare_transport(dispatch, other, tmp_path)
    assert refusal["status"] == "refused" and refusal["stage"] == "grouped"
