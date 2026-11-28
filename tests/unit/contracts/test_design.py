"""Public views, typed arithmetic and transfer words without private dependencies."""

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import pytest

from merlin.contracts import evaluate_scalar, load_design, scalar, write_design
from merlin.contracts.isa import decode, decode_payload, encode, encode_payload
from merlin.testgen import generate_matmul

ROOT = Path(__file__).resolve().parents[3]
DESIGNS = ROOT / "examples" / "designs"


@pytest.mark.parametrize("name,count", [("gemmini", 27), ("atlas", 99)])
def test_shared_views_and_all_instruction_layouts(name, count):
    design = load_design(DESIGNS / name / "spec")
    assert design.name == name and len(design.isa["instructions"]) == count
    assert set(design.source_hashes) == {"sw.py", "nums.py", "isa.py", "app.py"}
    for mode in design.isa["instructions"]:
        operands = {field["name"]: field.get("minimum", 0) for field in mode["operands"]}
        word = encode(design.isa["instructions"], mode["id"], operands)
        assert decode(design.isa["instructions"], word) == (mode["id"], operands)
        for form in mode.get("payloads", ()):
            values = {register["register"]: {field["name"]: field.get("minimum", 0)
                                            for field in register["fields"]} for register in form["registers"]}
            if selector := form.get("selector"):
                values[selector["register"]][selector["field"]] = selector["value"]
            packed = encode_payload(mode, form["name"], values)
            assert decode_payload(mode, packed) == (form["name"], values)


def test_geometry_reaches_the_storage_check():
    design = load_design(DESIGNS / "gemmini" / "spec")
    assert design.memory("scratchpad")["rows"] == 16384
    assert design.memory("scratchpad")["row_bytes"] == 16
    assert design.memory("accumulator")["row_bytes"] == 64
    assert design.tile_storage("matmul") == {"bytes": {"scratchpad": 512, "accumulator": 1024}, "fits": True}
    changed = deepcopy(design)
    changed.software["memories"]["scratchpad"]["bytes"] = 256
    assert not changed.tile_storage("matmul")["fits"]
    with pytest.raises(ValueError, match="capacity"):
        generate_matmul(changed, "three_panels")


@pytest.mark.parametrize("case", ["three_panels", "partial_tiles"])
def test_generated_integer_case_matches_mathematical_product(case):
    design = load_design(DESIGNS / "gemmini" / "spec")
    result = generate_matmul(design, case)
    lhs, rhs = result["inputs"]["lhs"], result["inputs"]["rhs"]
    expected = [[sum(a * b for a, b in zip(row, column)) for column in zip(*rhs)] for row in lhs]
    assert result["expected"] == expected
    assert result == generate_matmul(design, case)
    assert result["checks"]["device_execution"] == "not_checked"
    assert result["design_sha256"] == design.sha256


def test_numerical_wrap_is_not_mathematical_unbounded_addition():
    design = load_design(DESIGNS / "gemmini" / "spec")
    functions = design.numerics["functions"]
    assert evaluate_scalar(functions["mac"], 127, 127, (1 << 19) - 1) == -(1 << 19) + 16128
    assert evaluate_scalar(functions["add"], (1 << 31) - 1, 1) == -(1 << 31)
    assert evaluate_scalar(functions["add"], -(1 << 31), -1) == (1 << 31) - 1
    with pytest.raises(ValueError, match="fit"):
        evaluate_scalar(functions["mac"], 128, 0, 0)


def test_generator_refuses_changed_arithmetic_instead_of_emitting_wrong_goldens():
    design = load_design(DESIGNS / "gemmini" / "spec")
    design.numerics["functions"]["mac"] = scalar(
        "mac", [("lhs", 8, True), ("rhs", 8, True), ("partial", 20, True)], [20, True],
        "partial + lhs * rhs + 1")
    with pytest.raises(ValueError, match="mathematical"):
        generate_matmul(design, "three_panels")


def test_atlas_numerics_and_large_or_overflowing_tests_refuse_explicitly():
    with pytest.raises(NotImplementedError, match="FP8/BF16"):
        generate_matmul(load_design(DESIGNS / "atlas" / "spec"), "declared_workload")
    design = load_design(DESIGNS / "gemmini" / "spec")
    with pytest.raises(ValueError, match="budget"):
        generate_matmul(design, "three_panels", max_elements=10)
    design.application["matmuls"][0]["input_bound"] = 128
    with pytest.raises(ValueError, match="operand"):
        generate_matmul(design, "three_panels")
    design.application["matmuls"][0]["input_bound"] = 127
    design.application["matmuls"][0]["k"] = 200_000
    with pytest.raises(ValueError, match="partial sum"):
        generate_matmul(design, "three_panels")


def test_transferred_16_by_64_geometry_round_trip():
    design = load_design(DESIGNS / "gemmini" / "spec")
    mode = next(m for m in design.isa["instructions"] if m["id"] == "MVIN2")
    operands = {r["register"]: {f["name"]: 0 for f in r["fields"]} for r in mode["payloads"][0]["registers"]}
    operands["rs1"]["host_address"] = 0x80000000
    operands["rs2"].update(destination_row=12288, destination_rows=16, destination_columns=64)
    values = encode_payload(mode, "move_in", operands)
    assert values["rs2"] == 12288 | (64 << 32) | (16 << 48)
    assert decode_payload(mode, values)[1] == operands
    operands["rs2"]["destination_rows"] = 32
    with pytest.raises(ValueError, match="bounds"):
        encode_payload(mode, "move_in", operands)


def test_round_trip_preserves_semantics_and_fresh_output(tmp_path):
    design = load_design(DESIGNS / "gemmini" / "spec")
    path = write_design(design, tmp_path / "spec")
    reloaded = load_design(path)
    assert design.record() == reloaded.record() and design.sha256 == reloaded.sha256
    with pytest.raises(FileExistsError):
        write_design(design, path)


@pytest.mark.parametrize("source", [
    'import os\nos.system("touch SENTINEL")',
    'from spec import software\nSOFTWARE = {}',
    'SOFTWARE = __import__("os").system("touch SENTINEL")',
    'SOFTWARE = {"schema": "bad", "schema": "other"}',
    'SOFTWARE = {}\nSOFTWARE = {}',
    'from .nums import NUMERICS as SOFTWARE',
    'SOFTWARE = 1 << 1000000000',
])
def test_source_is_parsed_without_running_python(source, tmp_path):
    design = load_design(DESIGNS / "gemmini" / "spec")
    root = write_design(design, tmp_path / "spec")
    (root / "sw.py").write_text(source)
    with pytest.raises(ValueError):
        load_design(root)
    assert not (tmp_path / "SENTINEL").exists()


def test_conflicting_views_and_equation_types_are_rejected(tmp_path):
    design = load_design(DESIGNS / "gemmini" / "spec")
    design.isa["target"] = "other"
    with pytest.raises(ValueError, match="different targets"):
        design.validate()
    design.isa["target"] = "gemmini"
    design.numerics["functions"]["mac"]["result"] = [32, True]
    with pytest.raises(ValueError, match="types"):
        design.validate()


def test_no_site_packages_or_specir_are_needed():
    script = '''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from merlin.contracts import load_design
for name in ("atlas", "gemmini"):
    assert load_design(Path(sys.argv[2]) / name / "spec").name == name
assert "spec" not in sys.modules
assert "numpy" not in sys.modules and "xdsl" not in sys.modules
'''
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c", script, str(ROOT / "src"), str(DESIGNS)], check=True)


def test_generated_program_is_valid_upstream_mlir():
    import numpy as np
    from merlin.compiler.frontend.ir import parse
    from merlin.verification import reference

    design = load_design(DESIGNS / "gemmini" / "spec")
    test = generate_matmul(design, "three_panels")
    module = parse(test["program"])
    module.verify()
    result, = reference.evaluate(reference.parse(test["program"]),
                                 [np.asarray(test["inputs"][name], dtype=np.int8) for name in ("lhs", "rhs")])
    np.testing.assert_array_equal(result, np.asarray(test["expected"], dtype=np.int32))


def test_cli_writes_fresh_test_and_reports_unsupported_arithmetic(tmp_path, capsys):
    import json
    from merlin.contracts.cli import main

    output = tmp_path / "generated"
    assert main(["generate", str(DESIGNS / "gemmini" / "spec"), "--case", "three_panels", "--out", str(output)]) == 0
    assert (output / "program.mlir").is_file()
    assert json.loads((output / "test.json").read_text())["checks"]["numerical"] == "exact_integer"
    assert main(["generate", str(DESIGNS / "gemmini" / "spec"), "--case", "three_panels", "--out", str(output)]) == 2
    assert main(["generate", str(DESIGNS / "atlas" / "spec"), "--case", "declared_workload", "--out", str(tmp_path / "atlas")]) == 2
    assert "FP8/BF16" in capsys.readouterr().err and not (tmp_path / "atlas").exists()
