"""Public views, typed arithmetic and transfer words without private dependencies."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tests.assertions import raises

from merlin.contracts.structure import component_specs
from merlin.contracts import evaluate_scalar, load_design, scalar, write_design
from merlin.contracts.isa import decode, decode_payload, encode, encode_payload
from merlin.testgen import generate_matmul

ROOT = Path(__file__).resolve().parents[3]
DESIGNS = ROOT / "examples" / "designs"


@pytest.mark.parametrize("root", component_specs(DESIGNS), ids=lambda path: path.parent.name)
def test_inspection_exposes_the_selected_transfer_and_lane_contracts(root, capsys):
    from merlin.contracts.cli import main

    design = load_design(root)
    assert main(["inspect", str(root)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["transfers"] == design.software.get("transfers", {})
    mappings = design.software.get("elementwise_mappings", {})
    assert set(summary["elementwise_mappings"]) == set(mappings)
    for name, operations in summary["elementwise_mappings"].items():
        assert operations == design.numerics["elementwise"][mappings[name]["semantics"]]["operations"]


@pytest.mark.parametrize("root", component_specs(DESIGNS), ids=lambda path: path.parent.name)
def test_shared_views_and_all_instruction_layouts(root, tmp_path):
    design = load_design(root)
    assert design.name == root.parent.name and design.isa["instructions"]
    assert set(design.source_hashes) == {path.name for path in root.glob("*.py")}
    assert design.source_hashes == {
        name: sha256((root / name).read_bytes()).hexdigest()
        for name in design.source_hashes
    }
    assert load_design(write_design(design, tmp_path / "snapshot")).sha256 == design.sha256
    for mode in design.isa["instructions"]:
        for upper in (False, True):
            _check_encoding(design.isa["instructions"], mode, upper)


def _check_encoding(instructions, mode, upper):
    """Exercise both aligned endpoints of each field, respecting variant tags."""
    def boundary(field):
        step = field.get("step", 1)
        if upper:
            limit = field.get("maximum", (1 << field["width"]) - 1)
            return limit - limit % step
        minimum = field.get("minimum", 0)
        return minimum + (-minimum) % step

    def values(fields):
        return {field["name"]: boundary(field) for field in fields}

    operands = values(mode["operands"])
    assert decode(instructions, encode(instructions, mode["id"], operands)) == (mode["id"], operands)
    for form in mode.get("payloads", ()):
        inputs = {reg["register"]: values(reg["fields"]) for reg in form["registers"]}
        if selector := form.get("selector"):
            inputs[selector["register"]][selector["field"]] = selector["value"]
        encoded = encode_payload(mode, form["name"], inputs)
        assert decode_payload(mode, encoded) == (form["name"], inputs)


def test_geometry_reaches_the_storage_check():
    design = load_design(DESIGNS / "gemmini" / "spec")
    assert design.memory("scratchpad")["rows"] == 16384
    assert design.memory("scratchpad")["row_bytes"] == 16
    assert design.memory("accumulator")["row_bytes"] == 64
    assert design.tile_storage("matmul") == {"bytes": {"scratchpad": 512, "accumulator": 1024}, "fits": True}
    changed = deepcopy(design)
    changed.software["memories"]["scratchpad"]["bytes"] = 256
    assert not changed.tile_storage("matmul")["fits"]
    with raises(ValueError, contains="capacity"):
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
    with raises(ValueError, contains="fit"):
        evaluate_scalar(functions["mac"], 128, 0, 0)


def test_a_scalar_shift_takes_a_constant_amount_from_0_to_63():
    halved = scalar("halved", [("x", 32, True)], [32, True], "x >> 1")
    assert [evaluate_scalar(halved, x) for x in (7, -7, -(1 << 31))] == [3, -4, -(1 << 30)]
    for amount in ("x", "64", "-1", "1 + 1"):
        with raises(ValueError, contains="constant amount from 0 to 63"):
            scalar("halved", [("x", 32, True)], [32, True], f"x >> {amount}")


def test_generator_refuses_changed_arithmetic_instead_of_emitting_wrong_goldens():
    design = load_design(DESIGNS / "gemmini" / "spec")
    design.numerics["functions"]["mac"] = scalar(
        "mac", [("lhs", 8, True), ("rhs", 8, True), ("partial", 20, True)], [20, True],
        "partial + lhs * rhs + 1")
    with raises(ValueError, contains="mathematical"):
        generate_matmul(design, "three_panels")


def test_atlas_numerics_and_large_or_overflowing_tests_refuse_explicitly():
    with raises(NotImplementedError, contains="FP8/BF16"):
        generate_matmul(load_design(DESIGNS / "atlas" / "spec"), "declared_workload")
    design = load_design(DESIGNS / "gemmini" / "spec")
    with raises(ValueError, contains="budget"):
        generate_matmul(design, "three_panels", max_elements=10)
    design.application["matmuls"][0]["input_bound"] = 128
    with raises(ValueError, contains="operand"):
        generate_matmul(design, "three_panels")
    design.application["matmuls"][0]["input_bound"] = 127
    design.application["matmuls"][0]["k"] = 200_000
    with raises(ValueError, contains="partial sum"):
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
    with raises(ValueError, contains="bounds"):
        encode_payload(mode, "move_in", operands)


def test_round_trip_preserves_semantics_and_fresh_output(tmp_path):
    design = load_design(DESIGNS / "gemmini" / "spec")
    path = write_design(design, tmp_path / "spec")
    reloaded = load_design(path)
    assert design.record() == reloaded.record() and design.sha256 == reloaded.sha256
    with pytest.raises(FileExistsError):
        write_design(design, path)


def test_a_negative_decimal_survives_the_round_trip(tmp_path):
    design = load_design(DESIGNS / "gemmini" / "spec")
    design.application["acceptance"]["lowest"] = -1.5
    assert load_design(write_design(design, tmp_path / "spec")).application["acceptance"]["lowest"] == -1.5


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
    with raises(ValueError, contains="different targets"):
        design.validate()
    design.isa["target"] = "gemmini"
    design.numerics["functions"]["mac"]["result"] = [32, True]
    with raises(ValueError, contains="types"):
        design.validate()


@pytest.mark.parametrize("stated", [
    {}, [1.0], None, {"arithmetic": 2}, {"arithmetic_per_element": -1}, {"float_per_element": True},
    {"data_bytes_per_output_byte": "0.5"}, {"arithmetic_per_element": float("inf")},
])
def test_malformed_host_work_limits_are_rejected(stated):
    design = load_design(DESIGNS / "atlas" / "spec")
    with raises(ValueError, contains="host_work_limits"):
        replace(design, software={**design.software, "host_work_limits": stated})


def test_no_site_packages_are_needed(tmp_path):
    # Copy the reader, reference, generator and the bundled design packages.
    # The isolated interpreter reads every bundled design with the standard library alone.
    source_root = tmp_path / "src"
    package = source_root / "merlin"
    package.mkdir(parents=True)
    shutil.copyfile(ROOT / "src/merlin/__init__.py", package / "__init__.py")
    (package / "common").mkdir()
    for name in ("__init__.py", "digest.py"):
        shutil.copyfile(ROOT / "src/merlin/common" / name, package / "common" / name)
    for name in ("contracts", "testgen"):
        shutil.copytree(ROOT / "src/merlin" / name, package / name, ignore=shutil.ignore_patterns("__pycache__"))
    (package / "verification").mkdir()
    for name in ("__init__.py", "design_reference.py"):
        shutil.copyfile(ROOT / "src/merlin/verification" / name, package / "verification" / name)
    descriptions = tmp_path / "examples/designs"
    for source in DESIGNS.glob("*/spec"):
        name = source.parent.name
        dest = descriptions / name
        shutil.copytree(source, dest / "spec", ignore=shutil.ignore_patterns("__pycache__"))
    script = '''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from merlin.contracts import load_design
from merlin.testgen import generate_matmul
from merlin.contracts.structure import component_specs
for source in component_specs(Path(sys.argv[2])):
    assert load_design(source).name == source.parent.name
gemmini = load_design(Path(sys.argv[2]) / "gemmini" / "spec")
test = generate_matmul(gemmini, "three_panels")
assert test["checks"]["reference_matches_mathematical_product"]
from merlin.contracts import write_design
snapshot = write_design(gemmini, Path(sys.argv[2]) / "gemmini-snapshot")
assert load_design(snapshot).record() == gemmini.record()
mx = load_design(Path(sys.argv[2]) / "mx_gemmini" / "spec")
try:
    generate_matmul(mx, "query_projection")
except NotImplementedError:
    pass
else:
    raise AssertionError("MX floating-point execution was incorrectly admitted")
assert "spec" not in sys.modules
assert "lib" not in sys.modules
assert "numpy" not in sys.modules and "xdsl" not in sys.modules
assert not any(name.startswith("merlin.compiler") for name in sys.modules)
'''
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c", script, str(source_root), str(descriptions)],
                   cwd=tmp_path, check=True)


def test_mx_storage_precision_and_scale_policy_are_not_int8_gemmini():
    design = load_design(DESIGNS / "mx_gemmini" / "spec")
    assert design.numerics["formats"]["operand"] == {
        "kind": "floating", "name": "fp8.e4m3.raw", "bits": 8,
        "binary": {"exponent_bits": 4, "fraction_bits": 3, "bias": 7},
    }
    assert design.memory("accumulator")["rows"] == 512
    assert design.memory("accumulator")["row_bytes"] == 128
    assert design.memory("accumulator")["row_elements"] == 64
    assert design.memory("accumulator")["banks"] is None
    assert design.tile_storage("projection")["bytes"]["accumulator"] == 512
    policy = design.numerics["policy"]
    assert policy["scale_block"] == 32
    assert policy["operand_scale"]["bias"] == 127 and policy["operand_scale"]["nonfinite_code"] == 255
    projections = {p["name"]: p for p in policy["projection_formats"]}
    assert projections["fp6"]["elements_per_byte"] == 2 and projections["fp6"]["codebook_bytes"] == 12
    assert projections["fp4"]["elements_per_byte"] == 2 and projections["fp8"]["elements_per_byte"] == 1
    assert len(policy["lane_precision_by_mesh"]["16"]) == 16
    with raises(NotImplementedError, contains="MX block-scaled"):
        generate_matmul(design, "query_projection")


def test_mx_scale_addresses_and_disabled_features_are_preserved():
    from merlin.contracts.isa.transitions import Controllers

    design = load_design(DESIGNS / "mx_gemmini" / "spec")
    modes = {m["id"]: m for m in design.isa["instructions"]}
    packed = encode_payload(modes["LOOP_WS_CONFIG_SCALES"], "loop_ws_config_scales",
                            {"rs1": {"a": 0x400000}, "rs2": {"b": 0x500000}})
    assert packed == {"rs1": 0x400000, "rs2": 0x500000}
    assert modes["MX_SCALE_FMT"]["payloads"][0]["availability"] == "disabled"
    assert modes["LOOP_WS_CONFIG_SPAD_C"]["payloads"][0]["availability"] == "reserved"
    # The launch samples both halves of the mask, even if B was configured before the mask.
    guard = Controllers(design.isa).requirements["LOOP_WS"]
    assert {"LOOP_WS_CONFIG_KMIX", "LOOP_WS_CONFIG_KMASK.low64", "LOOP_WS_CONFIG_KMASK.high64"} <= guard.names


def test_mx_tile_payloads_encode_the_selected_rtl_fields():
    design = load_design(DESIGNS / "mx_gemmini" / "spec")
    modes = {m["id"]: m for m in design.isa["instructions"]}
    preload = modes["PRELOAD"]
    rs1, rs2 = (7 << 55) | (16 << 48), (9 << 55) | (16 << 48) | (5 << 39)
    name, args = decode_payload(preload, {"rs1": rs1, "rs2": rs2})
    assert args["rs1"]["preload_tile_k"] == 7
    assert args["rs2"]["destination_tile_i"] == 9 and args["rs2"]["destination_tile_j"] == 5
    assert encode_payload(preload, name, args) == {"rs1": rs1, "rs2": rs2}
    _, store = decode_payload(modes["STORE_SPAD"], {"rs1": 0, "rs2": 1 << 63})
    assert store["rs2"]["source_bf16"] == 1

    bounds = modes["LOOP_WS_CONFIG_SPAD_AB"]
    assert encode_payload(bounds, "loop_ws_config_spad_ab",
                          {"rs1": {"a": 16383}, "rs2": {"b": 16384}}) == {"rs1": 16383, "rs2": 16384}
    with raises(ValueError, contains="b: value"):
        encode_payload(bounds, "loop_ws_config_spad_ab", {"rs1": {"a": 0}, "rs2": {"b": 16385}})

    move = modes["MVIN"]
    # The configured zero-stride stream can repeat one host row across a 32-row tile.
    name, args = decode_payload(move, {"rs1": 4096, "rs2": (32 << 48) | (16 << 32)})
    assert args["rs2"]["destination_rows"] == 32
    assert encode_payload(move, name, args)["rs2"] == (32 << 48) | (16 << 32)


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
