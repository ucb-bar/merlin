"""Tests generated from the operations of an ISA view: sizes, operands, expected results and the program they make."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from functools import cache
import importlib.util
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import integer_tile_product, tile_product
from merlin.contracts.isa.operations import format_rows
from merlin.contracts.isa.steps import with_tied
from merlin.contracts.numerics import anchored, mx_block
from merlin.contracts.numerics.arrays import decode, encode
from merlin.contracts.numerics.data_format import BF16, E2M1, E3M2, E4M3, F16, F32, INT8, INT32
from merlin.testgen.isa.cases import Case, check_case, device_programs, example, generate
from merlin.testgen.isa import cases as generator
from merlin.testgen.isa.expected import meaning, unknown
from merlin.testgen.isa.image import Image
from merlin.testgen.isa.program import DATA, FILL, Program, _take, pack
from merlin.testgen.isa.samples import PRODUCT_PROFILES, SCALES
from merlin.testgen.isa.sizes import Description, extents
from merlin.testgen.isa.suite import run_suite, tally

DESIGNS = Path(__file__).resolve().parents[2] / "examples/designs"


@cache
def design(name):
    return Description(load_design(DESIGNS / f"{name}/spec"))


def nums(name):
    """The nums.py of a design as a module."""
    package = f"_{name}_for_generation"
    spec = importlib.util.spec_from_file_location(package, DESIGNS / name / "spec/__init__.py",
                                                  submodule_search_locations=[str(DESIGNS / name / "spec")])
    sys.modules[package] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules[package])
    return importlib.import_module(f"{package}.nums")


def row(target, operation, *formats):
    return next(row for given, row in format_rows(target.operations[operation])
                if tuple(given.values())[:len(formats)] == formats)


def examples(target, operation, formats, sizes, profiles, turns):
    for profile in profiles:
        case = Case("values", operation, row(target, operation, *formats), profile, sizes)
        for turn in range(turns):
            yield example(target, case, np.random.default_rng([turn, len(profile)]), turn)


@pytest.mark.parametrize("kind", [E2M1, E3M2, E4M3, F16, BF16, F32, INT8], ids=lambda kind: kind.mlir)
def test_arrays_are_converted_like_single_numbers(kind):
    rng = np.random.default_rng(0)
    codes = np.arange(1 << kind.bits) if kind.bits <= 8 else rng.integers(0, 1 << kind.bits, 500)
    assert np.array_equal(decode(codes, kind), [float(kind.decode(int(code))) for code in codes], equal_nan=True)
    numbers = np.concatenate([rng.uniform(-1, 1, 500) * min(float(kind.max), 1e6), [0.0, -0.0, 0.5, 1.5, 2.5]])
    assert encode(numbers, kind).tolist() == [kind.encode(float(number)) for number in numbers]


def raw(plane):
    return np.asarray(plane, np.uint8).tobytes()


def integer_reference(a, b, m, n, k):
    return integer_tile_product(raw(a["elements"]), raw(b["elements"]), m, n, k, False), "<u4"


def ordered_reference(a, b, m, n, k):
    return tile_product(raw(a["elements"]), raw(b["elements"].T), m, n, k, True, (1, 15)), "<u2"


def anchored_reference(a, b, m, n, k):
    return anchored.anchored_tile(raw(a["elements"]), raw(b["elements"].T), m=m, n=n, k=k), "<u2"


def lanes():
    return [tuple(lane) for lane in design("mx_gemmini").design.numerics["products"]["mesh"]["sums"]]


def block_reference(a, b, m, n, k):
    return mx_block.mx_fp8_block_product(raw(np.hstack([a["elements"], a["scale0"]])),
                                         raw(np.vstack([b["elements"], b["scale0"]])), m, n, lanes()), "<u2"


def packed_reference(a, b, m, n, k):
    stored = []
    for planes, codes, scales in ((a, a["elements"], a["scale0"].T), (b, b["elements"].T, b["scale0"])):
        both = codes[0::2] | codes[1::2] << 4
        # This reference takes a codebook for every two rows. The hardware has one for sixteen.
        books = raw(np.tile(pack(planes["codebook"].reshape(1, 16), 6), (8, 1))) if "codebook" in planes else b""
        stored.append(raw(both if planes is a else both.T) + raw(scales) + books)
    return mx_block.mx_packed_block_product(*stored, m, n, lanes(), "fp6_lut" if "codebook" in a else "fp4", k), "<u2"


@pytest.mark.parametrize("name, operation, formats, size, reference", [
    ("gemmini", "tile_matmul", ("int8", "int8"), 16, integer_reference),
    ("atlas", "mxu0_matmul", ("fp8", "fp8"), 32, ordered_reference),
    ("atlas", "mxu1_matmul", ("fp8", "fp8"), 32, anchored_reference),
    ("mx_gemmini", "loop_matmul", ("mxfp8", "mxfp8"), 32, block_reference),
    ("mx_gemmini", "loop_matmul", ("mxfp4", "mxfp4"), 32, packed_reference),
    ("mx_gemmini", "loop_matmul", ("mxfp6_lut", "mxfp6_lut"), 32, packed_reference)])
def test_products_follow_nums_as_the_scalar_references_do(name, operation, formats, size, reference):
    target, sizes = design(name), {"m": 16, "n": 16, "k": size}
    for one in examples(target, operation, formats, sizes, PRODUCT_PROFILES, len(SCALES) if name == "mx_gemmini" else 1):
        result = next(iter(one.results.values()))
        data, word = reference(*list(one.drawn.values())[:2], **sizes)
        assert result.known.all(), one.case.detail       # no partial sum leaves its type
        assert np.array_equal(np.frombuffer(data, word).reshape(16, 16), result.planes["elements"]), one.case.detail


def test_a_scaled_store_follows_nums():
    """A negative scale shows that relu comes first."""
    target = design("gemmini")
    narrow = nums("gemmini").GemminiNumerics.narrow_readout
    for operation, relu in (("store_scaled", False), ("store_scaled_relu", True)):
        for one in examples(target, operation, (), {"row": 8, "column": 16}, ("pairs", "close", "random"), 4):
            result, scale = one.results["y"], int(one.drawn["scale"]["elements"])
            for x, y, known in zip(decode(one.drawn["x"]["elements"], INT32).ravel(), decode(
                    result.planes["elements"], INT8).ravel(), result.known.ravel()):
                assert not known or y == narrow(int(x), scale, relu), (x, hex(scale))
        x = np.array([[4.0, -4.0]])
        found = meaning(target.operations[operation], {"x": x, "scale": -0.5}, {"row": 1, "column": 2}, {"y": INT8})["y"]
        assert found.tolist() == [[narrow(int(number), F32.encode(-0.5), relu) for number in x[0]]]


def test_packed_operands_lie_as_nums_says():
    target = design("mx_gemmini")
    program, packed = Program(target), nums("mx_gemmini").FP4_QUAD
    one, = examples(target, "loop_matmul", ("mxfp4",), {"m": 32, "n": 32, "k": 32}, ("random",), 1)
    program.add(one)
    loop = next(use for use in program.uses if use.operation == "loop_matmul")
    for name, role in (("a", "activation"), ("b", "weight")):
        start, pitch = loop.arguments[name] - DATA, loop.arguments[f"{name}.pitch"]
        codes = one.drawn[name]["elements"]
        for index in np.ndindex(codes.shape):
            byte, bit = packed.storage_offset(role, *index, pitch)
            assert program.data[start + byte] >> bit & 15 == codes[index]


def test_sizes_come_from_what_can_be_lowered():
    def found(name, operation, *formats):
        target = design(name)
        return {index: (e.step, e.tile, e.maximum) for index, e in extents(
            target, operation, row(target, operation, *formats)).items()}

    assert found("gemmini", "move_in") == {"row": (1, 16, 16), "column": (1, 16, 64)}
    assert found("atlas", "mxu0_matmul") == dict.fromkeys("mkn", (32, 32, 32))
    assert found("mx_gemmini", "loop_matmul", "mxfp8") == {"m": (1, 32, 512), "k": (32, 32, 2048), "n": (32, 32, 512)}
    assert found("mx_gemmini", "loop_matmul", "mxfp4") == {"m": (32, 32, 512), "k": (32, 32, 4096), "n": (32, 32, 512)}


@pytest.mark.parametrize("name, only, skipped", [
    ("gemmini", None, {"loop_matmul", "loop_residual_add", "loop_convolution", "loop_depthwise_convolution"}),
    ("atlas", None, set()),
    ("mx_gemmini", ["loop_matmul", "vpu_adds", "requantize"], set())])
def test_every_case_can_be_lowered_and_other_formats_are_refused(name, only, skipped):
    target = design(name)
    cases = list(generate(target, only))
    assert {case.operation for case in cases if case.group == "skipped"} == skipped
    checks = sum((check_case(target, case) for case in cases if case.group != "skipped"), Counter())
    assert checks["unsupported formats refused"] and checks["values cases"] and checks["shape cases"]


def right_memory(program):
    """The result memory of a device that computes everything right."""
    memory = np.full(program.size, FILL, np.uint8)
    for region in program.regions:
        for number, line in enumerate(pack(_take(region.codes, region.place), region.bits)):
            memory[region.start + number * region.pitch:][:len(line)] = line
    return memory


def test_a_result_without_any_known_element_does_not_count_as_compared():
    target, rows = design("mx_gemmini"), {}     # the square root of a negative number has no value to compare with
    programs, *_ = device_programs(target, generate(target, ["vpu_rsqrt"]))
    assert not [problem for program in programs.values()
                for problem in tally(target, program, program.compare(right_memory(program)), rows)]
    (counted,), known = rows.values(), [region.known.any() for one in programs.values() for region in one.regions]
    assert (counted["results"], counted["not compared"]) == (sum(known), known.count(False)) and not all(known)


def test_a_wrong_result_is_noticed():
    target = design("mx_gemmini")
    cases = [case for case in generate(target, ["vpu_add", "requantize"]) if case.detail == "one tile"]
    programs, refused, _ = device_programs(target, cases)
    (program,), (reason,) = programs.values(), refused.values()
    assert "codebook" in reason
    memory = right_memory(program)
    assert not any(found["problems"] for found in program.compare(memory))
    for number, region in enumerate(program.regions):
        wrong = memory.copy()
        wrong[region.start + 1] ^= 0x40
        assert [bool(found["wrong"]) for found in program.compare(wrong)] == [
            place == number for place in range(len(program.regions))]
        wrong = memory.copy()
        wrong[region.start + region.pitch * len(region.place)] = 0
        assert "outside" in program.compare(wrong)[number]["problems"][0]


@pytest.mark.parametrize("name, operation", [("atlas", "mxu0_matmul_accumulate"), ("atlas", "mxu1_matmul_accumulate")])
def test_an_accumulating_product_goes_on_with_what_its_result_held(name, operation):
    target, sizes = design(name), {"m": 32, "n": 32, "k": 32}
    one, = examples(target, operation, ("fp8", "fp8"), sizes, ("random",), 1)
    a, b, start = (decode(one.drawn[key]["elements"], kind) for key, kind in (("a", E4M3), ("b", E4M3), ("c", BF16)))
    result = decode(one.results["c"].planes["elements"], BF16)
    assert np.abs(result - (start + a @ b)).max() <= 2.0**-5 * np.abs(a @ b).max() < np.abs(start).max()


def image(target, operation, **sizes):
    """The commands of an image with one use, and the words of the whole image."""
    record = target.operations[operation]
    case = Case("shape", operation, record["formats"][0], "", {**record["sizes"], **sizes})
    program = Image(target)
    program.add(example(target, case, np.random.default_rng(0), show=True))
    return program._instructions(1 << 31)


def renamed(target):
    """The same device with other names for its instructions, their fields, its memories and its registers."""
    words = {word for mode in target.isa["instructions"] for word in (
        mode["id"], *(row["name"] for row in mode["operands"]), *(row["register_file"] for row in mode.get("register_operands", ())))}
    words = (words | {*target.isa["csrs"], *target.design.software["memories"]}) - {"csr"}
    pattern = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(sorted(words, key=len, reverse=True)) + r")(?![A-Za-z0-9_])")
    isa, software = (json.loads(pattern.sub(r"other_\1", json.dumps(view))) for view in (target.isa, target.design.software))
    return Description(replace(target.design, isa=isa, software=software))


def test_an_image_carries_operands_over_every_memory_and_knows_no_names():
    target = design("atlas")
    waits = {*target.design.software["programming"]["wait_instructions"], "LUI", "ADDI"}
    for operation, sizes, expected in (
            ("transpose", {}, "DMA_CONFIG_ANY DMA_LOAD_ANY VLOAD VTRPOSE_XLU VSTORE DMA_STORE_ANY ECALL"),
            ("transfer_in", {"byte": 64}, "DMA_CONFIG_ANY DMA_LOAD_ANY DMA_STORE_ANY ECALL"),
            # What is in a weight slot shows in a product.
            ("mxu1_load_weights", {}, "DMA_CONFIG_ANY DMA_LOAD_ANY VLOAD DMA_LOAD_ANY VLOAD VMATPUSH_W_MXU1 VMATMUL_MXU1 "
                                      "VMATPOP_BF16_MXU1 VSTORE VSTORE DMA_STORE_ANY ECALL")):
        program = image(target, operation, **sizes)
        assert [name for name, _ in program if name not in waits] == expected.split()
        other = image(renamed(target), operation, **sizes)
        assert [name.removeprefix("other_") for name, _ in other] == [name for name, _ in program]
        assert [list(fields.values()) for _, fields in other] == [list(fields.values()) for _, fields in program]


X, MASK, OLD = np.array([[1.0, 5, -2], [4, 0, 3]]), np.array([[1.0, 0, 1], [0, 0, 1]]), np.full((2, 3), 9.0)
TILE = ["i", "j"]


@pytest.mark.parametrize("steps, operands, values, expected", [
    ([{"kind": "add", "inputs": ["x", "x"], "result": "sum"}, {"kind": "select", "inputs": ["mask", "sum", "old"]}],
     {"mask": TILE, "x": TILE, "old": TILE, "y": TILE}, {"mask": MASK, "old": OLD}, {"y": np.where(MASK, 2 * X, OLD)}),
    ([{"kind": "mul", "inputs": ["x", "old"], "result": "y"}, {"kind": "add", "inputs": ["x", "old"], "result": "z"}],
     {"x": TILE, "old": TILE, "y": TILE, "z": TILE}, {"old": OLD}, {"y": X * OLD, "z": X + OLD}),
    ([{"kind": "leaky_relu", "attributes": {"slope": "s"}}, {"kind": "reduce_max", "attributes": {"axes": ["i"]}}],
     {"x": TILE, "s": [], "y": ["j"]}, {"s": 0.5}, {"y": np.array([4.0, 5, 3])}),
    ([{"kind": "take", "attributes": {"axis": "j"}}], {"x": TILE, "at": ["n"], "y": ["i", "n"]}, {"at": np.array([2.0, 0])},
     {"y": X[:, [2, 0]]}),
    ([{"kind": "pad", "attributes": {"amounts": {"j": ["low", 1]}, "value": 7}}], {"x": TILE, "y": ["i", "n"]}, {},
     {"y": np.pad(X, [(0, 0), (2, 1)], constant_values=7)}),
    ([{"kind": "slice", "attributes": {"axis": "j", "start": 1}}], {"x": TILE, "y": ["n", "i"]}, {}, {"y": X[:, 1:].T}),
    ([{"kind": "reverse", "attributes": {"axis": ["i"]}}], {"x": TILE, "y": TILE}, {}, {"y": X[::-1]}),
], ids=["mask", "two results", "operand as slope", "lookup", "pad", "slice", "reverse"])
def test_a_step_names_its_inputs_attributes_and_result(steps, operands, values, expected):
    record = {"steps": steps, "operands": operands, "results": [name for name in ("y", "z") if name in operands]}
    sizes = with_tied(record, {"i": 2, "j": 3, "low": 2, **({"n": 2} if "at" in operands else {})})
    found = meaning(record, {"x": X, **values}, sizes)
    assert {name: result.tolist() for name, result in found.items()} == {name: result.tolist() for name, result in expected.items()}


@pytest.mark.parametrize("kind", ["bitcast", "ctlz", "bitwise_not", "reshape"])
def test_a_kind_without_a_computed_result_is_refused(kind):
    target = design("atlas")
    isa = deepcopy(target.isa)
    isa["operations"]["move"]["kind"] = kind
    changed = Description(replace(target.design, isa=isa))
    assert kind in unknown(changed, "move", changed.operations["move"]["formats"][0])


def test_an_error_in_one_row_leaves_the_others(tmp_path, monkeypatch):
    def draw(target, operation, *rest):
        if operation == "vpu_sub":
            raise KeyError("sub")
        return original(target, operation, *rest)

    original = generator.draw
    monkeypatch.setattr(generator, "draw", draw)
    report = run_suite(design("mx_gemmini").design, tmp_path, only=["vpu_sub", "vpu_add"])
    assert report["problems"] == ["vpu_sub bf16 x bf16 x bf16: the generator stops with KeyError: 'sub'"]
    assert report["not run"] == {} and (tmp_path / "shape0/shape0.c").is_file()


def test_a_design_without_operations_is_a_problem(tmp_path):
    full = design("atlas").design
    application = {key: value for key, value in full.application.items() if key != "formats"}
    report = run_suite(replace(full, isa={**full.isa, "operations": {}}, application=application), tmp_path)
    assert report["problems"] == ["atlas describes no operation"]
