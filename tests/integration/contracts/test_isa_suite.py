"""Generated tests of the bundled designs on their functional simulators, and the second check with PyTorch."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.operations import format_rows, steps
from merlin.contracts.numerics.arrays import decode
from merlin.contracts.numerics.data_format import IntegerType
from merlin.oot.engines import PinMismatch, ToolsMissing, select
from merlin.runtime.toolchain import Tools
from merlin.testgen.isa import run_suite
from merlin.testgen.isa.cases import device_programs, generate, known_examples
from merlin.testgen.isa.expected import meaning, within
from merlin.testgen.isa.program import execute
from merlin.testgen.isa.samples import elementwise
from merlin.testgen.isa.sizes import Description, Unsupported, terms

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"


def simulator(name):
    try:
        tools = Tools.find()
        return {"tools": tools, "engine": select(name, fidelity="functional", tools=tools, design=DESIGNS / name).engine}
    except (ToolsMissing, PinMismatch) as error:
        pytest.skip(str(error))


@pytest.mark.parametrize("name, only", [
    ("gemmini", None), ("mx_gemmini", ["loop_matmul", "vpu_adds", "vpu_expsum", "requantize", "move_in", "move_out"])])
def test_the_simulator_computes_what_the_description_says(name, only, tmp_path):
    report = run_suite(load_design(DESIGNS / name / "spec"), tmp_path, only=only, **simulator(name))
    assert not report["problems"] and {title.split()[0] for title in report["device"]} >= set(only or ["store_scaled"])


def test_a_format_switch_that_is_left_out_is_noticed(tmp_path):
    chosen, target = simulator("mx_gemmini"), Description(load_design(DESIGNS / "mx_gemmini/spec"))
    cases = [case for case in generate(target, ["loop_matmul"]) if case.group == "switch"
             and {case.row["a"], case.before.row["a"]} == {"mxfp8", "mxfp6"}]
    program = device_programs(target, cases)[0]["switch0"]
    commands = program.commands()
    switch = [place for place, command in enumerate(commands) if "a_format" in command.fields][-1]
    assert not any(found["problems"] for found in program.compare(execute(program, "right", tmp_path, **chosen)))
    memory = execute(program, "wrong", tmp_path, **chosen, commands=commands[:switch] + commands[switch + 1:])
    assert any(found["wrong"] for found in program.compare(memory))


# The PyTorch operators that the bundled designs need, and a few more forms of some of them.
OPERATORS = """_to_copy.default abs.default add.Tensor addmm.default amax.default amin.default clamp.default clone.default
    conv2d.default cos.default div.Tensor exp.default expand.default full.default log2.default max_pool2d.default
    maximum.default minimum.default mm.default mul.Tensor permute.default pow.Scalar pow.Tensor_Scalar reciprocal.default
    relu.default round.default rsqrt.default select.int sin.default sqrt.default sub.Tensor sum.dim_IntList tanh.default unsqueeze.default
    convolution.default matmul.default linear.default square.default""".split()


@pytest.fixture(scope="module")
def table():
    pytest.importorskip("torch")
    from merlin.testgen.support.aten import aten_table
    return aten_table({f"aten.{name}" for name in OPERATORS}, processes=4)[0]


def use(target, operation, row):
    """Small sizes and operands, for index lists of any kind."""
    record = target.operations[operation]
    maps, parts = record["operands"], [terms(index) for axes in record["operands"].values() for index in axes]
    sizes = {name: 2 + place % 4 for place, name in enumerate(dict.fromkeys(name for added, _ in parts for name in added))}
    sizes |= {name: 2 if "stride" in name else 1 for added, _ in parts for name in added.values() if name}
    sizes |= {name: 0 for _, subtracted in parts for name in subtracted}
    values, rng = {}, np.random.default_rng(0)
    for side, (name, axes) in enumerate(maps.items()):
        if name not in record.get("constants", {}) and (name not in record["results"] or name == record.get("init")):
            shape = [1 + sum((sizes[index] - 1) * (sizes[factor] if factor else 1) for index, factor in terms(axis)[0].items())
                     for axis in axes]
            kind = target.formats[row[name]].element
            number = decode(elementwise(kind, shape, rng, "small", side=side), kind)
            values[name] = np.abs(number) if set(steps(record)) & {"log2", "sqrt", "rsqrt"} or name == "scale" else number
    return sizes, values


@pytest.mark.parametrize("name, without", [
    ("gemmini", set()), ("atlas", {"load_scale", "set_scale"}),
    ("mx_gemmini", {"load_activation_scales", "load_weight_scales", "load_codebooks", "requantize", "requantize_resident",
                    "store_quantized"})])
def test_every_pytorch_program_computes_its_operation(name, without, table):
    from merlin.testgen.isa.pytorch import aten_calls, run

    target, missing = Description(load_design(DESIGNS / name / "spec")), set()
    for operation, record in target.operations.items():
        for formats, row in format_rows(record):
            try:
                programs = aten_calls(target, operation, row, table)
            except Unsupported:
                missing.add(operation)
                continue
            sizes, values = use(target, operation, row)
            last = target.formats[row[record["results"][-1]]]
            for program in programs:
                given = {key: np.zeros_like(x) if key in program.when else x for key, x in values.items()}
                wanted = meaning(record, given, sizes, None if last.scales else last.element)
                for result, found in run(program, sizes, given).items():
                    kind = target.formats[row[result]].element
                    near = {"relative": 0.05, "absolute": 1 if isinstance(kind, IntegerType) else 0.01}
                    assert found.shape == wanted[result].shape and within(found, wanted[result], near, kind).all(), (
                        operation, formats, program.calls)
    assert missing == without


def test_pytorch_notices_wrong_arithmetic_in_nums(table):
    from merlin.testgen.isa.pytorch import compare

    design = load_design(DESIGNS / "mx_gemmini/spec")
    right = design.numerics["products"]["mesh"]
    for product, wrong in ((right, False), ({**right, "fraction_bits": 1}, True)):
        numerics = {**design.numerics, "products": {"mesh": product}}
        target = Description(replace(design, numerics=numerics))
        cases = [case for case in generate(target, ["loop_matmul"]) if case.detail == "normal"]
        report = compare(target, known_examples(target, cases[:1]), table)
        assert [bool(row["wrong"]) for row in report.values()] == [wrong]
