from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import arith, tensor
from xdsl.dialects.builtin import AffineMapAttr, bf16
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap

from merlin.compiler.frontend import ir
from merlin.compiler.interface.operation import WHOLE, Step
from merlin.compiler.interface.pooling import Pool
from merlin.compiler.interface.rounding import Rounding
from merlin.compiler.placement.outlined import dispatches
from merlin.contracts import load_design
from merlin.infra.toolchains import ToolNotFound
from merlin.oot.grading.operation_programs import program as operation_program
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.image_program import is_one_image, link, split
from merlin.verification.reference import evaluate, parse, storage_dtype

SHAPE = 3, 40


@pytest.fixture(scope="module")
def design():
    return load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")


def program(design, *, negate):
    """``(a + b) * b``, on request with a negation on the host in between."""
    steps = [Step(name, (name,), (WHOLE, WHOLE), *SHAPE, ("bf16", "bf16")) for name in ("add", "mul")]
    module = ir.parse(operation_program(design, steps, [[0, 1], [(0, 0), 1]]))
    if negate:
        block = ir.entry_function(module).body.block
        first, second, _ = block.ops
        value = first.results[0]
        empty, body = tensor.EmptyOp([], value.type), Block(arg_types=[bf16, bf16])
        negated = arith.NegfOp(body.args[0])
        body.add_ops((negated, YieldOp(negated.result)))
        host = GenericOp([value], [empty.tensor], Region(body), [AffineMapAttr(AffineMap.identity(2))] * 2,
                         [IteratorTypeAttr.parallel()] * 2, [value.type])
        block.insert_ops_before((empty, host), second)
        second.operands[0] = host.results[0]
    return module


def run(module, arguments):
    values = [np.frombuffer(value, storage_dtype("bf16")).reshape(SHAPE) for value in arguments]
    return [value.tobytes() for value in evaluate(module, values)]


def test_device_calls_share_an_image_until_they_need_the_host(design):
    """The second call reads b again, and the image gets it once."""
    joined, = split(program(design, negate=False), design)
    assert joined.interface.count("func.call") == 2
    assert joined.arguments == (0, 1)
    assert len(split(program(design, negate=False), design, limit=1)) == 2
    assert len(split(program(design, negate=True), design)) == 2


def test_what_reads_a_result_that_may_be_off_starts_a_new_image():
    """An average has a tolerance. The other operations are exact, also with a rounding that differs from the program."""
    nvdla = load_design(Path(__file__).resolve().parents[3] / "examples/designs/nvdla/spec")
    rounding, shape = {"ties": "away", "program": Rounding("even")}, (1, 8, 8, 4)
    average = Pool("average_pool", ("pooling_nhwc_mean", "quantize"), shape, (2, 2), (1, 1), "i8", **rounding)
    largest = Pool("max_pool", ("pooling_nhwc_max",), average.result, (2, 2), (1, 1), "i8")
    apart = ir.parse(operation_program(nvdla, [average, largest, largest], [[0], [(0, 0)], [1]]))
    assert not is_one_image(apart, nvdla)
    images = [[row.mapping for row in dispatches(ir.parse(image.interface))] for image in split(apart, nvdla)]
    assert images == [["average_pool", "max_pool"], ["max_pool"]]

    rounding["program"] = Rounding("even", ((("mul", 0.5),),))
    scale = Step("scale", ("mul", "quantize"), (WHOLE, 0.5), 8, 8, ("i8", "i8"), **rounding)
    together = ir.parse(operation_program(nvdla, [average, scale, scale], [[0], [1], [(1, 0)]]))
    assert is_one_image(together, nvdla) and len(split(together, nvdla)) == 1


def test_host_and_images_give_the_result_of_the_whole_program(design, tmp_path):
    try:
        llvm_tool("mlir-opt")
    except ToolNotFound as error:
        pytest.skip(str(error))
    module, rng = program(design, negate=True), np.random.default_rng(0)
    arguments = [rng.normal(size=SHAPE).astype(storage_dtype("bf16")).tobytes() for _ in range(2)]
    expected = run(module, arguments)

    images = split(module, design)
    host = link(module, images, tmp_path / "host")
    assert host(arguments, lambda index, values: run(parse(images[index].interface), values)) == expected

    def broken(index, values):
        raise RuntimeError("the device stopped")

    with pytest.raises(RuntimeError, match="the device stopped"):
        host(arguments, broken)
