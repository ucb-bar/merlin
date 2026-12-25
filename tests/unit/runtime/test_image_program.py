from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import arith, func, tensor
from xdsl.dialects.builtin import AffineMapAttr, bf16
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap

from merlin.compiler.frontend import ir
from merlin.compiler.interface.tiles import PINS, tile_program
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import evaluate_virtual_tile
from merlin.infra.toolchains import ToolNotFound
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.image_program import link, on_host, split

MAPPING = "mxu1_matmul"


@pytest.fixture(scope="module")
def design():
    return load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")


def program(design, *, negate):
    """``tile(a, b, tile(a, b, seed))``, on request with a negation on the host in between."""
    module = ir.parse(tile_program(design, MAPPING, seeded=True, outlined=True))
    block = ir.entry_function(module).body.block
    call, returned = block.ops
    value = call.results[0]
    if negate:
        empty = tensor.EmptyOp([], value.type)
        body = Block(arg_types=[bf16, bf16])
        negated = arith.NegfOp(body.args[0])
        body.add_ops((negated, YieldOp(negated.result)))
        host = GenericOp([value], [empty.tensor], Region(body), [AffineMapAttr(AffineMap.identity(2))] * 2,
                         [IteratorTypeAttr.parallel()] * 2, [value.type])
        block.insert_ops_before((empty, host), returned)
        value = host.results[0]
    pins = {key: outlined.dispatches(module)[0].attributes[key] for key in PINS}
    again = outlined.insert_tile(module, design, MAPPING, [*block.args[:2], value], value.type, pins)
    block.insert_op_before(again, returned)
    returned.operands = again.results
    return module


def test_device_calls_share_an_image_until_they_need_the_host(design):
    joined, = split(program(design, negate=False), design)
    assert joined.interface.count("func.call") == 2
    # The second call reads the first two arguments again. The image gets them once.
    assert joined.arguments == (0, 1, 2)
    assert len(split(program(design, negate=False), design, limit=1)) == 2
    assert len(split(program(design, negate=True), design)) == 2


def test_host_and_images_give_the_result_of_the_whole_program(design, tmp_path):
    try:
        llvm_tool("mlir-opt")
    except ToolNotFound as error:
        pytest.skip(str(error))
    module, rng = program(design, negate=True), np.random.default_rng(0)
    a, b = (rng.integers(48, 72, 1024, np.uint8).tobytes() for _ in range(2))
    seed = np.full(1024, 0x4120, np.uint16).tobytes()

    def tile(c):
        return evaluate_virtual_tile(design, MAPPING, a, b, c)

    expected = [tile((np.frombuffer(tile(seed), np.uint16) ^ 0x8000).tobytes())]
    assert link(on_host(module, design), [], tmp_path / "reference")([a, b, seed]) == expected

    images = split(module, design)
    run = link(module, images, tmp_path / "host")
    assert run([a, b, seed], lambda index, values: [evaluate_virtual_tile(design, MAPPING, *values)]) == expected

    def broken(index, values):
        raise RuntimeError("the device stopped")

    with pytest.raises(RuntimeError, match="the device stopped"):
        run([a, b, seed], broken)
