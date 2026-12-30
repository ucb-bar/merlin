"""Programs around bound tiles, as a capture writes them and as Merlin places them."""

from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region

from merlin.compiler.frontend import ir
from merlin.compiler.interface.tiles import SOURCE, _pins, _types, verify_tile
from merlin.compiler.placement import outlined


def _attributes(design, mapping):
    return {key: builtin.StringAttr(value) for key, value in _pins(design, mapping).items()}


def source_tile(design, mapping, operands):
    """The operation a capture writes for one tile."""
    _, output = _types(design, mapping, len(operands) == 3)
    op = ir.context().get_op(SOURCE).create(operands=operands, result_types=[output],
                                            attributes=_attributes(design, mapping))
    verify_tile(op, design)
    return op


def source_program(design, mapping, *, seeded=False):
    """A captured program of one tile."""
    inputs, output = _types(design, mapping, seeded)
    block = Block(arg_types=inputs)
    tile = source_tile(design, mapping, block.args)
    block.add_ops([tile, func.ReturnOp(*tile.results)])
    return ir.print_generic(builtin.ModuleOp([func.FuncOp("forward", (inputs, [output]), Region(block))]))


def placed_tile(module, design, mapping, operands):
    """The call to one placed tile, whose private function joins ``module``."""
    _, output = _types(design, mapping, len(operands) == 3)
    return outlined.insert_tile(module, design, mapping, operands, output, _attributes(design, mapping))
