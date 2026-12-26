"""A movement of a matrix on the device, as a placed function of standard MLIR.

It is a placed operation like those in :mod:`merlin.compiler.interface.operation`, and its body is a single operation: a transpose,
or a part of a matrix that is read (``slice``) or replaced (``insert_slice``)::

    func.func private @__merlin_dispatch_0(%part: tensor<16x8xi8>, %all: tensor<40x32xi8>) -> tensor<40x32xi8>
        attributes {merlin.placement = {kind = "operation", mapping = "move_in_then_move_out", computation = ["insert_slice"],
                                        offsets = array<i64: 4, 16>, ...}}

The result of ``insert_slice`` is the whole new matrix, and the operands stay as they are.
"""

from __future__ import annotations

from dataclasses import dataclass

from xdsl.dialects import func, linalg, tensor
from xdsl.dialects.builtin import ArrayAttr, DenseArrayBase, StringAttr, TensorType, i64
from xdsl.ir import Block

TRANSPOSE, SLICE, INSERT = "transpose", "slice", "insert_slice"


@dataclass(frozen=True)
class Move:
    """``shape`` is that of the matrix that is transposed or has the part, and ``element`` the MLIR type of its numbers."""
    operation: str
    kind: str
    shape: tuple[int, int]
    element: str
    offsets: tuple[int, int] = (0, 0)
    part: tuple[int, int] = (0, 0)

    reduces = keeps = False

    @property
    def computation(self):
        return (self.kind,)

    @property
    def operands(self):
        return ("whole",) * (1 + (self.kind == INSERT))

    @property
    def elements(self):
        return self.element, self.element

    @property
    def sizes(self):
        return self.shape

    def types(self):
        from .operation import ELEMENTS

        whole, part, turned = (TensorType(ELEMENTS[self.element], shape) for shape in (self.shape, self.part, self.shape[::-1]))
        return {TRANSPOSE: ([whole], [turned]), SLICE: ([whole], [part]), INSERT: ([part, whole], [whole])}[self.kind]

    def record(self):
        return {"operation": self.operation, "computation": list(self.computation), "operands": list(self.operands),
                "shape": list(self.shape), "elements": list(self.elements),
                **({} if self.kind == TRANSPOSE else {"offsets": list(self.offsets), "part": list(self.part)})}

    def attributes(self):
        return {"mapping": StringAttr(self.operation), "computation": ArrayAttr([StringAttr(self.kind)]),
                "operands": ArrayAttr([StringAttr(name) for name in self.operands]),
                **({} if self.kind == TRANSPOSE else {"offsets": DenseArrayBase.from_list(i64, self.offsets)})}

    def body(self):
        takes, (result,) = self.types()
        block = Block(arg_types=takes)
        if self.kind == TRANSPOSE:
            block.add_op(empty := tensor.EmptyOp([], result))
            made = linalg.TransposeOp(block.args[0], empty.results[0], DenseArrayBase.from_list(i64, [1, 0]), result)
        elif self.kind == SLICE:
            made = tensor.ExtractSliceOp.from_static_parameters(block.args[0], self.offsets, self.part)
        else:
            made = tensor.InsertSliceOp.from_static_parameters(*block.args, self.offsets, self.part)
        block.add_ops([made, func.ReturnOp(made.results[0])])
        return block


def move_of(block, placed):
    """The step that the attributes of a placed function describe."""
    (name,), whole = placed["computation"], block.args[-1].type
    more = {} if name.data == TRANSPOSE else {
        "offsets": tuple(placed["offsets"].get_values()),
        "part": tuple((block.last_op.operands[0] if name.data == SLICE else block.args[0]).type.get_shape())}
    return Move(placed["mapping"].data, name.data, tuple(whole.get_shape()), str(whole.element_type), **more)


__all__ = ["INSERT", "SLICE", "TRANSPOSE", "Move", "move_of"]
