"""Keep single-use BF16 intermediates in register pairs across a selected region."""
from xdsl.dialects.builtin import ModuleOp

from ...dialect.tile import tile
from . import (LHS, RHS, RESULT, TRANSPOSED, TILE_BYTES, VECTOR_COMPUTE_DELAY,
               MachineBuilder, catalog, verify_stream)


def lower(module, *, forward=True):
    machine = MachineBuilder()
    # DMA loads do not touch matrix registers. Every other operation can.
    consumers = {}
    previous = None
    for op in module.ops:
        if isinstance(op, tile.Load):
            continue
        vector = isinstance(op, tile.VectorBinary) or (
            isinstance(op, tile.Relu) and not op.preserve_negative_zero.value.data)
        if forward and vector and previous is not None and len(previous.results) == 1:
            value = previous.results[0]
            if (isinstance(previous, (tile.OrderedProduct, tile.VectorBinary, tile.Relu))
                    and value is op.operands[0] and value.has_one_use()
                    and not (isinstance(previous, tile.Relu) and previous.preserve_negative_zero.value.data)):
                consumers[previous] = op
        previous = op

    resident = {}
    for op in module.ops:
        if isinstance(op, tile.OrderedProduct):
            address = None
            if op not in consumers:
                address = machine.addresses[op.value] = machine.allocate(TILE_BYTES[tile.BF16])
            machine.product(op.operands, address, reuse_weight=True)
            reg = RESULT
        elif op in resident or op in consumers:
            size = TILE_BYTES[tile.BF16]
            src = resident.get(op, LHS)
            if op not in resident:
                machine.memory("load", src, machine.addresses[op.operands[0]], size)
            reg = TRANSPOSED if src == RESULT else RESULT
            if isinstance(op, tile.VectorBinary):
                machine.memory("load", RHS, machine.addresses[op.rhs], size)
                machine.inst(op.opcode.data, destination=reg, lhs=src, rhs=RHS)
            else:
                machine.inst("vrelu", destination=reg, source=src)
            machine.delay(VECTOR_COMPUTE_DELAY)
            if op not in consumers:
                address = machine.addresses[op.value] = machine.allocate(size)
                machine.memory("store", reg, address, size)
        else:
            machine.lower(op)
            continue
        if op in consumers:
            resident[consumers[op]] = reg
    machine.inst("ebreak")
    result = ModuleOp(machine.ops)
    verify_stream(result, catalog)
    return str(result)
