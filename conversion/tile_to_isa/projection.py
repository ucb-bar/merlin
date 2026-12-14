"""Counted MXU0 projection for complete rows of FP8 tiles.

Each group supplies one 32-row activation followed by N transposed weight
tiles, each stored in K-panel order. Output tiles use two BF16 column planes.
"""
from xdsl.dialects.builtin import ModuleOp

from . import (DMA_BEAT, LHS, RHS, RESULT, MREG_BYTES, VECTOR_MEMORY_DELAY,
               VECTOR_COMPUTE_DELAY, MXU_COMPUTE_DELAY, MachineBuilder,
               catalog, verify_stream)


def compile_projection(groups, columns, panels, inputs, outputs):
    if min(groups, columns, panels) <= 0:
        raise ValueError("positive loop extents required")
    input_end = inputs + groups * (1 + columns) * panels * MREG_BYTES
    output_end = outputs + groups * columns * 2 * MREG_BYTES
    if (min(inputs, outputs) < 0 or max(input_end, output_end) > 2**32 or
            inputs % DMA_BEAT or outputs % DMA_BEAT or
            not (input_end <= outputs or output_end <= inputs)):
        raise ValueError("expected disjoint aligned 32-bit DRAM frames")
    machine = MachineBuilder()
    a_local = machine.allocate(panels * MREG_BYTES)
    b_local = machine.allocate(MREG_BYTES)
    result_local = machine.allocate(2 * MREG_BYTES)
    input_ptr, local_ptr, output_ptr = 5, 6, 7
    size_in, size_out, b_ptr, result_ptr = 8, 9, 10, 11
    groups_left, columns_left, remaining = 12, 13, 14
    machine.imm(input_ptr, inputs)
    machine.imm(output_ptr, outputs)
    machine.imm(size_in, MREG_BYTES)
    machine.imm(size_out, 2 * MREG_BYTES)
    machine.imm(b_ptr, b_local // 4)
    machine.imm(result_ptr, result_local // 4)
    machine.inst("dma_config_any", channel=0, host_base_register=0)

    def transfer(direction, host, local, size):
        machine.inst("dma_" + direction + "_any", channel=0, host_address_register=host,
                     local_address_register=local, size_register=size)
        machine.inst("dma_wait_any", channel=0)

    def repeat(count, counter, body):
        if count == 0:
            return
        if count == 1:
            body()
            return
        machine.imm(counter, count)
        start = len(machine.ops)
        body()
        machine.alu_imm("addi", counter, counter, -1)
        machine.loop(start, counter, 0)

    def load_activation():
        transfer("load", input_ptr, local_ptr, size_in)
        machine.alu("add", input_ptr, input_ptr, size_in)
        machine.alu_imm("addi", local_ptr, local_ptr, MREG_BYTES // 4)

    def product_panel(opcode):
        transfer("load", input_ptr, b_ptr, size_in)
        machine.alu("add", input_ptr, input_ptr, size_in)
        machine.inst("vload", rs1=local_ptr, immediate=0, destination=LHS)
        machine.delay(VECTOR_MEMORY_DELAY)
        machine.alu_imm("addi", local_ptr, local_ptr, MREG_BYTES // 4)
        machine.memory("load", RHS, b_local, MREG_BYTES)
        machine.inst("vmatpush_w_mxu0", source=RHS, weight_slot=0)
        machine.delay(VECTOR_COMPUTE_DELAY)
        machine.inst(opcode, activation=LHS, accumulator=0, weight_slot=0)
        machine.delay(MXU_COMPUTE_DELAY)

    def output_tile():
        machine.imm(local_ptr, a_local // 4)
        product_panel("vmatmul_mxu0")
        repeat(panels - 1, remaining, lambda: product_panel("vmatmul_acc_mxu0"))
        machine.inst("vmatpop_bf16_mxu0", destination=RESULT, accumulator=0)
        machine.delay(VECTOR_COMPUTE_DELAY)
        machine.memory("store", RESULT, result_local, 2 * MREG_BYTES)
        transfer("store", output_ptr, result_ptr, size_out)
        machine.alu("add", output_ptr, output_ptr, size_out)

    def group():
        machine.imm(local_ptr, a_local // 4)
        repeat(panels, remaining, load_activation)
        repeat(columns, columns_left, output_tile)

    repeat(groups, groups_left, group)
    machine.inst("ebreak")
    module = ModuleOp(machine.ops)
    verify_stream(module, catalog)
    return str(module)
