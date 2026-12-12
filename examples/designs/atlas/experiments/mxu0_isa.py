"""Build a state-threaded atlas_isa stream and encode the verified instructions."""

from xdsl.dialects.builtin import IntegerAttr, ModuleOp

PASS = "lower-atlas-tile-to-atlas-isa"


def encode_kernel(lowering):
    from atlas_mlir.dialect.isa import machine

    ops = [machine.Start.create(result_types=[machine.State()])]

    def emit(name, **fields):
        instruction = getattr(machine, "Inst_" + name.lower())
        attributes = {
            "word_" + key: IntegerAttr(value, machine.U64)
            for key, value in fields.items()
        }
        ops.append(
            instruction.create(
                operands=[ops[-1].results[0]],
                result_types=[machine.State()],
                attributes=attributes,
            )
        )

    lowering(emit)
    module = ModuleOp(ops)
    machine.verify_stream(module, machine.catalog)
    image = b"".join(op.encoded()["word"].to_bytes(4, "little") for op in ops[1:])
    return str(module) + "\n", image


def emit_matrix(kernel, plan, emit):
    """Stage packed panels, keep live BF16 sums private and drain each final output once.

    Adapted from _inner_body and _stage_tile in src/merlin/perf/workload_gen.py
    at merlin-full-model e7df771e8. Copyright 2025-2026 UCB-BAR, Apache-2.0.
    The Atlas ABI supplies transposed weights and uses word-addressed VMEM.
    """
    from merlin.oot.engines.atlas import dram_bases

    m, n, k = plan["tile_mnk"]
    mt, nt, kt = plan["grid_mnk"]
    if m != k or n != k:
        raise ValueError("the Atlas vector transfer needs square tiles")
    size = m * k
    base_a, base_w, base_c = dram_bases(mt * kt * size, nt * kt * size, k)
    stages = plan["stages"]
    host, local, count, output_size = 1, 2, 3, 4

    def constant(reg, value):
        upper = (value + 0x800) >> 12
        if upper:
            emit("LUI", rd=reg, upper_immediate=upper)
        if not upper or value & 0xfff:
            emit("ADDI", rd=reg, rs1=reg if upper else 0, immediate=value & 0xfff)

    def issue(instruction, **fields):
        emit(instruction, **fields)
        # Use the conservative separation of the verified single-tile fixture.
        emit("DELAY", cycles=512 if "activation" in fields else 256)

    def load(address, register):
        constant(host, address)
        constant(local, register * size // 4)
        emit("DMA_LOAD_ANY", local_address_register=local, channel=0,
             host_address_register=host, size_register=count)
        emit("DMA_WAIT_ANY", channel=0)
        issue("VLOAD", destination=register, rs1=local, immediate=0)

    constant(count, size)
    constant(output_size, 2 * size)
    emit("DMA_CONFIG_ANY", channel=0, host_base_register=0)
    function, = kernel.ops
    outputs = {value: i for i, value in enumerate(function.body.block.last_op.operands)}
    live = {}
    previous_a = previous_w = None
    for op in function.body.block.ops:
        if op is function.body.block.last_op:
            break
        a, w, *seed = op.operands
        if w is not previous_w:
            load(base_w + (w.index - mt * kt) * size, 1)
            issue(stages["load_weights"], source=1, weight_slot=0)
            previous_w = w
        if a is not previous_a:
            load(base_a + a.index * size, 0)
            previous_a = a
        bank = live.pop(seed[0]) if seed else next(i for i in range(len(live) + 1) if i not in live.values())
        issue(stages["next_product" if seed else "first_product"], activation=0, accumulator=bank, weight_slot=0)
        value, = op.results
        if value not in outputs:
            live[value] = bank
            continue
        issue(stages["readout"], destination=2, accumulator=bank)
        for half in range(2):
            constant(local, (2 + half) * size // 4)
            issue("VSTORE", source=2 + half, rs1=local, immediate=0)
        constant(host, base_c + outputs[value] * 2 * size)
        constant(local, 2 * size // 4)
        emit("DMA_STORE_ANY", host_address_register=host, channel=0,
             local_address_register=local, size_register=output_size)
        emit("DMA_WAIT_ANY", channel=0)
    emit("EBREAK")
