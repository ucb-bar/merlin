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
