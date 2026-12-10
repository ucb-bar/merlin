"""Encode the physical instruction stream emitted by the candidate's MXU0 lowering."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from xdsl.dialects.builtin import IntegerAttr, ModuleOp


def main():
    from _repo import install
    from mapping import lower

    install()
    from atlas_mlir.dialect.isa import machine  # Generated locally from the Atlas spec.

    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--context")
    args = parser.parse_args()
    context = json.loads(Path(os.environ["MERLIN_DISPATCH_CANDIDATES"]).read_text())
    if hashlib.sha256(args.input.read_bytes()).hexdigest() != context["input_sha256"]:
        raise ValueError("stale discovery context")
    ops = [machine.Start.create(result_types=[machine.State()])]

    def emit(name, **fields):
        op = getattr(machine, "Inst_" + name.lower())
        attrs = {"word_" + k: IntegerAttr(v, machine.U64) for k, v in fields.items()}
        ops.append(op.create(operands=[ops[-1].results[0]], result_types=[machine.State()], attributes=attrs))

    lower(context, emit)
    module = ModuleOp(ops)
    machine.verify_stream(module, machine.catalog)
    (args.out / "machine.mlir").write_text(str(module) + "\n")
    (args.out / "program.bin").write_bytes(b"".join(op.encoded()["word"].to_bytes(4, "little") for op in ops[1:]))
    record = {"schema": "merlin.oot.compile", "abi": "atlas.mxu0.dram", "artifact": "program.bin"}
    (args.out / "compile.json").write_text(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
