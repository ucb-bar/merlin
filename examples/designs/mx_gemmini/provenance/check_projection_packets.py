import hashlib
import sys
from merlin.contracts import load_design
from merlin.contracts.isa import decode_payload, encode_payload
from examples.designs.mx_gemmini.spec.sys import build
from examples.designs.mx_gemmini.spec.sw import Buffers


def check(spec):
    description = load_design(spec)
    applications, numerics, architecture, software = build().specifications
    assert description.memory("accumulator")["rows"] == software.mapping.mesh.accumulator_rows
    assert description.memory("accumulator")["row_elements"] == 4 * software.mapping.mesh.dim
    assert description.memory("accumulator")["row_bytes"] == 8 * software.mapping.mesh.dim
    native = architecture.instruction_set.instructions
    public = description.isa["instructions"]
    assert len(native) == len(public) == 42
    for original, mode in zip(native, public):
        assert original.name == mode["id"]
        assert original.mask_match == (mode["mask"], mode["match"])
        assert [(f.name, f.offset, f.width) for f in original.operands] == [(f["name"], f["offset"], f["width"]) for f in mode["operands"]]

    buffers = Buffers(a=0x100000, b=0x200000, c=0x300000, a_scale=0x400000, b_scale=0x500000)
    commands = software.mapping.lower(applications.query_projection, buffers, first_loop=1)
    trace = "".join(f"{command.instruction.mask_match[1] >> 25} {command.rs1} {command.rs2}\n" for command in commands).encode()
    # Native-C helper trace pinned by the source's MX qualification test.
    assert hashlib.sha256(trace).hexdigest() == "d75e1a30ddf015a204ec61dfcedb21208c22ff027e59111fa3b9fd2f4fd6d036"
    modes = {m["id"]: m for m in public}
    for command in commands:
        mode = modes[command.mnemonic]
        form, fields = decode_payload(mode, {"rs1": command.rs1, "rs2": command.rs2})
        repacked = encode_payload(mode, form, fields)
        assert repacked.get("rs1", 0) == command.rs1 and repacked.get("rs2", 0) == command.rs2
    print(f"{len(commands)} native projection packets preserve the pinned host trace and public payload interpretation")


if __name__ == "__main__":
    check(sys.argv[1])
