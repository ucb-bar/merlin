"""Compare the complete retired payload with each command in two frozen compiler outputs."""

import json
import re

from merlin.common.digest import sha256_file
from merlin.contracts.isa.encoding import decode, decode_payload, encode_payload

PINS = {
    "paired": {
        "obj": "2fd287c8182d55d5a74d8613fa4c17fd2d1d4500861d15868fe2eeaefcc1b495",
        "placement": "f1296d2cffe075699c0de98735aede43fdb7cd7f25b5371982aeb546dcb2312f",
        "isa": "7cb832928c99b6e2b01ea59b7f9e3d8881a342ac0d3e71510aec842199713457",
    },
    "separate": {
        "obj": "2a33690351b940c1b46d68af646d3029227b00f833fc20bc4129c70bb3ab81a8",
        "placement": "f44d5784bf5cefb8cb66a410f97767de89ad3a8bd6e65007345d8eaf7a579b3b",
        "isa": "9afc7c4b65231eb5e11e66a45f23ddf8ff360f6d67e89ddb00fa19dcd6bc76fe",
    },
}


def archived(root, arm):
    path = root / "native" / arm
    proof = path.parent / "verification.json"
    assert sha256_file(proof) == "a11d0a650cfe243eea07a39a74a2c7f5f829dc761cb67a68f295d85f846081d8"
    record = json.loads(proof.read_bytes())["arms"][arm]
    assert sha256_file(path / "shared_rhs.elf") == record["sha256"]
    layer = root / ("paired" if arm == "paired" else "bound/lowered") / "shared_rhs"
    assert sha256_file(layer / "interface.mlir") == record["interface_sha256"]
    placement = layer / "placement.json"
    stage = path / "compile/ir/2-isa.mlir"
    obj = path / "compile.merlin.o"
    assert PINS[arm] == {"placement": sha256_file(placement), "isa": sha256_file(stage), "obj": sha256_file(obj)}
    reuse = json.loads(placement.read_bytes()).get("selected_tile_reuse", [])
    selected = [(r["kind"], r["producer"], r["consumer"]) for r in reuse]
    assert selected == ([("retain_weight", 0, 1)] if arm == "paired" else [])
    # These digests pin a flat, straight-line stage. Each op occupies one line.
    commands = []
    for line in stage.read_text().splitlines():
        op = re.search(r'"(?:mx_gemmini_isa|mx_host)\.(\w+)"', line)
        if op and op[1] != "gather_scales":
            attrs = {k: int(v) for k, v in re.findall(r"(\w+) = (-?\d+) : u?i64", line)}
            commands.append((op[1], attrs))
    assert sum(key != "fence" for key, _ in commands) == (31 if arm == "paired" else 35)
    return obj, commands


def reconcile(design, commands, trace, symbols, folder):
    instructions = {r["id"]: r for r in design.isa["instructions"]}
    buffers = [symbols["a"], symbols["a"] + 576, symbols["b"], symbols["dst"], symbols["dst"] + 512]
    inputs = {g: (folder / f"A{g}.bin").read_bytes() for g in (16, 32)}
    assert len(trace) == len(commands) * 192
    fields = gathers = fences = 0
    changed = None
    for i, row in enumerate(trace):
        call, slot = divmod(i, len(commands))
        assert row["call"] == call
        op, attrs = commands[slot]
        if op == "fence":
            assert row["word"] & 127 == 15
            fences += 1
            continue
        name, word = decode(instructions.values(), row["word"])
        for key in ("rd", "xs1", "xs2", "xd"):
            assert word[key] == attrs[f"word_{key}"]
        mode = instructions[name]
        form, values = decode_payload(mode, dict(zip(("rs1", "rs2"), row["args"], strict=True)))
        assert op == ("config_" + form if name == "CONFIG" else form)
        actual = {f"{reg}_{key}": value for reg, group in values.items() for key, value in group.items()}
        expected = {k: v for k, v in attrs.items() if k.startswith(("rs1_", "rs2_"))}
        if "host_buffer" in attrs:
            index = attrs["host_buffer"]
            base = row["sp"] if index == -1 else buffers[index]
            expected["rs1_dram" if op == "mx_load_scales" else "rs1_host_address"] = base + attrs["host_offset"]
            if index == -1:
                step, panel = (32, call) if call < 64 else (16, call - 64)
                first = (panel * 2 + gathers % 2) * 528
                assert bytes(row["gather"]) == inputs[step][first + 32:first + 528:33]
                gathers += 1
        for key, value in expected.items():
            if actual.get(key) != value:
                raise ValueError(f"command {i} disagrees on {key}")
            fields += 1
        assert all(actual[k] == 0 for k in actual.keys() - expected.keys())
        if name == "LOOP_WS" and changed is None:
            assert values["rs1"]["accumulate"] == 0
            values["rs1"]["accumulate"] = 1
            args = encode_payload(mode, form, values)
            changed = i, {**row, "args": [args["rs1"], args["rs2"]]}
    assert gathers == 384 and changed and fences == 1152
    return {"commands": len(trace) - fences, "fences": fences, "payload_fields": fields,
            "gathered_bytes": gathers * 16}, changed
