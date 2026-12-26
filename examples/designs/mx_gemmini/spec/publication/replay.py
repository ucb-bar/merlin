"""Rebuild narrowly scoped, evaluator-owned comparisons from target publications."""

import gzip
import json

from merlin.common.digest import sha256_bytes
from merlin.infra.spike_log import commit
from merlin.oot.grading import dispatch_trace
from . import connected as mx_compiler
from merlin.tools.cca.lifting import load_elf


def _check(ok, detail):
    if not ok:
        raise ValueError(f"publication replay requires {detail}")


def _rewrite_reload(commands, witness, design):
    """Allow only the spec's resident bit, scale load and its completion fence to differ."""
    ins = {x["id"]: x for x in design.isa["instructions"]}
    producer = witness["producer"]
    offset = witness["reload"]
    _check(offset == producer + 2 and commands[producer + 1]["kind"] == "fence", "producer completion")
    regs = ins["SPAD_REQUANT"]["payloads"][0]["registers"]
    flag, = (f for reg in regs if reg["register"] == "rs1" for f in reg["fields"] if f["name"] == "resident")
    operand = commands[producer]["rs1"]
    bit = 1 << flag["offset"]
    _check(flag["width"] == 1 and operand["or_bits"] & bit, "resident producer in the publication")
    operand["or_bits"] &= ~bit
    commands[offset:offset] = [
        {"kind": "command", "funct": ins["MX_LOAD_SCALES"]["match"] >> 25,
         "rs1": operand | {"address_shift": 0, "or_bits": 0},
         "rs2": commands[producer]["rs2"] | {"immediate": witness["scale_bytes"]}},
        {"kind": "fence"},
    ]


def _window(lines, entry):
    last = None
    for line in lines:
        ins = commit(line)
        if ins is None:
            continue
        if ins.pc == entry and last is not None:
            return last.pc, last.pc + (4 if last.word & 3 == 3 else 2)
        last = ins
    raise ValueError("missing MX call")


def verify_arm(arm, root, design, expected, lifted, graph):
    """Bind an already checked edge to the compiler ABI and an independent execution trace."""
    elf_path, trace = arm / "pair.elf", arm / "commit.log.gz"
    witness, = graph["witnesses"]
    elf = load_elf(elf_path)
    _check(elf.sha256 == lifted["program"]["sha256"], "unchanged ELF")
    hashes = json.loads((root / "result.json").read_bytes())["input_and_golden_sha256"]
    for name, digest in hashes.items():
        data = (root / f"{name}.bin").read_bytes()
        start = elf.symbols[name]
        _check(data and sha256_bytes(data) == digest and any(
            base <= start and image[start-base:start-base+len(data)] == data for base, image, _ in elf.segments
        ), f"published input or reference {name}")
    rows = json.loads((root / "object/object_manifest.json").read_bytes())["buffer_abi"]
    abi = json.loads((root / "abi.json").read_bytes())
    raw = gzip.decompress(trace.read_bytes())
    _check(sha256_bytes(raw) == expected, "the pinned uncompressed trace")
    lines = raw.decode(errors="replace").splitlines()
    entry = elf.symbols["mx_issue"]
    begin, end = _window(lines, entry)
    (_, args, events), = dispatch_trace._calls(lines, begin, end, {entry: "mx_issue"}, {"mx_issue": len(rows)})
    buffers = mx_compiler._buffers(rows, args, abi)
    _check(all(elf.symbols[k] == buf["address"] for k, buf in buffers.items()), "linked ABI addresses")
    commands = [dict(pc=pc, word=w, rs1=a, rs2=b) if w is not None else dict(pc=pc, fence=True)
                for pc, w, a, b in events]
    checked = dict(window=[begin, end], commands=len(events), trace_sha256=expected, invocation=dict(commands=commands))
    writes = mx_compiler._trace(trace, checked, entry, lifted)
    physical = json.loads((root / "object/physical_program.json").read_bytes())["commands"]
    if "reload" in witness:
        _rewrite_reload(physical, witness, design)
    mx_compiler._project(lifted, physical, commands, buffers)
    outputs = mx_compiler._outputs(writes, buffers, graph["launches"], hashes,
                                   lifted["target"]["spec"]["dataflow"]["configuration"])
    return dict(commands=len(commands), outputs=outputs)
