"""Functional RV64 flat replay. Spike reads instructions exclusively from --kernel."""

import json
import struct
from pathlib import Path

from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.oot.engines import Job, Outcome, select
from merlin.oot.engines.drivers.spike import Spike
from merlin.runtime.program import SCHEMA


def _mailboxes(entry, symbols):
    """Spike needs HTIF symbol addresses at reset. This ELF has zero program headers."""
    names = b"\0.strtab\0.symtab\0tohost\0fromhost\0"
    sym = struct.Struct("<IBBHQQ")
    table = bytearray(sym.size)
    for key in ("tohost", "fromhost"):
        table.extend(sym.pack(names.index(key.encode()), 0x11, 0, 0xfff1, symbols[key], 8))
    header = struct.pack("<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01", 2, 243, 1, entry,
                         0, 64, 0, 64, 56, 0, 64, 3, 1)
    section = struct.Struct("<IIQQQQIIQQ")
    start = len(header) + 3 * section.size
    strings = section.pack(1, 3, 0, 0, start + len(table), len(names), 0, 0, 1, 0)
    symbols = section.pack(9, 2, 0, 0, start, len(table), 1, 1, 8, sym.size)
    return header + bytes(section.size) + strings + symbols + table + names


def _validate(data, layout):
    """Spike starts with zero RAM. Only zero padding may occupy a hole or BSS."""
    if (layout["bits"], layout["machine"]) != (64, 243):
        raise ValueError("flat Spike requires an RV64 load map")
    base, entry, end, stored = layout["base"], layout["entry"], 0, 0
    symbols = layout.get("htif", {})
    if set(symbols) != {"tohost", "fromhost"} or len(set(symbols.values())) != 2:
        raise ValueError("missing distinct HTIF mailboxes")
    executable, writable = False, set()
    for row in layout["segments"]:
        offset, size, zero = row["offset"], row["bytes"], row["zero_fill"]
        addr, flags = row["address"], row["flags"]
        if (min(offset - end, size, zero) < 0 or addr != base + offset or
                addr + size + zero > 1 << 64 or (size and offset + size > len(data))):
            raise ValueError("inconsistent load segment")
        end = offset + size + zero
        if size:
            if any(data[stored:offset]):
                raise ValueError("nonzero padding in flat image")
            stored = offset + size
        executable |= bool(flags & 1 and addr <= entry < addr + size)
        if flags & 2:
            writable.update(key for key, value in symbols.items()
                            if addr <= value <= base + end - 8 and value % 8 == 0)
    if not executable or stored != len(data) or writable != set(symbols):
        raise ValueError("invalid flat entry, length or mailbox placement")
    return base + end


class _Kernel(Spike):
    def __init__(self, option, layout, end):
        super().__init__(option)
        # RV64 Spike places --kernel two MiB from the first memory region.
        offset = 2 << 20
        memory = self.option.run.get("memory", "")
        if not memory.startswith("-m") or "," in memory:
            raise ValueError("flat replay requires one declared RAM region")
        start, size = (int(x, 0) for x in memory[2:].split(":"))
        if layout["base"] != start or start < offset or start % 4096 or end >= start + size:
            raise ValueError("flat program lies outside the declared RAM region")
        self.memory = f"-m{start-offset:#x}:{size+offset:#x}"
        self.entry = layout["entry"]

    def command(self, tools, elf, *, isa=None):
        argv = super().command(tools, elf, isa=isa)
        i = argv.index(self.option.run["memory"])
        argv[i:i+1] = [self.memory, f"--pc={self.entry:#x}", f"--kernel={elf.parent / 'program.bin'}"]
        return argv


def replay(directory, target, out, *, design=None, tools=None, timeout_s=120, sha256=None):
    """Read only the common program envelope, ABI, load map and flat bytes."""
    directory, out = Path(directory), Path(out).resolve()
    manifest = (directory / "program.json").read_bytes()
    info = json.loads(manifest)
    if sha256 is not None and sha256_bytes(manifest) != sha256:
        raise ValueError("program manifest differs from the supplied digest")
    if (info["schema"], info["execution"], info["format"]) != (SCHEMA, "host", "flat"):
        raise ValueError("expected a host flat program")

    def read(name, key):
        data = (directory / name).read_bytes()
        if sha256_bytes(data) != info[key + "_sha256"]:
            raise ValueError(f"changed {name}")
        return data

    read("abi.json", "abi")
    layout = json.loads(read("load-map.json", "load_map"))
    data = read("program.bin", "binary")
    end = _validate(data, layout)
    choice = select(target, engine="spike", tools=tools, design=design)
    if not isinstance(choice.engine, Spike) or choice.engine.fidelity != "functional":
        raise ValueError("expected a functional Spike driver")
    engine = _Kernel(choice.engine.option, layout, end)
    out.mkdir(parents=True, exist_ok=False)
    reset = out / "htif.elf"
    reset.write_bytes(_mailboxes(layout["entry"], layout["htif"]))
    (out / "program.bin").write_bytes(data)
    result = Outcome("program", "", {}, False)
    with engine.hold(label="flat replay"):
        engine.execute(tools, [Job(reset, out, target, result)], timeout_s)
    report = dict(schema="merlin.flat_replay.v1", program_sha256=sha256_bytes(manifest),
                  binary_sha256=sha256_file(out / "program.bin"), loader_sha256=sha256_file(reset),
                  engine_build=choice.engine_build, passed=result.passed, detail=result.detail,
                  fidelity=engine.fidelity, timed_cycles=None)
    write_pretty_json(out / "flat-replay.json", report)
    return report
