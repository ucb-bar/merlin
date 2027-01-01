"""Replay one explicit warp invocation in a linked, fixed-width image.

The caller provides the ABI state. Execution stops before any access to
memory outside the declared frame, or any unmodeled synchronization.
"""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_bytes
from merlin.contracts.hardware.components import System
from merlin.contracts.isa.encoding import decode
from merlin.contracts.isa.fields import OperandField
from merlin.contracts.model import Design
from merlin.contracts.views import Record
from merlin.runtime.program import flat_image
from merlin.tools.cca.lifting import load_elf

from .lane_registers import LaneRegisters
from .warp_control import ControlStep, WarpTrace
from .warp_memory import WarpMemory


def _registers(cpu: LaneRegisters, bindings: Record) -> None:
    zero: set[str] = set()
    by_bank: dict[str, set[int]] = {}
    for mode in cpu.modes:
        fields = {f["name"]: OperandField(**f) for f in mode["operands"]}
        for port in mode.get("register_operands", ()):
            if port["hardwired_zero"]:
                zero.add(port["register_file"])
            ids = fields[port["field"]].domain(xlen=cpu.xlen)
            if len(ids) > 65536:
                raise ValueError("register bank exceeds replay limit")
            by_bank.setdefault(port["register_file"], set()).update(ids)
    for bank, entries in bindings.items():
        if bank not in by_bank or not isinstance(entries, dict):
            raise ValueError(f"invalid register bank {bank}")
        for key, value in entries.items():
            if not isinstance(key, str) or not key.isdecimal():
                raise ValueError("expected decimal register keys")
            index = int(key)
            lanes = tuple(value) if isinstance(value, list) else (value,) * cpu.warp.width
            if str(index) != key or index not in by_bank.get(bank, set()):
                raise ValueError(f"unknown register {bank}[{key}]")
            if len(lanes) != cpu.warp.width or any(type(v) is not int or not 0 <= v < 1 << cpu.xlen for v in lanes):
                raise ValueError(f"invalid initial lanes for {bank}[{key}]")
            if bank in zero and index == 0 and any(lanes):
                raise ValueError(f"{bank}[0] is hardwired to zero")
            cpu.registers[bank, index] = lanes


def replay(system: System, sources: Sequence[Design], elf: Path, call: Record) -> Record:
    """Check a supplied entry and mask. Never infer that the host actually called it."""
    required = {"component", "elf_sha256", "entry", "return_pc", "active", "registers", "data_space", "stack"}
    if (not isinstance(call, dict) or not required <= call.keys() or call.keys() - required - {"limit", "initialize"}
            or not all(isinstance(call[k], str) for k in ("component", "entry", "data_space", "elf_sha256"))
            or not isinstance(call["registers"], dict) or not isinstance(call.get("initialize", {}), dict)
            or not isinstance(call["stack"], list) or len(call["stack"]) != 2
            or type(call["active"]) is not int or call["active"] <= 0):
        raise ValueError("missing or unexpected warp call fields")
    units = [u for c in system.cores for u in c.components if f"{c.name}/{u.role}" == call["component"]]
    designs = [d for u in units for d in sources if u.implements(d)]
    if len(designs) != 1:
        raise ValueError("select one bound core/component for the warp call")
    design, = designs
    cpu = LaneRegisters(design)
    _registers(cpu, call["registers"])
    warp = WarpTrace(cpu, call["active"])
    memory = WarpMemory(design)
    stride = warp.stride
    limit = call.get("limit", 10000)
    if type(limit) is not int or not 1 <= limit <= 1_000_000:
        raise ValueError("expected a positive instruction limit up to one million")
    raw = elf.read_bytes()
    if call["elf_sha256"] != sha256_bytes(raw):
        raise ValueError("different executable than the declared call")
    image, mapping = flat_image(raw, limit=32 << 20)
    program = load_elf(elf)
    if program.sha256 != call["elf_sha256"] or mapping["bits"] != cpu.xlen:
        raise ValueError("image identity or address width differs from the call")
    name, stop = call["entry"], call["return_pc"]
    pc = program.symbols.get(name)
    if (pc is None or pc % stride or not any(a <= pc and pc + stride <= b for a, b in program.code)
            or type(stop) is not int or not 0 <= stop < 1 << cpu.xlen or stop % stride
            or any(a <= stop < b for a, b in program.code)):
        raise ValueError("expected a linked entry and a distinct aligned return sentinel")
    space = call["data_space"]
    layouts = {(s.ram_limit, s.windows) for b in memory.bindings.values() if (s := b.rule.space).name == space}
    if len(layouts) != 1:
        raise ValueError("expected one known memory layout for the ELF")
    (capacity, windows), = layouts

    def backed(start: int, end: int) -> bool:
        # The flat loader writes canonical offsets. Lane aliases cannot extend the image or the stack.
        return 0 <= start < end <= capacity and not any(start < w.stop and w.start < end for w in windows)

    low, high = call["stack"]
    if (type(low) is not int or type(high) is not int or not backed(low, high)
            or any(low < seg["address"] + seg["bytes"] + seg["zero_fill"] and seg["address"] < high
                   for seg in mapping["segments"])):
        raise ValueError("expected a disjoint writable stack interval")

    code, writable = [], []
    for segment in mapping["segments"]:
        begin, size = segment["address"], segment["bytes"]
        end = begin + size + segment["zero_fill"]
        if segment["flags"] & 1:
            code.append(range(begin, begin + size))
        elif segment["flags"] & 4:
            if not backed(begin, end):
                raise ValueError("ELF data segment outside contiguous RAM in the selected space")
            if segment["flags"] & 2:
                writable.append(range(begin, end))
            if len(memory.data) + end - begin > 1 << 20:
                raise ValueError("initialized data exceeds the warp replay limit")
            start = segment["offset"]
            payload = image[start:start + size] + bytes(segment["zero_fill"])
            memory.data.update({(space, begin + i): b for i, b in enumerate(payload)})
    changed: set[int] = set()
    for symbol, supplied in call.get("initialize", {}).items():
        if not isinstance(supplied, str) or not supplied:
            raise ValueError("expected hex bytes for the initializer")
        address = program.symbols.get(symbol)
        payload = bytes.fromhex(supplied)
        if (address is None or not payload or not any(address in r and address + len(payload) <= r.stop
                                                     for r in writable)):
            raise ValueError("expected an initializer in writable image memory")
        addresses = range(address, address + len(payload))
        if not changed.isdisjoint(addresses):
            raise ValueError("overlapping initializers")
        changed.update(addresses)
        memory.data.update({(space, address + i): b for i, b in enumerate(payload)})
    writable.append(range(low, high))

    counts: Counter[str] = Counter()
    access: Counter[str] = Counter()
    peak = 0
    branches: list[Record] = []
    status, reason = "incomplete", "instruction limit reached"
    word = None
    for _ in range(limit):
        word = None
        if not any(pc in r and pc + stride <= r.stop for r in code):
            reason = "PC outside initialized executable memory"
            break
        offset = pc - mapping["base"]
        word = int.from_bytes(image[offset:offset + stride], "little")
        redirect = None
        nxt = (pc + stride) % (1 << cpu.xlen)
        try:
            instruction, _fields = decode(cpu.modes, word)
            if instruction in memory.bindings:
                transfers = memory.step(warp, word)
                for event in transfers:
                    if event.space != space or (event.write and not any(
                            event.address in r and event.address + event.size <= r.stop for r in writable)):
                        raise ValueError(f"access outside call frame in {event.space} at {event.address:#x}")
                    access["writes" if event.write else "reads"] += 1
            else:
                result = warp.issue(word, pc)
                if isinstance(result, ControlStep):
                    redirect = result.redirect
                    if redirect is not None:
                        nxt = redirect
                    if len(branches) < 64:
                        branches.append({"pc": pc, "instruction": instruction, "next": nxt,
                                         "active": result.after, "depth": warp.trace.depth})
        except ValueError as exc:
            reason = str(exc)
            break
        counts[instruction] += 1
        peak = max(peak, warp.trace.depth)
        pc = nxt
        if not warp.active:
            reason = "warp deactivated before returning"
            break
        if pc == stop:
            word = None
            if redirect is None:
                reason = "fell through to the return sentinel"
                break
            try:
                warp.finish()
                status, reason = "returned", ""
            except ValueError as exc:
                reason = str(exc)
            break
    return {"scope": "single_warp_cpu_replay", "component": call["component"], "design_sha256": design.sha256,
            "entry": name, "entry_pc": program.symbols[name], "elf_sha256": program.sha256,
            "call_sha256": canonical_sha256(call), "status": status, "reason": reason,
            "pc": pc, "word": word if counts.total() < limit else None, "instructions": counts.total(),
            "counts": dict(counts), "memory": dict(access), "peak_depth": peak, "depth_limit": cpu.warp.stack_depth,
            "control_prefix": branches, "device_executed": False}
