"""Generate observable byte transfers for declared lane instructions."""

from collections.abc import Iterator
from dataclasses import asdict

from merlin.common.digest import canonical_sha256
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.fields import OperandField
from merlin.contracts.isa.lane_memory import AccessBinding, LaneSpace
from merlin.contracts.model import Design
from merlin.contracts.views import Record
from merlin.verification.lane_registers import LaneRegisters
from merlin.verification.warp_memory import Access, WarpMemory


def flat_regions(space: LaneSpace) -> Iterator[tuple[str, int, int]]:
    """Direct byte addresses only. Skip MMIO windows and layout permutations."""
    start = 0
    for window in space.windows:
        if start < window.start:
            yield space.name, start, window.start
        if not window.volatile and window.layout is None:
            yield window.name, window.start, window.stop
        start = window.stop
    if start < space.ram_limit:
        yield space.name, start, space.ram_limit


def access_word(cpu: LaneRegisters, mode: Record, access: AccessBinding, offset: int) -> tuple[int, dict[str, int]]:
    """Assign a base and a data register, then distribute one signed displacement."""
    space = access.rule.space
    fields = {f["name"]: OperandField(**f) for f in mode["operands"]}
    args: dict[str, int] = {}
    for key in (space.base, access.data):
        domain = fields[key].domain(xlen=cpu.xlen)
        result = next((i for i in domain if (i or not access.zero) and i not in args.values()), None)
        if result is None:
            raise ValueError("probe needs two distinct writable registers")
        args[key] = result
    for part in access.displacement:
        offset, args[part.name] = divmod(offset, 1 << part.bit_width)
    return encode(cpu.modes, mode["id"], args), args


def _case(cpu: LaneRegisters, memory: WarpMemory, mode: Record, access: AccessBinding,
          addresses: tuple[int, ...], bank: str, mask: int, offset: int) -> Record:
    rule = access.rule
    space, width = rule.space, rule.size
    delta = offset
    word, args = access_word(cpu, mode, access, offset)
    xmask = (1 << cpu.xlen) - 1
    bases = tuple((addr - delta) & xmask if mask >> i & 1 else None for i, addr in enumerate(addresses))
    write = rule.direction == "store"
    data = tuple(((1 << (8 * width - 1)) | (i + 1)) & xmask for i in range(len(addresses)))
    prior = data if write else (123,) * len(addresses)
    value_port = access.bank, args[access.data]
    cpu.registers = {(access.bank, args[space.base]): bases, value_port: prior}
    expected_registers = cpu.registers.copy()
    result_words = list(prior)
    memory.data.clear()
    expected = []
    expected_bytes = {}
    for i, address in enumerate(addresses):
        if not mask >> i & 1:
            continue
        raw = data[i] & ((1 << (8 * width)) - 1)
        raw_bytes = raw.to_bytes(width, space.byteorder)
        expected_bytes.update({(bank, address + k): byte for k, byte in enumerate(raw_bytes)})
        value = raw
        if not write:
            if rule.signed and raw & (1 << (8 * width - 1)):
                value = (raw - (1 << (8 * width))) & xmask
            result_words[i] = value
        expected.append(Access(i, bank, address, width, value, write))
    if not write:
        memory.data.update(expected_bytes)
        expected_registers[value_port] = tuple(result_words)
    observed = memory.transfer(cpu, mask, word)
    if observed != tuple(expected) or memory.data != expected_bytes or cpu.registers != expected_registers:
        raise ValueError("lane access or preserved state differs from the byte image")
    return {"word": hex(word), "active": hex(mask), "base": list(bases), "lanes": [asdict(a) for a in observed]}


def qualify_accesses(design: Design) -> dict[str, Record]:
    modes = [m for m in design.isa["instructions"] if "lane_transfer" in m]
    if not modes:
        return {}
    rows: dict[str, Record] = {
        m["id"]: {"status": "blocked", "device_executed": False, "scope": "completed_flat_access"} for m in modes
    }
    try:
        memory, cpu = WarpMemory(design), LaneRegisters(design)
    except ValueError as error:
        return {name: dict(row, reason=str(error)) for name, row in rows.items()}
    n = cpu.warp.width
    full = (1 << n) - 1
    alternating = sum(1 << i for i in range(0, n, 2))
    for mode in modes:
        name = mode["id"]
        row = rows[name]
        if name not in memory.bindings:
            row["reason"] = "unavailable transfer"
            continue
        access = memory.bindings[name]
        rule = access.rule
        space = rule.space
        domain = mode["operand_domains"][0]
        cases = []
        try:
            for bank, start, end in flat_regions(space):
                if end - start < n * rule.size:
                    continue
                addresses = tuple(start + i * rule.size for i in range(n))
                for mask, delta in ((full, domain["minimum"]), (alternating, domain["maximum"])):
                    cases.append(_case(cpu, memory, mode, access, addresses, bank, mask, delta))
            if not cases:
                raise ValueError("no flat ordinary region large enough for one warp")
            row.update(status="checked_cpu", cases=len(cases), example=cases[0], cases_sha256=canonical_sha256(cases))
        except ValueError as error:
            row["reason"] = str(error)
    return rows
