"""Limit the host arithmetic and data traffic of a program that uses the accelerator.

A compiler can issue the accelerator's commands and still compute on the host: outputs are exact, and skipping the
commands still breaks them. The functional Spike log shows the difference. A value is program data when it comes from
an input, an output or writable memory, or is computed from such a value. Host instructions that compute on program
data, and host accesses that move it, are counted against the elements the program returns. Addresses, loop counters
and command operands are not program data, so issuing commands is free. A stack slot that no longer holds what the host
stored there was written by the accelerator, so it holds program data.
"""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

from merlin.infra.spike_log import ACCESS, SIZES, commit_body, record_body, register_writes
from merlin.oot.engines import watchdog
from merlin.oot.grading.rtlchecks import NM

READELF = NM.removesuffix("nm") + "readelf"
# The type, address, size and flags of a section in the output of ``readelf -SW``.
SECTION = re.compile(r"\] +\S+ +([A-Z_]+) +([0-9a-f]+) [0-9a-f]+ ([0-9a-f]+) [0-9a-f]+ +([A-Zop]*) ")

REGISTER = re.compile(r"\b(?:zero|ra|sp|gp|tp|f?[ast]\d+)\b")
# Moves, comparisons and control flow carry data without computing a new value.
UNCOUNTED = re.compile(r"(?:c\.)?(?:mv|sext\.w|slt.*|s(?:eqz|nez|ltz|gtz)|b.*|j.*|ret|f(?:mv|abs|sgnj|eq|lt|le)\..*)")
REGISTERS = 8  # The arguments that the RISC-V calling convention passes in registers.
FRESH = {"c.mv", "c.li", "c.lui", "c.addi4spn"}
# An atomic access and a write to a control register move data that the counts below would miss.
ATOMIC = re.compile(r"(?:amo|lr\.|sc\.).*")
CONTROL_WRITE = re.compile(r"csrr?[wsc]")


class HostWork(NamedTuple):
    arithmetic: int = 0
    floating: int = 0
    data_bytes: int = 0


class Limits(NamedTuple):
    """The most host work a program may do for each element, or byte, it returns."""

    arithmetic_per_element: float = 1.0
    float_per_element: float = 0.25
    data_bytes_per_output_byte: float = 0.5


def limits(design) -> Limits:
    """The limits for ``design``: each one its ``host_work_limits`` states, and the default for the others."""
    return Limits(**design.software.get("host_work_limits", {}))


def count(lines, entry, constants, data) -> HostWork:
    """Count one call of the function at ``entry``. ``constants`` and ``data`` are lists of address ranges.

    ``data`` has the range of each argument in turn. The caller passes the pointers after the first ``REGISTERS`` on
    its stack, where reading one is not reading data.
    """

    def within(address, ranges):
        return any(low <= address < high for low, high in ranges)

    tainted, spilled, pointers = set(), {}, 8 * max(len(data) - REGISTERS, 0)
    arithmetic = floating = data_bytes = 0
    ra = sp = top = back = None
    name, operands = "", []
    for line in lines:
        body = record_body(line)
        record = commit_body(body)
        if record is None:
            if body.startswith("0x"):
                fields = body.split(None, 3)
                if back is None and int(fields[0], 16) == entry:
                    back, top = ra, sp
                elif back is not None and int(fields[0], 16) == back:
                    return HostWork(arithmetic, floating, data_bytes)
                name = fields[2] if len(fields) > 2 else ""
                operands = REGISTER.findall(fields[3]) if len(fields) > 3 else []
            continue
        for register, value in register_writes(record.effects):
            ra, sp = (value if register == 1 else ra), (value if register == 2 else sp)
        if back is None:
            continue
        if name.startswith("v"):
            raise ValueError(f"host work cannot be counted for the vector instruction {name}")
        if ATOMIC.fullmatch(name) or CONTROL_WRITE.fullmatch(name) and operands and operands[-1] in tainted:
            raise ValueError(f"host work cannot be counted for data moved by {name}")
        if (access := ACCESS.fullmatch(name)) and "mem" in record.effects:
            address = int(record.effects[record.effects.index("mem") + 1], 16)
            on_stack = sp <= address < top + pointers
            constant = within(address, constants) and not within(address, data)
            if not on_stack and not constant:
                data_bytes += SIZES[access[2]]
            slot = range(address, address + SIZES[access[2]])
            if access[1].endswith("s"):
                if on_stack:
                    stored = int(record.effects[-1], 16).to_bytes(8, "little")
                    spilled.update((byte, (value, operands[0] in tainted)) for byte, value in zip(slot, stored))
                continue
            if on_stack:
                loaded = int(record.effects[record.effects.index("mem") - 1], 16).to_bytes(16, "little")
                held = [spilled[byte][1] or spilled[byte][0] != value for byte, value in zip(slot, loaded) if byte in spilled]
                carries = any(held) if held else address < top
            else:
                carries = not constant
        elif not operands or not any(effect[0] in "xf" for effect in record.effects):
            continue
        else:
            # A compressed instruction that names its destination once also reads it.
            in_place = name.startswith("c.") and len(operands) < 3 and name not in FRESH
            carries = not tainted.isdisjoint(operands if in_place else operands[1:])
            if carries and not UNCOUNTED.fullmatch(name):
                arithmetic += 1
                floating += name.startswith("f")
        (tainted.add if carries else tainted.discard)(operands[0])
    raise ValueError("the program did not return")


def problem(work: HostWork, allowed: Limits, elements: int, output_bytes: int) -> str | None:
    """Say which ``allowed`` limits ``work`` exceeds for a program that returns ``elements`` in ``output_bytes``."""
    rows = [
        (work.arithmetic, elements, allowed.arithmetic_per_element, "host arithmetic operations on data per output element"),
        (work.floating, elements, allowed.float_per_element, "host floating-point operations per output element"),
        (work.data_bytes, output_bytes, allowed.data_bytes_per_output_byte,
         "bytes of data moved by the host per output byte"),
    ]
    over = [f"{amount / max(size, 1):.2f} {what} (limit {limit})"
            for amount, size, limit, what in rows if amount > limit * size]
    return "; ".join(over) or None


def layout(symbols: str, sections: str):
    """Read the entry, the read-only ranges and the harness's tensors from ``nm -n`` and ``readelf -SW``.

    Section flags decide what is read-only: ``nm`` also marks ``__global_pointer$`` R, inside writable memory.
    """
    rows = [(int(row[0], 16), row[2]) for row in map(str.split, symbols.splitlines()) if len(row) == 3]
    entry = next(address for address, name in rows if name == "forward")
    own = [row for row in rows if row[1] != "__global_pointer$"]  # which the linker may place inside a tensor
    data = [(low, high) for (low, name), (high, _) in zip(own, own[1:]) if re.fullmatch(r"merlin_arg\d+", name)]
    constants = [(int(address, 16), int(address, 16) + int(size, 16))
                 for _, address, size, flags in SECTION.findall(sections) if "A" in flags and "W" not in flags]
    return entry, constants, data


def measure(engine, tools, elf: Path, *, timeout: float, isa=None) -> HostWork:
    """Rerun a linked whole-phase ELF on functional Spike and count what ``forward`` does on the host."""
    symbols, sections = (
        subprocess.run([tools.bin / tool, option, elf], capture_output=True, text=True, check=True).stdout
        for tool, option in ((NM, "-n"), (READELF, "-SW"))
    )
    reply = replay(engine, tools, elf, __name__, layout(symbols, sections), timeout=timeout, isa=isa)
    if "problem" in reply:
        raise ValueError(reply["problem"])
    return HostWork(**reply)


def replay(engine, tools, elf: Path, reader: str, request, *, timeout: float, isa=None):
    """Rerun ``elf`` on functional Spike with its commit log, and return what the module ``reader`` prints about it.

    A process of its own reads the log: threads of one Python process would read one program at a time. Spike buffers
    the log only when ``--log`` names it, and is then ten times as fast.
    """
    command = engine.command(tools, elf, isa=isa)
    with engine.hold(label=reader.rsplit(".", 1)[-1]), subprocess.Popen(
        [command[0], "-l", "--log-commits", "--log=/dev/stderr", *command[1:]], cwd=elf.parent,
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    ) as process, watchdog(process, timeout, engine.name):
        read = subprocess.run([sys.executable, "-m", reader, json.dumps(request)],
                              stdin=process.stderr, capture_output=True, text=True)
        if read.returncode:
            raise RuntimeError(f"{reader} failed on the simulator's log: {read.stderr[-2000:]}")
        return json.loads(read.stdout)


def _main() -> None:
    sys.stdin.reconfigure(errors="replace")
    try:
        reply = count(sys.stdin, *json.loads(sys.argv[1]))._asdict()
    except ValueError as error:
        reply = {"problem": str(error)}
    print(json.dumps(reply))


if __name__ == "__main__":
    _main()
