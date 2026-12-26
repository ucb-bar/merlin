"""Advisory RTL checks on the accelerator commands a compiled program issues: ``merlin oot rtl-checks``.

``merlin oot run`` checks the numbers a compiled program computes. These checks read the
accelerator command stream that computed them and report breaks of hardware rules,
each bound taken from the RTL facts (CIRCT-extracted, ``MERLIN_RTL_FACTS`` or
``--facts``). They are advisory: a grade never passes or fails on them, and a clean
result means the stream is hardware-legal, not that its numbers are right; ``--gate RULE,...``
(:func:`gated`) makes the named rules and a program without a trace fail the tier and leaves the
others advisory. This is the historical EL4 ``rtlchecks`` feedback treatment, moved from command buffers to what an
out-of-tree compiler emits (an object file under ``merlin.c``).

Recovering the stream. For each program drawn (as ``merlin oot run`` draws them, with
the same seeded inputs), the repository's driver compiles it and ``forward.o`` is
linked into a *trace harness*: it calls ``forward()`` once and holds no expected
values. The ELF runs on Spike with an instruction and commit log
(``spike -l --log-commits``) and without the accelerator model: every RoCC command
(custom-0..3) traps as an illegal instruction and the harness's handler skips it. The
log replays every register write, so each command's ``rs1``/``rs2`` values are known
where it issues; RISC-V fences, and host loads and stores that touch an output array,
stay in program order. Only ``forward()`` is traced, from its entry to its return.
Without the model a command that returns a value (``xd``) reads 0 and the outputs are
not computed: the trace is what ``forward()`` issues, which is all the checks read.
(A target's own Spike model is not needed: the trace takes each command's operands where it
issues. Gemmini's Spike model now decodes local addresses as the RTL does, but it executes each
command at once, so it cannot see a race such as a missing final fence; ``fence_before_return``
here can, which is why the Gemmini compiler experiment gates it. See
``examples/designs/gemmini/sims/README.md``.)

What the commands mean is the target's *protocol*, declared as data in its design,
``<design>/rtl-checks.json`` (``merlin.oot.rtl_checks_protocol``; found like the
design's simulators, :mod:`merlin.oot.designs`): the decoder's command names and their
classes, the configuration each class must follow, which operands carry local addresses
and which commands store to host memory. A target without one is a grader error.

The checks, per program:

``decode_clean``          every command uses the accelerator's custom opcode and sends both source registers
``funct_legal``           every funct is one the RTL decoder accepts (facts: the decoder's funct table)
``local_address_bounds``  every scratchpad/accumulator access, with the rows (and column blocks) it moves,
                          stays inside the memory its address selects (facts: memory depths, mesh size)
``move_shape``            every move and mesh operand carries a shape the hardware can issue: at most the rows
                          and columns the design's ISA allows, and a full-width accumulator load fits one DMA
                          request (ISA: the fields' maxima and DMA request size; facts: the element width)
``preload_before_compute`` a compute that flips in preloaded weights comes after a preload
``config_before_use``     each command comes after the configuration it reads (a load after the load
                          configuration of its own state, a store after the store configuration, ...)
``fence_before_return``   a fence follows the last command before ``forward()`` returns, and the host
                          touches no output while an accelerator store may still be in flight
``output_store_coverage`` accelerator and host stores write every byte of every output, and no store
                          that touches an output runs past it
``forbidden_instructions`` no command is one the design forbids a compiler to emit
                          (``isa.<instruction>.compiler_use``; :mod:`merlin.oot.grading.forbidden`)

A check that cannot be decided (facts lack a bound, a store uses native pooling, ...)
is reported as not run with its reason, never as a pass. Not ported: the old FileCheck
over the rendered trace (it asserted the same funct and decode facts as the first two
checks) and the opening half of the old fence bracket (inputs are in memory before
``forward()`` is called, and the accelerator's DMA reads memory coherently with the host
core, so only results need a fence).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from threading import Event, Timer

from merlin.common import cpu_pool
from merlin.oot import designs
from merlin.oot.engines import ToolsMissing
from merlin.oot.grading import forbidden
from merlin.oot.grading.input import compile_case
from merlin.oot.grading.probe import (
    Program,
    _jail,
    _run,
    draw,
    eval_seed,
)
from merlin.oot.grading.run import (
    Param,
    Tools,
    _array,
    _grading_artifact,
    default_out,
    program_inputs,
    prototype,
    signature,
)
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import load

SCHEMA = "merlin.oot.rocc_trace"
FACTS_SCHEMA = "merlin.circt_facts"
PROTOCOL_SCHEMA = "merlin.oot.rtl_checks_protocol"
PROTOCOL_FILE = "rtl-checks.json"
NM = "riscv64-unknown-elf-nm"
CUSTOM = {0x0B: 0, 0x2B: 1, 0x5B: 2, 0x7B: 3}  # RISC-V custom-N major opcodes
MRET = 0x30200073
ELEMENT_BYTES = {"i8": 1, "i16": 2, "i32": 4, "i64": 8, "f16": 2, "bf16": 2, "f32": 4, "f64": 8}
NOTE = (
    "ADVISORY RTL-derived hardware-legality checks over the accelerator command stream forward() issued (recovered "
    "from a Spike commit log; every bound comes from the target's CIRCT-extracted RTL facts). Does NOT gate "
    "pass/fail. A clean result means the command stream is hardware-legal, not that the numbers are correct, and no "
    "finding says how a kernel should be scheduled or tiled. A check reported as not run did NOT run and is not a pass."
)


class FactsMissing(ToolsMissing):
    """No RTL facts, or facts this module cannot read: a grader error, like a missing engine."""


# ---- RTL facts --------------------------------------------------------------------------------


@dataclass(frozen=True)
class RtlFacts:
    """The RTL bounds the checks read; ``None`` where the facts do not establish one."""

    path: str
    sha256: str
    functs: dict[int, str]  # funct -> decoder name, for every funct the RTL decoder accepts
    scratchpad_rows: int | None = None
    accumulator_rows: int | None = None
    dim: int | None = None  # rows (and columns) of one mesh block
    input_bytes: int | None = None  # bytes per scratchpad element
    accumulator_bytes: int | None = None  # bytes per accumulator element


def facts_path(given: Path | None, target: str | None = None, design: Path | None = None) -> Path:
    """``facts.json`` in the ``merlin circt extract`` output directory ``given``, else ``$MERLIN_RTL_FACTS`` for the
    target's design (environment, the design's ``.env``, the root ``.env``: :func:`merlin.oot.designs.env`)."""
    where = designs.directory(target, design) if target else None
    value = str(given) if given else designs.env("MERLIN_RTL_FACTS", where)
    if not value:
        raise FactsMissing("no RTL facts: pass --facts or set MERLIN_RTL_FACTS (environment, the design's .env "
                           "or the root .env)")  # fmt: skip
    directory = Path(value)
    if not directory.is_dir():
        raise FactsMissing(f"RTL facts {directory} are not a merlin circt extract output directory")
    path = directory / "facts.json"
    if not path.is_file():
        raise FactsMissing(f"RTL facts {directory} hold no facts.json")
    return path


def load_facts(path: Path, protocol: Protocol) -> RtlFacts:
    """Read ``merlin circt extract`` facts (``merlin.circt_facts``)."""
    raw = path.read_bytes()
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise FactsMissing(f"RTL facts {path} are not JSON: {exc}") from exc
    if doc.get("schema") != FACTS_SCHEMA:
        raise FactsMissing(f"RTL facts {path}: schema {doc.get('schema')!r} is not {FACTS_SCHEMA} (merlin circt "
                           "extract)")
    return _circt_facts(doc, str(path), hashlib.sha256(raw).hexdigest(), protocol)


def _circt_facts(doc: dict, path: str, digest: str, protocol: Protocol) -> RtlFacts:
    facts = doc.get("facts") or []
    functs, rows, widths, dim = {}, {}, {}, None
    for f in facts:
        value = f.get("value") or {}
        if f.get("kind") == "command" and str(f.get("id", "")).endswith(protocol.funct_port):
            functs = {int(a["value"]): a.get("name") or f"funct {a['value']}" for a in value.get("accepted") or ()}
        elif f.get("kind") == "storage":
            for memory, pattern in (
                ("scratchpad", protocol.scratchpad_path),
                ("accumulator", protocol.accumulator_path),
            ):
                if any(pattern in p for p in value.get("paths") or ()):
                    rows[memory] = value["instances"] * value["banks"] * value["depth"]
                    widths[memory] = value["width"]
        elif f.get("kind") == "compute" and value.get("unit") == protocol.mesh_unit and value.get("shape"):
            dim = int(value["shape"][0])

    def element(memory: str) -> int | None:
        width = widths.get(memory)
        return width // dim // 8 if width and dim and width % (dim * 8) == 0 else None

    return RtlFacts(path, digest, functs, rows.get("scratchpad"), rows.get("accumulator"), dim, element("scratchpad"),
                    element("accumulator"))  # fmt: skip


# ---- the target's command protocol ------------------------------------------------------------


@dataclass(frozen=True)
class Operand:
    """A local (scratchpad/accumulator) address in one source register: address bits 31..0, cols 47..32, rows 63..48.

    ``blocks`` names how a transfer wider than one mesh block lays out its column blocks:
    ``"load"`` at the block stride its load configuration sets, ``"store"`` one block of rows apart.
    """

    register: str
    blocks: str | None = None


@dataclass(frozen=True)
class Count:
    """A count one source register carries, as the design's ISA lays it out, with the largest value it allows."""

    offset: int
    width: int
    maximum: int

    def read(self, value: int) -> int:
        return value >> self.offset & ((1 << self.width) - 1)


LOAD_STATE = {"MVIN": 0, "MVIN2": 1, "MVIN3": 2}  # the load configuration each load command reads


@dataclass(frozen=True)
class Protocol:
    """How a RoCC accelerator's commands decode: declared per target (``rtl-checks.json``); bounds come from facts."""

    target: str
    opcode: int
    classes: dict[str, str]  # RTL decoder name -> command class
    config_class: str  # the class whose rs1 low bits select what it configures
    config_types: dict[int, str]
    transfers: dict[str, tuple[Operand, ...]]  # class -> its local-address operands
    uses: dict[str, tuple[str, ...]]  # class -> configuration classes its first use must follow
    stores: frozenset[str]  # classes that write host memory
    unmodelled_stores: frozenset[str]  # classes that write host memory through state these checks do not model
    acc_bit: int = 31
    accumulate_bit: int = 30
    full_row_bit: int = 29
    # Where the v1 facts name things (storage instance paths, the mesh's compute unit, the funct port).
    funct_port: str = "inst_funct"
    scratchpad_path: str = "/spad_mems_"
    accumulator_path: str = "/acc_mems_"
    mesh_unit: str = "MacUnit"
    # From the design's ISA (``spec/`` beside the protocol file, :func:`_with_isa`): where each transfer operand
    # carries its columns and rows, and what a load configuration sets. Without a spec the checks read the whole
    # 16-bit slots and ``move_shape`` does not run.
    columns: dict[tuple[str, str], Count] = field(default_factory=dict)  # (class, register) -> field
    rows: dict[tuple[str, str], Count] = field(default_factory=dict)
    block_stride: Count = Count(16, 16, 0xFFFF)  # rows between a load's column blocks, in the configuration's rs1
    shrink_bit: int | None = None  # the rs1 bit that narrows an accumulator load to operand width
    request_bytes: int | None = None  # bytes one DMA request moves (the design's DMA_MAX_BYTES)

    def label(self, cls: str) -> str:
        return cls.replace("#", " state ")

    def counts(self, cls: str, register: str, value: int) -> tuple[int, int]:
        """The columns and rows the operand in ``register`` of a ``cls`` command carries."""
        columns = self.columns.get((cls, register), Count(32, 16, 0xFFFF))
        rows = self.rows.get((cls, register), Count(48, 16, 0xFFFF))
        return columns.read(value), rows.read(value)

    @classmethod
    def read(cls, path: Path) -> Protocol:
        """A ``merlin.oot.rtl_checks_protocol`` file; raises FactsMissing when it is not one."""
        try:
            raw = json.loads(path.read_text())
            if raw.get("schema") != PROTOCOL_SCHEMA:
                raise ValueError(f"schema {raw.get('schema')!r} is not {PROTOCOL_SCHEMA}")
            names = ("acc_bit", "accumulate_bit", "full_row_bit", "funct_port", "scratchpad_path", "accumulator_path",
                     "mesh_unit")  # fmt: skip
            optional = {k: raw[k] for k in names if k in raw}
            return cls(
                target=raw["target"], opcode=int(raw["opcode"]), classes=dict(raw["classes"]),
                config_class=raw["config_class"], config_types={int(k): v for k, v in raw["config_types"].items()},
                transfers={c: tuple(Operand(o["register"], o.get("blocks")) for o in ops)
                           for c, ops in raw["transfers"].items()},
                uses={c: tuple(v) for c, v in raw["uses"].items()}, stores=frozenset(raw["stores"]),
                unmodelled_stores=frozenset(raw.get("unmodelled_stores") or ()), **optional,
            )  # fmt: skip
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise FactsMissing(f"RTL-check protocol {path}: {exc}") from exc

def protocol_for(target: str, design: Path | None = None) -> Protocol:
    """The target's protocol: ``rtl-checks.json`` in its design; raises FactsMissing when there is none."""
    found, looked = designs.find(target, PROTOCOL_FILE, design)
    if found is None:
        raise FactsMissing(f"no RTL-check protocol for target {target!r}: looked in {', '.join(map(str, looked))}")
    protocol = Protocol.read(found)
    if protocol.target != target:
        raise FactsMissing(f"RTL-check protocol {found} is for {protocol.target}, not {target}")
    return _with_isa(protocol, found.parent)


def _with_isa(protocol: Protocol, design: Path) -> Protocol:
    """``protocol`` with the operand fields of the design's ISA, so the checks slice operands where the spec does."""
    spec = forbidden.spec_dir(design)
    if spec is None:
        return protocol
    from merlin.contracts import load_design

    loaded = load_design(spec)
    forms = {row["id"]: row["payloads"] for row in loaded.isa["instructions"]}
    columns: dict[tuple[str, str], Count] = {}
    rows: dict[tuple[str, str], Count] = {}
    for cls in protocol.transfers:
        for form in forms.get(cls, ()):
            for register in form["registers"]:
                for part in register["fields"]:
                    for suffix, counts in (("columns", columns), ("rows", rows)):
                        if part["name"] == suffix or part["name"].endswith("_" + suffix):
                            limit = part.get("maximum", (1 << part["width"]) - 1)
                            counts[cls, register["register"]] = Count(part["offset"], part["width"], limit)
    layout: dict = {"columns": columns, "rows": rows}
    selected = {cls: value for value, cls in protocol.config_types.items()}
    for form in forms.get(protocol.config_class, ()):
        if (form.get("selector") or {}).get("value") != selected.get("CONFIG_LD"):
            continue
        parts = {part["name"]: part for register in form["registers"] if register["register"] == "rs1"
                 for part in register["fields"]}  # fmt: skip
        if "block_stride" in parts:
            stride = parts["block_stride"]
            layout["block_stride"] = Count(stride["offset"], stride["width"], (1 << stride["width"]) - 1)
        if "shrink" in parts:
            layout["shrink_bit"] = parts["shrink"]["offset"]
    constants = (loaded.configuration or {}).get("constants") or {}
    if isinstance(constants.get("DMA_MAX_BYTES"), int):
        layout["request_bytes"] = constants["DMA_MAX_BYTES"]
    return replace(protocol, **layout)


# ---- recovering the command stream ------------------------------------------------------------


@dataclass
class Trace:
    """What ``forward()`` did that the checks read: commands with operands, fences, host accesses to outputs.

    ``events`` are in program order: ``{"op": "rocc", "pc", "insn", "rs1", "rs2"}``, ``{"op": "fence", "pc"}``,
    ``{"op": "store", "pc", "addr", "size"}`` and ``{"op": "load", "pc", "addr"}`` (host accesses that touch
    an output). ``params`` are ``forward``'s parameters with the address each was passed.
    """

    program: str
    params: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    returned: bool = False
    error: str = ""

    def to_json(self) -> dict:
        return {"schema": SCHEMA, **asdict(self)}

    @classmethod
    def from_json(cls, doc: dict) -> Trace:
        if doc.get("schema") != SCHEMA:
            raise ValueError(f"expected schema {SCHEMA}, found {doc.get('schema')!r}")
        return cls(doc["program"], doc["params"], doc["events"], doc["returned"], doc.get("error", ""))


TRACE_HARNESS = """/* merlin oot rtl-checks: {name}. Calls forward() once on Spike without the accelerator model:
   the handler skips every RoCC command, and the commit log records the registers it read. No expected values. */
#include <stdint.h>
#include <stdio.h>

{prototype};
void tohost_exit(uintptr_t code);

{arrays}
__attribute__((interrupt("machine"), aligned(4))) static void merlin_skip_rocc(void) {{
  uintptr_t cause, insn, epc;
  __asm__ volatile("csrr %0, mcause" : "=r"(cause));
  __asm__ volatile("csrr %0, mtval" : "=r"(insn));
  uintptr_t op = insn & 0x7f;
  if (cause == 2 && (insn & 3) == 3 && (op == 0x0b || op == 0x2b || op == 0x5b || op == 0x7b)) {{
    __asm__ volatile("csrr %0, mepc" : "=r"(epc));
    __asm__ volatile("csrw mepc, %0" :: "r"(epc + 4));
    return;
  }}
  tohost_exit(0x100 + cause);
}}

int main(void) {{
  __asm__ volatile("csrw mtvec, %0" :: "r"(merlin_skip_rocc));
  forward({call});
  printf("merlin-oot-rtl-trace returned\\n");
  return 0;
}}
"""


def trace_harness(name: str, params: list[Param], inputs: list) -> str:
    """The C source that calls ``forward`` once on ``inputs`` and skips each RoCC command."""
    ins = [p for p in params if not p.output]
    arrays = [_array(p.ctype, p.name, x) for p, x in zip(ins, inputs, strict=True)]
    for p in params:
        if p.output:
            fill = f"{{[0 ... {p.size - 1}] = ({p.ctype})0x5a5a5a5a}}"
            arrays.append(f"{p.ctype} {p.name}[{p.size}] __attribute__((aligned(64))) = {fill};\n")
    return TRACE_HARNESS.format(name=name, prototype=prototype(params), arrays="\n".join(arrays),
                                call=", ".join(p.name for p in params))  # fmt: skip


def parse_log(lines: Iterable[str], entry: int, params: list[Param], program: str, *, stack_args=()) -> Trace:
    """Replay a ``spike -l --log-commits`` log and keep what ``forward`` (entered at ``entry``) did."""
    trace = Trace(program)
    regs = [0] * 32
    window = trap = False
    ret, last_bits, ranges = None, 0, []
    for line in lines:
        if not line.startswith("core"):
            continue
        body = line.split(":", 1)[1].strip()
        if body.startswith(("exception", "trap")):
            if window and not trap:
                trap = True
                kind = body.split()[1].rstrip(",")
                if kind != "trap_illegal_instruction" or not (last_bits & 3 == 3 and last_bits & 0x7F in CUSTOM):
                    trace.error = f"forward() raised {kind} at {body.split('epc', 1)[-1].strip()}"
            continue
        tokens = body.split()
        if not tokens or tokens[0].startswith((">>>>", "tval")):
            continue
        if tokens[0].startswith("0x"):  # an instruction about to execute (-l)
            pc, bits = int(tokens[0], 16), int(tokens[1].strip("()"), 16)
            if not window:
                if pc != entry:
                    continue
                window, ret = True, regs[1]
                addresses = [*regs[10:18], *stack_args][:len(params)]
                if len(addresses) != len(params):
                    trace.error = "forward() is missing addresses for stack arguments"
                    break
                for p, address in zip(params, addresses, strict=True):
                    nbytes = p.size * ELEMENT_BYTES.get(p.element, 1)
                    trace.params.append({"name": p.name, "element": p.element, "shape": list(p.shape),
                                         "output": p.output, "address": address})  # fmt: skip
                    if p.output:
                        ranges.append((address, address + nbytes))
            elif pc == ret and not trap:
                trace.returned = True
                break
            if trap:
                continue
            last_bits, op = bits, bits & 0x7F
            if bits & 3 == 3 and op in CUSTOM:
                trace.events.append({"op": "rocc", "pc": pc, "insn": bits, "rs1": regs[(bits >> 15) & 31],
                                     "rs2": regs[(bits >> 20) & 31]})  # fmt: skip
            elif op == 0x0F and (bits >> 12) & 7 == 0:
                trace.events.append({"op": "fence", "pc": pc})
            continue
        if len(tokens) < 3 or not tokens[1].startswith("0x"):
            continue
        pc, bits = int(tokens[1], 16), int(tokens[2].strip("()"), 16)  # a committed instruction and its writes
        i = 3
        while i < len(tokens):
            token = tokens[i]
            if token == "mem" and i + 1 < len(tokens):
                addr = int(tokens[i + 1], 16)
                stored = i + 2 < len(tokens) and tokens[i + 2].startswith("0x")
                size = (len(tokens[i + 2]) - 2) // 2 if stored else 1
                if window and not trap and any(lo < addr + size and addr < hi for lo, hi in ranges):
                    trace.events.append({"op": "store", "pc": pc, "addr": addr, "size": size} if stored else
                                        {"op": "load", "pc": pc, "addr": addr})  # fmt: skip
                i += 3 if stored else 2
            elif token[0] == "x" and token[1:].isdigit() and i + 1 < len(tokens):
                if token != "x0":
                    regs[int(token[1:])] = int(tokens[i + 1], 16)
                i += 2
            else:
                i += 2 if i + 1 < len(tokens) and tokens[i + 1].startswith("0x") else 1
        if trap and bits == MRET:
            trap = False
    if not window:
        trace.error = trace.error or "forward() was never entered"
    elif not trace.returned and not trace.error:
        trace.error = "forward() did not return"
    return trace


def _trace_symbols(tools: Tools, elf: Path, params: list[Param]) -> tuple[int, list[int]]:
    """Resolve the entry and the harness arrays passed as RV64 stack arguments."""
    out = subprocess.run([str(tools.bin / NM), str(elf)], capture_output=True, text=True, check=True).stdout
    names = {p.name for p in params[8:]}
    found = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        address, kind, name = parts
        if (name == "forward" and kind in "Tt") or (name in names and kind in "BbDdRrSsGg"):
            found[name] = int(address, 16)
    missing = {"forward", *names} - found.keys()
    if missing:
        raise ValueError(f"{elf.name} is missing trace symbols: {', '.join(sorted(missing))}")
    return found["forward"], [found[p.name] for p in params[8:]]


def spike(tools: Tools) -> Path:
    """Spike and ``nm`` from the toolchain; raises ToolsMissing when either is absent."""
    path = tools.bin / "spike"
    for tool in (path, tools.bin / NM):
        if not tool.is_file():
            raise ToolsMissing(f"no {tool.name} in {tools.bin}")
    return path


def capture(tools: Tools, elf: Path, params: list[Param], program: str, *, timeout_s: float = 300.0,
            isa: str | None = None) -> Trace:  # fmt: skip
    """Stream Spike's commit log and retain the events in ``forward``."""
    entry, stack_args = _trace_symbols(tools, elf, params)
    command = [str(spike(tools)), "-l", "--log-commits", *([f"--isa={isa}"] if isa else []), str(elf)]
    timed_out = Event()
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                          errors="replace", env=cpu_pool.child_env()) as proc:
        def stop():
            if proc.poll() is None:
                timed_out.set()
                proc.kill()

        watchdog = Timer(timeout_s, stop)
        watchdog.start()
        try:
            trace = parse_log(proc.stderr, entry, params, program, stack_args=stack_args)
            for _ in proc.stderr:
                pass  # Spike can still log its exit path after forward returns.
            proc.wait()
        finally:
            watchdog.cancel()
            watchdog.join()
            if proc.poll() is None:
                proc.kill()
    if timed_out.is_set():
        return Trace(program, error=f"spike timed out after {timeout_s:.0f}s")
    return trace


# ---- decoding ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Command:
    index: int  # position among the commands forward() issued
    event: int  # position in the trace's events
    pc: int
    instruction: int
    opcode: int
    funct: int
    xs1: bool
    xs2: bool
    rs1: int
    rs2: int
    name: str | None  # the RTL decoder's name for funct, when it accepts it
    cls: str  # protocol class; CONFIG commands carry what they configure (CONFIG_LD#1, ...)


def decode(trace: Trace, facts: RtlFacts, protocol: Protocol) -> list[Command]:
    commands = []
    for e, event in enumerate(trace.events):
        if event["op"] != "rocc":
            continue
        insn = event["insn"]
        funct, xs1, xs2 = insn >> 25, bool(insn >> 13 & 1), bool(insn >> 12 & 1)
        name = facts.functs.get(funct)
        cls = protocol.classes.get(name, name) if name else f"funct {funct}"
        rs1, rs2 = event["rs1"] if xs1 else 0, event["rs2"] if xs2 else 0  # unsent operands arrive as zero
        if cls == protocol.config_class:
            cls = protocol.config_types.get(rs1 & 3, cls)
            if cls == "CONFIG_LD":
                cls = f"CONFIG_LD#{rs1 >> 3 & 3}"
        commands.append(Command(len(commands), e, event["pc"], insn, insn & 0x7F, funct, xs1, xs2, rs1, rs2,
                                name, cls))
    return commands


# ---- the checks -------------------------------------------------------------------------------


@dataclass
class Check:
    id: str
    severity: str
    status: str  # "pass", "fail" or "not_run"
    message: str
    expected: object = None
    got: object = None
    ratio: float | None = None
    fix_hint: str | None = None
    evidence: dict = field(default_factory=dict)


def _where(commands: list[Command]) -> list[str]:
    return [f"#{c.index} {c.cls} @0x{c.pc:x}" for c in commands[:6]]


def check_decode_clean(commands: list[Command], facts: RtlFacts, protocol: Protocol) -> Check:
    cid = "decode_clean"
    opcode = protocol.opcode  # Rocket decodes the custom opcode, outside the accelerator the facts describe
    slot = f"custom-{CUSTOM[opcode]}"
    if not commands:
        return Check(cid, "error", "fail", "forward() issued no accelerator command", expected=">0 commands", got=0,
                     fix_hint="lower the program's contractions to the accelerator's RoCC commands")  # fmt: skip
    wrong_slot = [c for c in commands if c.opcode != opcode]
    unsent = [c for c in commands if c.opcode == opcode and not (c.xs1 and c.xs2)]
    if wrong_slot or unsent:
        parts = []
        if wrong_slot:
            slots = sorted({f"custom-{CUSTOM[c.opcode]}" for c in wrong_slot})
            parts.append(f"{len(wrong_slot)} command(s) on {', '.join(slots)}, which the accelerator does not decode")
        if unsent:
            parts.append(f"{len(unsent)} command(s) do not send both source registers (funct3 xs1/xs2 clear)")
        return Check(cid, "error", "fail", "; ".join(parts), expected=f"{slot} with xs1 and xs2 set",
                     got=_where(wrong_slot + unsent),
                     fix_hint=f"issue every command as {slot} with funct3 = 3 (rs1 and rs2 sent); the accelerator "
                              "reads both operands of every command")  # fmt: skip
    return Check(cid, "error", "pass", f"all {len(commands)} commands decode on {slot}")


def check_funct_legal(commands: list[Command], facts: RtlFacts) -> Check:
    cid = "funct_legal"
    if not facts.functs:
        return Check(cid, "error", "not_run", "the RTL facts give no funct table for the decoder")
    bad = [c for c in commands if c.funct not in facts.functs]
    if bad:
        return Check(cid, "error", "fail",
                     f"{len(bad)} command(s) use funct {sorted({c.funct for c in bad})}, which the RTL decoder does "
                     "not accept", expected=f"funct in {sorted(facts.functs)}", got=_where(bad),
                     fix_hint="use only functs in the RTL decoder's table")  # fmt: skip
    return Check(cid, "error", "pass", "every funct is one the RTL decoder accepts")


def _garbage(addr: int, protocol: Protocol, data_bits: int) -> bool:
    """The no-op local address: the protocol's accumulator, accumulate and full-row flags and every row bit set."""
    flags = (1 << protocol.acc_bit) | (1 << protocol.accumulate_bit) | (1 << protocol.full_row_bit)
    low = (1 << (data_bits + 1)) - 1  # the row field and the garbage bit above it
    return addr & flags == flags and addr & low == low


def _row_bits(rows: int) -> int:
    return max(1, (rows - 1).bit_length())


def check_local_address_bounds(commands: list[Command], facts: RtlFacts, protocol: Protocol) -> Check:
    cid = "local_address_bounds"
    spad, acc, dim = facts.scratchpad_rows, facts.accumulator_rows, facts.dim
    if not spad or not acc:
        return Check(cid, "error", "not_run", "the RTL facts give no scratchpad or accumulator depth")
    spad_mask, acc_mask = (1 << _row_bits(spad)) - 1, (1 << _row_bits(acc)) - 1
    data_bits = max(_row_bits(spad), _row_bits(acc))
    data_mask = (1 << data_bits) - 1
    block_stride: dict[int, int] = {}
    over, alias, empty, unresolved, n = [], [], [], [], 0
    reach = {"scratchpad": 0, "accumulator": 0}
    for c in commands:
        if c.cls.startswith("CONFIG_LD#"):
            block_stride[int(c.cls[-1])] = protocol.block_stride.read(c.rs1)
        for operand in protocol.transfers.get(c.cls, ()):
            value = c.rs1 if operand.register == "rs1" else c.rs2
            addr, (cols, rows) = value & 0xFFFFFFFF, protocol.counts(c.cls, operand.register, value)
            if _garbage(addr, protocol, data_bits):
                continue
            n += 1
            if rows == 0:
                if operand.blocks:
                    empty.append(c)
                continue
            extent = rows
            if operand.blocks and dim and cols > dim:
                if operand.blocks == "load":
                    state = LOAD_STATE.get(c.cls, 0)
                    if state not in block_stride:
                        unresolved.append(c)
                        continue
                    stride = block_stride[state]
                else:
                    stride = dim
                extent = (math.ceil(cols / dim) - 1) * stride + rows
            if addr >> protocol.acc_bit & 1:
                memory, depth, mask = "accumulator", acc, acc_mask
            else:
                memory, depth, mask = "scratchpad", spad, spad_mask
            row = addr & mask
            if (addr & data_mask) & ~mask:
                alias.append(c)
            reach[memory] = max(reach[memory], row + extent)
            if row + extent > depth:
                over.append((c, memory, row, row + extent))
    if not n:
        return Check(cid, "error", "pass", "no command carries a local address")
    problems = []
    if over:
        worst = {m: max(end for _c, mm, _r, end in over if mm == m) for m in {m for _c, m, _r, _e in over}}
        problems += [
            f"{m} access reaches row {end} of {spad if m == 'scratchpad' else acc}" for m, end in worst.items()
        ]
    if alias:
        problems.append(f"{len(alias)} accumulator address(es) set row bits beyond its depth, which the RTL drops "
                        "(the access aliases a lower row)")  # fmt: skip
    if empty:
        problems.append(f"{len(empty)} move(s) encode zero rows")
    if problems:
        bad = [c for c, *_ in over] + alias + empty
        return Check(cid, "error", "fail", "local address out of bounds: " + "; ".join(problems),
                     expected={"scratchpad_rows": spad, "accumulator_rows": acc},
                     got={"scratchpad_max_row_exclusive": reach["scratchpad"],
                          "accumulator_max_row_exclusive": reach["accumulator"], "commands": _where(bad)},
                     fix_hint="keep every local access, with the rows and column blocks it moves, inside the "
                              "RTL-derived memory depth")  # fmt: skip
    if unresolved:
        return Check(cid, "error", "not_run", f"{len(unresolved)} block move(s) come before any load configuration "
                     "of their state, so their block stride is unknown", got=_where(unresolved))  # fmt: skip
    return Check(cid, "error", "pass", f"all {n} local addresses stay inside their memory",
                 evidence={"scratchpad_max_row_exclusive": reach["scratchpad"],
                           "accumulator_max_row_exclusive": reach["accumulator"]})  # fmt: skip


def check_move_shape(commands: list[Command], facts: RtlFacts, protocol: Protocol) -> Check:
    cid = "move_shape"
    if not protocol.columns or not protocol.rows:
        return Check(cid, "error", "not_run", "the target's design gives no ISA fields for a move's rows and columns")
    acc_bytes, request = facts.accumulator_bytes, protocol.request_bytes
    shrunk: dict[int, bool] = {}
    large, wide, undecided, n = [], [], [], 0
    limits: dict[str, dict[str, int]] = {}
    for c in commands:
        if c.cls.startswith("CONFIG_LD#") and protocol.shrink_bit is not None:
            shrunk[int(c.cls[-1])] = bool(c.rs1 >> protocol.shrink_bit & 1)
        for operand in protocol.transfers.get(c.cls, ()):
            key = c.cls, operand.register
            if key not in protocol.columns or key not in protocol.rows:
                continue
            n += 1
            value = c.rs1 if operand.register == "rs1" else c.rs2
            cols, rows = protocol.counts(*key, value)
            if cols > protocol.columns[key].maximum or rows > protocol.rows[key].maximum:
                large.append(c)
                limits[c.cls] = {"rows": protocol.rows[key].maximum, "columns": protocol.columns[key].maximum}
            if operand.blocks != "load" or not value >> protocol.acc_bit & 1:
                continue
            # A load into the accumulator moves accumulator-width elements unless its load state is shrunk.
            state = LOAD_STATE.get(c.cls, 0)
            if not acc_bytes or not request or state not in shrunk:
                undecided.append(c)
            elif not shrunk[state] and cols * acc_bytes > request:
                wide.append(c)
    problems = []
    if large:
        problems.append(f"{len(large)} command(s) carry more rows or columns than the ISA allows")
    if wide:
        problems.append(f"{len(wide)} full-width accumulator load(s) carry more than {request // acc_bytes} columns: "
                        f"one DMA request moves {request} bytes, and the RTL does not address a second block of "
                        f"{acc_bytes * 8}-bit elements")  # fmt: skip
    if problems:
        return Check(cid, "error", "fail", "move shape the hardware cannot issue: " + "; ".join(problems),
                     expected={"largest": limits, **({"full_width_accumulator_columns": request // acc_bytes}
                                                     if wide else {})},
                     got=_where(large + wide),
                     fix_hint="keep every move within the ISA's largest rows and columns, and split a full-width "
                              "accumulator load into loads of one DMA request each (or load it at operand width "
                              "with the load configuration's shrink bit)")  # fmt: skip
    if undecided:
        return Check(cid, "error", "not_run", f"{len(undecided)} accumulator load(s) cannot be sized: the facts give "
                     "no accumulator element width, the design no DMA request size or shrink bit, or no load "
                     "configuration of their state came first", got=_where(undecided))  # fmt: skip
    return Check(cid, "error", "pass", f"all {n} move and mesh operands carry a shape the hardware can issue")


def check_preload_before_compute(commands: list[Command]) -> Check:
    cid = "preload_before_compute"
    first = next((c for c in commands if c.cls == "COMPUTE_PRELOADED"), None)
    if first is None:
        return Check(cid, "error", "pass", "no COMPUTE_PRELOADED is issued")
    preload = next((c for c in commands if c.cls == "PRELOAD"), None)
    if preload is None or preload.index > first.index:
        where = "none is issued" if preload is None else f"the first is #{preload.index}"
        return Check(cid, "error", "fail", f"COMPUTE_PRELOADED #{first.index} is not preceded by a PRELOAD ({where})",
                     expected="PRELOAD before COMPUTE_PRELOADED", got=_where([first]),
                     fix_hint="issue PRELOAD (the weights to flip in) before COMPUTE_PRELOADED")  # fmt: skip
    return Check(cid, "error", "pass", f"PRELOAD #{preload.index} precedes the first COMPUTE_PRELOADED #{first.index}")


def check_config_before_use(commands: list[Command], protocol: Protocol) -> Check:
    cid = "config_before_use"
    first: dict[str, int] = {}
    for c in commands:
        first.setdefault(c.cls, c.index)
    problems, hints = [], []
    for use, configs in protocol.uses.items():
        if use not in first:
            continue
        for config in configs:
            if first.get(config, math.inf) > first[use]:
                problems.append(f"{protocol.label(use)} #{first[use]} reads configuration no "
                                f"{protocol.label(config)} has written yet")  # fmt: skip
                hints.append(f"{protocol.label(config)} before the first {protocol.label(use)}")
    if problems:
        return Check(
            cid,
            "error",
            "fail",
            "; ".join(problems),
            expected="configuration before use",
            got=f"{len(problems)} use(s) before configuration",
            fix_hint="issue " + " and ".join(hints),
        )
    return Check(cid, "error", "pass", "every configuration is written before a command reads it")


def check_fence_before_return(trace: Trace, commands: list[Command], protocol: Protocol) -> Check:
    cid = "fence_before_return"
    if not trace.returned:
        return Check(cid, "error", "not_run", "forward() did not return in the trace")
    if not commands:
        return Check(cid, "error", "pass", "no accelerator command to fence")
    by_event = {c.event: c for c in commands}
    pending, hazards = None, []
    for e, event in enumerate(trace.events):
        if event["op"] == "fence":
            pending = None
        elif e in by_event and by_event[e].cls in protocol.stores:
            pending = by_event[e]
        elif event["op"] in ("load", "store") and pending is not None:
            hazards.append((event, pending))
    last = commands[-1]
    fenced = any(ev["op"] == "fence" for ev in trace.events[last.event + 1 :])
    problems = []
    if not fenced:
        problems.append(f"no fence follows the last command (#{last.index} {last.cls}) before forward() returns")
    if hazards:
        event, store = hazards[0]
        problems.append(f"{len(hazards)} host access(es) to an output while {store.cls} #{store.index} may still be "
                        f"storing (first at pc 0x{event['pc']:x}), with no fence between")  # fmt: skip
    if problems:
        return Check(cid, "error", "fail", "; ".join(problems),
                     expected="a fence after the last command, and between an accelerator store and host accesses "
                              "to its output",
                     got={"fence_after_last_command": fenced, "host_accesses_during_stores": len(hazards)},
                     fix_hint="RoCC commands complete asynchronously: issue a RISC-V fence after the last command "
                              "(and before the host reads results), so the outputs are in memory, and their cycles "
                              "counted, when forward() returns")  # fmt: skip
    return Check(cid, "error", "pass", "a fence follows the last command and precedes every host access to results")


def check_output_store_coverage(trace: Trace, commands: list[Command], facts: RtlFacts, protocol: Protocol) -> Check:
    cid = "output_store_coverage"
    outputs = [p for p in trace.params if p["output"]]
    if not trace.returned:
        return Check(cid, "warn", "not_run", "forward() did not return in the trace")
    if not outputs:
        return Check(cid, "warn", "not_run", "forward() has no outputs")
    unmodelled = sorted({c.cls for c in commands if c.cls in protocol.unmodelled_stores})
    if unmodelled:
        return Check(cid, "warn", "not_run", f"{', '.join(unmodelled)} store through loop state these checks do not "
                     "model, so the stored footprint is unknown")  # fmt: skip
    if facts.input_bytes is None or facts.accumulator_bytes is None:
        return Check(cid, "warn", "not_run", "the RTL facts give no scratchpad or accumulator element width")
    by_event = {c.event: c for c in commands}
    segments: list[tuple[int, str, int, int]] = []  # (event, label, start, end) of every stored byte range
    stride, pooled, unconfigured = None, False, []
    for e, event in enumerate(trace.events):
        c = by_event.get(e)
        if event["op"] == "store":
            # One instruction can write different outputs across executions.
            segments.append((e, f"host @0x{event['pc']:x}", event["addr"], event["addr"] + event["size"]))
        elif c is not None and c.cls == "CONFIG_ST":
            stride, pooled = c.rs2 & 0xFFFFFFFF, bool(c.rs1 >> 4 & 3)
        elif c is not None and c.cls in protocol.stores:
            if pooled:
                return Check(cid, "warn", "not_run", f"{c.cls} #{c.index} stores with native pooling, whose "
                             "footprint these checks do not model")  # fmt: skip
            if stride is None:
                unconfigured.append(c)
                continue
            local, (cols, rows) = c.rs2 & 0xFFFFFFFF, protocol.counts(c.cls, "rs2", c.rs2)
            full = local >> protocol.acc_bit & 1 and local >> protocol.full_row_bit & 1
            width = cols * (facts.accumulator_bytes if full else facts.input_bytes)
            segments += [(e, f"#{c.index}", c.rs1 + r * stride, c.rs1 + r * stride + width) for r in range(rows)]
    if unconfigured:
        return Check(cid, "warn", "not_run", f"{len(unconfigured)} store(s) come before any store configuration, "
                     "so their row pitch is unknown", got=_where(unconfigured))  # fmt: skip
    parts, report, ratios = [], {}, []
    for p in outputs:
        size = ELEMENT_BYTES[p["element"]]
        lo, n = p["address"], math.prod(p["shape"]) * size
        hi = lo + n
        written = bytearray(n)
        touching, outside = {}, set()  # stores that write this output, and stores that write outside it
        for event, label, start, end in segments:
            if start < hi and lo < end:
                written[max(start, lo) - lo : min(end, hi) - lo] = b"\x01" * (min(end, hi) - max(start, lo))
                touching[event] = label
            if start < lo or end > hi:
                outside.add(event)
        past = [touching[event] for event in sorted(touching.keys() & outside)]
        missing = [i for i in range(n // size) if 0 in written[i * size : (i + 1) * size]]
        covered = n // size - len(missing)
        ratios.append(covered / (n // size))
        report[p["name"]] = {"elements": n // size, "covered": covered, "stores_past_extent": sorted(past)[:8]}
        if missing or past:
            cols = p["shape"][-1] if p["shape"] else 1
            first = [divmod(i, cols) for i in missing[:4]]
            text = f"{p['name']} {list(p['shape'])}: {covered} of {n // size} elements stored"
            if missing:
                text += f" (first unstored at [row, col] {', '.join(map(str, map(list, first)))})"
            if past:
                text += f"; {len(past)} store(s) run past its end ({', '.join(sorted(past)[:4])})"
            parts.append(text)
    if parts:
        return Check(cid, "warn", "fail", "outputs not exactly covered: " + "; ".join(parts),
                     expected="every output element stored, no store past an output's extent", got=report,
                     ratio=round(min(ratios), 4),
                     fix_hint="store every output element through that output's pointer, within its extent; an "
                              f"{facts.accumulator_bytes * 8}-bit result needs full accumulator rows (address bit "
                              f"{protocol.full_row_bit} set), else each element is stored as "
                              f"{facts.input_bytes * 8} bits")  # fmt: skip
    return Check(cid, "warn", "pass", f"all {len(outputs)} output(s) are exactly covered by stores", got=report,
                 ratio=1.0)  # fmt: skip


def screen(trace: Trace, facts: RtlFacts, protocol: Protocol, policy=None) -> list[Check]:
    """Every check on one program's trace; with ``policy`` (:func:`merlin.oot.grading.forbidden.load`),
    also the design's forbidden instructions."""
    commands = decode(trace, facts, protocol)
    checks = [
        check_decode_clean(commands, facts, protocol),
        check_funct_legal(commands, facts),
        check_local_address_bounds(commands, facts, protocol),
        check_move_shape(commands, facts, protocol),
        check_preload_before_compute(commands),
        check_config_before_use(commands, protocol),
        check_fence_before_return(trace, commands, protocol),
        check_output_store_coverage(trace, commands, facts, protocol),
    ]
    if policy is not None:
        checks.append(forbidden.rtl_check(commands, checks, policy))
    return checks


# ---- running programs -------------------------------------------------------------------------


@dataclass
class ProgramChecks:
    program: str
    family: str
    shape: dict[str, int]
    checks: list[Check] = field(default_factory=list)
    error: str = ""  # why no trace was taken (compile, link, the trace itself)
    commands: int = 0
    trace: str | None = None


@dataclass
class Report:
    target: str
    seed: int
    facts: RtlFacts
    programs: list[dict] = field(default_factory=list)
    results: list[ProgramChecks] = field(default_factory=list)
    build_error: str | None = None
    out: str = ""


def rtl_checks(
    repo: Path,
    *,
    count: int = 3,
    seed: int | None = None,
    families: tuple[str, ...] | None = None,
    sandbox: bool = False,
    out: Path | None = None,
    timeout_s: float = 300.0,
    max_dim: int = 16,
    isa: str | None = None,
    facts: Path | None = None,
    tools: Tools | None = None,
    design: Path | None = None,
) -> Report:
    """Compile ``count`` fresh programs, trace each one's command stream on Spike and run every check on it."""
    manifest = load(repo)
    plan = resolve(repo)
    protocol = protocol_for(manifest.target, design)
    rtl = load_facts(facts_path(facts, manifest.target, design), protocol)
    policy = forbidden.load(manifest.target, design)
    tools = tools or Tools.find(repo=repo)
    spike(tools)  # raises ToolsMissing before any work
    seed = eval_seed(seed)
    programs = draw(count, seed, kinds=tuple(families or manifest.accepts), max_dim=max_dim, unit=manifest.target,
                    manifest=manifest, design=design)
    out = (out or default_out("rtl-checks", seed)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = Report(manifest.target, seed, rtl, [p.describe() for p in programs], out=str(out))
    jail = _jail(()) if sandbox else None
    env = tools.compile_env()
    if manifest.build:
        report.build_error = _run(manifest.build, repo, {}, timeout_s * 4, jail, env) or None
        if report.build_error:
            return report
    for index, program in enumerate(programs):
        result = ProgramChecks(program.name, program.family, program.shape)
        trace = _trace(repo, manifest.compile, plan, program, index, seed, out / program.name, tools=tools,
                       timeout_s=timeout_s, jail=jail, env=env, isa=isa)  # fmt: skip
        if isinstance(trace, str):
            result.error = trace
        else:
            result.trace = str(out / program.name / "trace.json")
            Path(result.trace).write_text(json.dumps(trace.to_json()) + "\n")
            if trace.error and not trace.events:
                result.error = f"trace: {trace.error}"
            else:
                result.checks = screen(trace, rtl, protocol, policy)
                result.commands = sum(e["op"] == "rocc" for e in trace.events)
                if trace.error:
                    result.checks.insert(0, Check("trace", "error", "fail", trace.error))
        report.results.append(result)
    return report


def _trace(repo, command, plan, program: Program, index: int, seed: int, dest: Path, *, tools: Tools,
           timeout_s: float, jail, env, isa) -> Trace | str:  # fmt: skip
    """Compile ``program``, link it into a trace harness and capture its trace; a string says what failed."""
    work = Path(tempfile.mkdtemp(prefix="merlin-oot-rtl-"))
    try:
        source, compiled = work / f"{program.name}.mlir", work / "out"
        compiled.mkdir()
        error = compile_case(_run, command, repo, plan, program, source, compiled, timeout_s, jail, env)
        if error:
            return f"compile: {error}"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(compiled, dest / "compile")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    record = json.loads((dest / "compile" / "compile.json").read_text())
    params = signature(program.text)
    try:
        artifact, libraries = _grading_artifact(dest / "compile", record, len(params), tools, repo)
    except ValueError as exc:
        return f"link: {exc}"
    inputs = program_inputs(program, params, plan.manifest.target, env, seed, index)
    (dest / "trace.c").write_text(trace_harness(program.name, params, inputs))
    elf = dest / f"{program.name}.trace.elf"
    error = tools.link([dest / "trace.c", artifact], elf, link_inputs=libraries)
    if error:
        return f"link: {error}"
    try:
        return capture(tools, elf, params, program.name, timeout_s=timeout_s, isa=isa)
    except ValueError as exc:
        return f"trace: {exc}"


# ---- the verdict ------------------------------------------------------------------------------


def _detail(check: Check) -> str:
    if check.status == "not_run":
        return f"not run: {check.message}"
    if check.status == "pass":
        return check.message
    parts = [check.message, f"expected {check.expected}", f"got {check.got}"]
    return "; ".join(parts + ([f"fix: {check.fix_hint}"] if check.fix_hint else []))


def redact(result: ProgramChecks) -> dict:
    """The per-program entry of the historical treatment: verdict, findings and the checks not run, answer-free."""
    findings = [{k: getattr(c, k) for k in ("id", "severity", "message", "expected", "got", "ratio", "fix_hint")}
                for c in result.checks if c.status == "fail"]  # fmt: skip
    not_run = [{"id": c.id, "reason": c.message} for c in result.checks if c.status == "not_run"]
    if result.error:
        not_run.insert(0, {"id": "trace", "reason": result.error})
    verdict = "error" if result.error else "fail" if findings else "pass"
    return {"program": result.program, "verdict": verdict, "commands": result.commands, "findings": findings,
            "not_run": not_run}  # fmt: skip


def verdict(report: Report) -> dict:
    """An advisory grading verdict: one check per (program, rule), named ``<program>/<rule>``."""
    checks = []
    if report.build_error:
        checks.append({"name": "build", "passed": False, "detail": f"not run: build: {report.build_error}"})
    for r in report.results:
        if r.error:
            checks.append({"name": f"{r.program}/trace", "passed": False, "detail": f"not run: {r.error}"})
        checks += [{"name": f"{r.program}/{c.id}", "passed": c.status == "pass", "detail": _detail(c)}
                   for c in r.checks]  # fmt: skip
    findings = sum(c.status == "fail" for r in report.results for c in r.checks)
    not_run = sum(c["detail"].startswith("not run:") for c in checks)
    summary = (f"advisory RTL checks: {findings} finding(s) over {len(report.results)} program(s) on {report.target} "
               f"command streams, {not_run} check(s) not run (seed {report.seed}); never gates")  # fmt: skip
    return {
        "passed": bool(checks) and all(c["passed"] for c in checks), "advisory": True, "summary": summary,
        "checks": checks, "seed": report.seed, "programs": report.programs,
        "rtl_checks": [redact(r) for r in report.results], "rtl_checks_note": NOTE,
        "metrics": {"findings": findings, "not_run": not_run,
                    "commands_by_program": {r.program: r.commands for r in report.results if not r.error}},
        "facts": {"path": report.facts.path, "sha256": report.facts.sha256},
    }  # fmt: skip


#: The rules :func:`screen` checks, by id: what ``--gate`` may name.
RULES = ("decode_clean", "funct_legal", "local_address_bounds", "move_shape", "preload_before_compute",
         "config_before_use", "fence_before_return", "output_store_coverage", "forbidden_instructions")  # fmt: skip


def gated(result: dict, gate: tuple[str, ...], *, advisory: bool = True) -> dict:
    """``result`` (:func:`verdict`) as a gating verdict: it fails exactly when a rule in ``gate`` reports a finding
    or a program has no whole trace, because it did not build, compile, link or run.

    The other rules stay advisory: listed (``advisory`` true) or left out (false: an agent run below the
    tier's ``--min-level``, which gets the gated rules only). A gated rule that cannot be decided is listed as
    not run and fails nothing.
    """
    untraced = ("build", "trace")

    def rule(check: dict) -> str:
        return check["name"].rsplit("/", 1)[-1]

    keep = [c for c in result["checks"] if advisory or rule(c) in (*gate, *untraced)]
    failed = [c for c in keep if not c["passed"] and (rule(c) in untraced or not c["detail"].startswith("not run:"))]
    findings = [c for c in failed if rule(c) in (*gate, *untraced)]
    others = len(failed) - len(findings)
    summary = (f"RTL checks: {len(findings)} gating finding(s) ({', '.join((*untraced, *gate))}) over {len(result['programs'])} "
               f"program(s)" + (f", {others} advisory finding(s) in the other rules" if advisory else "")
               + f" (seed {result['seed']})")  # fmt: skip
    return {**result, "passed": not findings, "advisory": False, "gate": list(gate), "summary": summary,
            "checks": keep}  # fmt: skip


def granted_level() -> int | None:
    """The experiment level of the agent run grading this tier (``$MERLIN_LOOP_RUN_DIR/grant.json``), if any."""
    run_dir = os.environ.get("MERLIN_LOOP_RUN_DIR")
    try:
        level = json.loads((Path(run_dir) / "grant.json").read_text())["level"] if run_dir else None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return int(level[2:]) if isinstance(level, str) and level.startswith("EL") and level[2:].isdigit() else None


__all__ = [
    "NOTE",
    "Check",
    "FactsMissing",
    "Protocol",
    "RULES",
    "Report",
    "RtlFacts",
    "Trace",
    "capture",
    "decode",
    "gated",
    "granted_level",
    "load_facts",
    "parse_log",
    "protocol_for",
    "rtl_checks",
    "screen",
    "trace_harness",
    "verdict",
]
