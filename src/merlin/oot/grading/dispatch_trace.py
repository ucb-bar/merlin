"""Observe the specialized calls in the timed invocation of a checked ELF."""

import json
import subprocess
import tempfile
from collections import deque
from pathlib import Path
from threading import Timer

from merlin.common.digest import sha256_file
from merlin.infra.spike_log import commit_body, memory_write, record_body, register_writes
from merlin.oot.grading import measurement, run
from merlin.oot.grading.rtlchecks import CUSTOM, NM


def _calls(lines, begin, end, entries, arities):
    """Track RV64 call arguments and committed commands through out-of-line helpers."""
    regs = [0] * 32
    stack = {}
    stack_window = max(arities.values()) * 8
    active = None
    scoped = False
    calls = []
    for line in lines:
        body = record_body(line)
        if scoped and body.startswith(("trap", "exception")):
            raise ValueError("functional command replay trapped inside the measured invocation")
        if (record := commit_body(body)) is None:
            continue
        _, pc, word, effects = record
        if pc == begin:
            scoped = True
        if scoped:
            if active is not None and pc == active[0]:
                active = None
            if pc == end:
                if active is not None:
                    raise ValueError("a specialized routine did not return inside the measured invocation")
                return calls
            # A tail wrapper may jump to another named implementation on the same return address.
            if pc in entries and active is not None and regs[1] != active[0]:
                raise ValueError("specialized dispatch routines must have distinct call boundaries")
            if pc in entries and active is None:
                name = entries[pc]
                count = arities[name]
                arguments = regs[10:10 + min(count, 8)]
                arguments += [stack.get(regs[2] + i * 8) for i in range(max(0, count - 8))]
                if None in arguments or not regs[1]:
                    raise ValueError(f"{name}: could not recover all native call arguments")
                events = []
                calls.append((name, arguments, events))
                active = (regs[1], events)
            if active is not None:
                if word & 3 == 3 and word & 0x7f in CUSTOM:
                    active[1].append((pc, word, regs[(word >> 15) & 31], regs[(word >> 20) & 31]))
                elif word & 0x707f == 0x0f and (word >> 20) & 0x33 == 0x33:
                    active[1].append((pc, None, 0, 0))
        for register, value in register_writes(effects):
            if 0 < register < len(regs):
                regs[register] = value
        if (write := memory_write(effects)) is not None:
            address, value = write
            if regs[2] <= address < regs[2] + stack_window:
                stack[address] = value
    raise ValueError("the measured counter window did not complete in the functional replay")


def capture(outcome, rows, tools, target, design, *, timeout, expected=None, ordered=False):
    """Replay a completed timing window with the pinned functional accelerator."""
    timing = json.loads(Path(outcome.profile["report"]).read_text())
    scope = measurement.counter_scope(timing)
    if (timing.get("elf_sha256") != outcome.sha256 or not timing.get("timing_complete")
            or not timing.get("execution_completed") or timing.get("estimated_cycles") != outcome.cycles
            or timing.get("functional_status") != "PASS"):
        raise ValueError("command replay requires a complete, digest-bound timing window")
    return replay(outcome, scope, rows, tools, target, design, timeout=timeout, expected=expected, ordered=ordered)


def replay(outcome, scope, rows, tools, target, design, *, timeout, choice=None, isa=None, expected=None,
           ordered=False):
    """Trace a digest-bound window. Ordered evidence can include repeated symbols."""
    elf = Path(outcome.elf).resolve(strict=True)
    if sha256_file(elf) != outcome.sha256 or scope.get("elf_sha256") != outcome.sha256:
        raise ValueError("command replay requires a counter window bound to the linked ELF")
    names = {row["symbol"]: len(row["inputs"]) + len(row["outputs"]) for row in rows}
    listing = subprocess.run([tools.bin / NM, "--defined-only", elf], check=True, capture_output=True,
                             text=True, timeout=timeout).stdout
    entries = {}
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] in ("T", "t") and fields[2] in names:
            address, _, symbol = fields
            entries[int(address, 16)] = symbol
    if set(entries.values()) != names.keys():
        raise ValueError("the executed ELF must define every checked device symbol at its own address")
    calls = _run_trace(outcome, scope, tools, target, design, timeout,
                       lambda lines: _calls(lines, scope["begin_pc"], scope["end_pc"], entries, names),
                       choice=choice, isa=isa)
    return _bind_invocations(calls, names, expected=expected, ordered=ordered)


def _bind_invocations(calls, ordered_symbols, *, expected=None, ordered=False):
    """Check the input's path against every monitored symbol."""
    expected = tuple(ordered_symbols) if expected is None else tuple(expected)
    if ((not ordered and len(set(expected)) != len(expected)) or any(name not in ordered_symbols for name in expected)
            or tuple(name for name, _, _ in calls) != expected):
        raise ValueError("executed device calls differ from the checked dispatch order or multiplicity")
    if ordered:
        return tuple(calls)
    return {name: (arguments, events) for name, arguments, events in calls}


def _executed_compute(lines, scope, encodings):
    inside, observed = False, False
    for line in lines:
        body = record_body(line)
        if inside and body.startswith(("trap", "exception")):
            raise ValueError("functional command replay trapped inside the measured invocation")
        if (record := commit_body(body)) is None:
            continue
        _, pc, word, _ = record
        if pc == scope["begin_pc"]:
            inside = True
        if inside:
            if pc == scope["end_pc"]:
                return observed
            observed |= any(word & mask == value for mask, value in encodings)
    raise ValueError("the measured counter window did not complete in the functional replay")


def check_compute(outcome, scope, tools, target, design, *, timeout):
    """Verify numerical output and compute in the intended counter window before running timing."""
    from merlin.contracts import load_design
    from merlin.oot.grading.input import design_path

    spec = load_design(design_path(target, design))
    encodings = [(command["mask"], command["match"]) for command in spec.isa["instructions"]
                 if any(payload["name"] in ("compute", "compute_accumulate", "loop_ws", "loop_conv_ws")
                        for payload in command["payloads"])]
    if not encodings:
        raise ValueError("the design does not declare a compute command for functional replay")
    if not _run_trace(outcome, scope, tools, target, design, timeout,
                      lambda lines: _executed_compute(lines, scope, encodings)):
        raise ValueError("the functional invocation did not execute accelerator compute")


def _run_trace(outcome, scope, tools, target, design, timeout, read, *, choice=None, isa=None):
    elf = Path(outcome.elf).resolve(strict=True)
    if sha256_file(elf) != outcome.sha256 or scope.get("elf_sha256") != outcome.sha256:
        raise ValueError("command replay requires a counter window bound to the linked ELF")
    choice = choice or run.select(target, fidelity="functional", tools=tools, design=design)
    engine = choice.engine
    command = engine.command(tools, elf, isa=isa)
    if (engine.driver != "spike" or engine.fidelity != "functional" or not choice.engine_build.get("pinned")
            or not any(arg.startswith("--extension=") for arg in command)):
        raise ValueError("command replay requires pinned functional Spike with its accelerator extension")
    job = run.Job(elf, elf.parent, target, outcome, isa)
    with engine.hold(label="dispatch command replay"), tempfile.TemporaryFile(mode="w+t", dir=elf.parent) as output:
        with subprocess.Popen([command[0], "-l", "--log-commits", *command[1:]], cwd=elf.parent,
                              stdout=output, stderr=subprocess.PIPE, text=True, env=engine.env(job)) as proc:
            watchdog = Timer(timeout, proc.kill)
            watchdog.start()
            try:
                result = read(proc.stderr)
                tail = "".join(deque((line for line in proc.stderr if not line.startswith("core")), maxlen=12))
                status = proc.wait()
                output.seek(0)
                passed, _, detail = run.read_result(output.read() + tail, status, engine.name)
                if not passed:
                    raise ValueError(f"functional command replay: {detail}")
            finally:
                watchdog.cancel()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    return result
