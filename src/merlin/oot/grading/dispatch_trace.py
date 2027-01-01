"""Observe the specialized calls in the timed invocation of a checked ELF."""

import json
import subprocess
import tempfile
import time
from collections import deque
from itertools import zip_longest
from pathlib import Path

from merlin.common.digest import sha256_file
from merlin.infra.spike_log import commit_body, memory_write, record_body, register_writes
from merlin.oot.engines import watchdog
from merlin.oot.grading import measurement, run
from merlin.oot.grading.rtlchecks import CUSTOM, NM
from merlin.verification.command_replay import CommandMismatch


def _zero_objects(elf, listing):
    """Read initialized, named read-only objects from the bound RV64 executable."""
    from merlin.runtime.program import flat_image

    image, layout = flat_image(elf.read_bytes())
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) != 4 or fields[2] not in ("r", "R"):
            continue
        start, size = (int(part, 16) for part in fields[:2])
        if not size or not any(s["address"] <= start and start + size <= s["address"] + s["bytes"]
                               for s in layout["segments"]):
            continue
        offset = start - layout["base"]
        if not any(memoryview(image)[offset:offset + size]):
            yield start, start + size


def _calls(lines, begin, end, entries, arities, *, protected=()):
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
        # The linker may put read-only sections in a writable segment. Watch the
        # whole replay, including initialization before the measured invocation.
        if protected and "mem" in effects:
            for i, token in enumerate(effects):
                if token == "mem" and i + 2 < len(effects) and effects[i + 2].startswith("0x"):
                    address = int(effects[i + 1], 16)
                    length = max(8, (len(effects[i + 2]) - 2 + 1) // 2)
                    if any(address < end_ and start < address + length for start, end_ in protected):
                        raise ValueError("host write overlaps a read-only padding constant")
        if (write := memory_write(effects)) is not None:
            address, value = write
            if regs[2] <= address < regs[2] + stack_window:
                stack[address] = value
    raise ValueError("the measured counter window did not complete in the functional replay")


def capture(outcome, rows, tools, target, design, *, timeout, expected=None, ordered=False, choice=None, padding=None):
    """Check a completed timing window on its pinned engine without replacing the timing receipt."""
    timing = json.loads(Path(outcome.profile["report"]).read_text())
    scope = measurement.counter_scope(timing)
    if (timing.get("elf_sha256") != outcome.sha256 or not timing.get("timing_complete")
            or not timing.get("execution_completed") or timing.get("estimated_cycles") != outcome.cycles
            or timing.get("functional_status") != "PASS" or not scope):
        raise ValueError("command replay requires a complete, digest-bound timing window")
    return replay(outcome, scope, rows, tools, target, design, timeout=timeout, expected=expected, ordered=ordered,
                  choice=choice, padding=padding)


def check_matrix_commands(outcome, command_ir, spec, tools, design, *, timeout, expected=None, choice=None,
                          on_invocation=None):
    """Compare a checked command stage with the instructions and operands of its linked ELF."""
    from collections import Counter

    from merlin.compiler.lower.device_commands import WAIT, select
    from merlin.compiler.schedule.commands.ir import ConcretePtr, concretize, instances
    from merlin.compiler.target.common.loops.scf_commands import read_schedules
    from merlin.contracts.isa import decode, decode_payload
    from merlin.contracts.isa.policy import forbidden, refuse

    schedules = read_schedules(command_ir)
    rows = [{"symbol": symbol, "inputs": [None] * len(schedule.args), "outputs": []}
            for symbol, schedule in schedules.items()]
    invocations = capture(outcome, rows, tools, spec.name, design, timeout=timeout, expected=expected, ordered=True,
                          choice=choice)
    instructions = {row["id"]: row for row in spec.isa["instructions"]}
    policy = forbidden(spec)
    counters = []
    for symbol, bases, events in invocations:
        schedule = select(schedules[symbol], spec)
        addresses = dict(zip((arg.name for arg in schedule.args), bases, strict=True))
        counts = Counter()
        by_buffer = {}
        for index, (call, event) in enumerate(zip_longest(instances(schedule), events)):
            if call is None or event is None:
                raise ValueError(f"{symbol}: executed and scheduled command counts differ at {index}")
            command, env = call
            _, word, rs1, rs2 = event
            if word is None:
                observed = WAIT, {}
            else:
                opcode, _ = decode(instructions.values(), word)
                refuse(policy, (opcode,), "executed matrix commands")
                registers = {"rs1": rs1, "rs2": rs2}
                form, _ = decode_payload(instructions[opcode], registers)
                observed = f"{opcode}.{form}", registers
            symbolic = concretize(command, env)
            operands = {
                name: (addresses[value.tensor] + value.offset if isinstance(value, ConcretePtr) else value) % (1 << 64)
                for name, value in symbolic.items()
            }
            if observed != (command.instr, operands):
                raise CommandMismatch(f"{symbol} execution diverges", index, (command.instr, operands), observed)
            counts[observed[0]] += 1
            # Attribute a command only after its executed register operands match.
            for tensor in {value.tensor for value in symbolic.values() if isinstance(value, ConcretePtr)}:
                by_buffer.setdefault(tensor, Counter())[observed[0]] += 1
        if on_invocation is not None:
            on_invocation(symbol, bases, events)
        counters.append({"symbol": symbol, "commands": dict(counts),
                         "commands_by_host_buffer": {name: dict(by_buffer[name]) for name in sorted(by_buffer)}})
    return {"elf_sha256": outcome.sha256, "exact_match": True, "invocations": counters}


def replay(outcome, scope, rows, tools, target, design, *, timeout, choice=None, isa=None, expected=None,
           ordered=False, padding=None):
    """Trace a digest-bound window. Ordered evidence can include repeated symbols."""
    elf = Path(outcome.elf).resolve(strict=True)
    if sha256_file(elf) != outcome.sha256 or scope.get("elf_sha256") != outcome.sha256:
        raise ValueError("command replay requires a counter window bound to the linked ELF")
    names = {row["symbol"]: len(row["inputs"]) + len(row["outputs"]) for row in rows}
    listing = subprocess.run([tools.bin / NM, "--defined-only", "--print-size", elf], check=True, capture_output=True,
                             text=True, timeout=timeout).stdout
    entries = {}
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) in (3, 4) and fields[-2] in ("T", "t") and fields[-1] in names:
            address, symbol = fields[0], fields[-1]
            entries[int(address, 16)] = symbol
    if set(entries.values()) != names.keys():
        raise ValueError("the executed ELF must define every checked device symbol at its own address")
    protected = tuple(_zero_objects(elf, listing)) if padding is not None else ()
    calls = _run_trace(outcome, scope, tools, target, design, timeout,
                       lambda lines: _calls(lines, scope["begin_pc"], scope["end_pc"], entries, names,
                                            protected=protected),
                       choice=choice, isa=isa)
    if padding is not None:
        padding.extend(protected)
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


def _executed_compute(lines, scope, encodings, *, check=None):
    registers = [0] * 32
    inside, observed = False, False
    for line in lines:
        body = record_body(line)
        if inside and body.startswith(("trap", "exception")):
            raise ValueError("functional command replay trapped inside the measured invocation")
        if (record := commit_body(body)) is None:
            continue
        _, pc, word, effects = record
        if pc == scope["begin_pc"]:
            inside = True
        if inside:
            if pc == scope["end_pc"]:
                return observed
            observed |= any(word & mask == value for mask, value in encodings)
            if check and word & 127 in CUSTOM:
                check(pc, word, registers[(word >> 15) & 31], registers[(word >> 20) & 31])
        if check:
            for register, value in register_writes(effects):
                if 0 < register < len(registers):
                    registers[register] = value
    raise ValueError("the measured counter window did not complete in the functional replay")


def compute_commands(design) -> set[str]:
    """The commands that start a product: the spec's ``matmul`` operations and its mappings' compute stages."""
    stages = [stage for mapping in design.software["mappings"].values() for stage in mapping["stages"]]
    return {stage["instruction"] for stage in stages if stage["role"] in ("compute", "first_product", "next_product")} | {
        command["id"] for command in design.isa["instructions"]
        if any(case["op"] == "matmul" for form in command.get("payloads", ()) for case in form.get("cases", ()))}


def transfer_checker(spec, evidence):
    """Decode each retired command using the state established by prior config commands."""
    from merlin.oot.grading.command_checks import decoded
    from merlin.verification.command_stream import Abstained, Machine, Refuted

    machine = Machine(spec)
    if len(machine.movers) != 1:
        raise ValueError("transfer checking needs one unambiguous data mover")

    def check(pc, word, rs1, rs2):
        event = {"op": "rocc", "pc": pc, "insn": word, "rs1": rs1, "rs2": rs2}
        command, = decoded(spec, [event])
        if command.error:
            raise ValueError(f"command at {pc:#x}: {command.error}")
        name = f"{command.name}.{command.form}"
        try:
            transfer = machine.check_transfer(name, command.fields)
        except (Refuted, Abstained) as exc:
            raise ValueError(f"{name} at {pc:#x}: {exc}") from exc
        if transfer:
            direction, width = transfer
            stats = evidence.setdefault(direction, {"commands": 0, "max_row_bytes": 0})
            stats["commands"] += 1
            stats["max_row_bytes"] = max(stats["max_row_bytes"], width)

    return check


def check_compute(outcome, scope, tools, target, design, *, timeout, choice=None, transfers=False):
    """Verify accelerator compute inside the same invocation that supplies timing."""
    from merlin.contracts import load_design
    from merlin.oot.grading.input import design_path

    spec = load_design(design_path(target, design))
    encodings = [(command["mask"], command["match"]) for command in spec.isa["instructions"]
                 if command["id"] in compute_commands(spec)]
    if not encodings:
        raise ValueError("the design does not declare a compute command for functional replay")
    evidence = {}
    check = transfer_checker(spec, evidence) if transfers else None
    if not _run_trace(outcome, scope, tools, target, design, timeout,
                      lambda lines: _executed_compute(lines, scope, encodings, check=check), choice=choice):
        raise ValueError("the functional invocation did not execute accelerator compute")
    if transfers:
        if not {"load", "store"} <= evidence.keys():
            raise ValueError("dense transfer probe needs a device load and store")
        outcome.profile["transfers"] = evidence


def _run_trace(outcome, scope, tools, target, design, timeout, read, *, choice=None, isa=None):
    elf = Path(outcome.elf).resolve(strict=True)
    if sha256_file(elf) != outcome.sha256 or scope.get("elf_sha256") != outcome.sha256:
        raise ValueError("command replay requires a counter window bound to the linked ELF")
    choice = choice or run.select(target, fidelity="cycle-approx", tools=tools, design=design)
    engine = choice.engine
    timed = engine.driver == "annotated-spike" and engine.fidelity == "cycle-approx"
    if not choice.engine_build.get("pinned") or not (timed or (engine.driver == "spike" and engine.fidelity == "functional")):
        raise ValueError("command replay requires a pinned Spike engine")
    job = run.Job(elf, elf.parent, target, outcome, isa)
    with engine.hold(label="dispatch command trace"), tempfile.TemporaryDirectory(dir=elf.parent) as temp:
        start = time.monotonic()
        previous = outcome.profile.get("report") if timed else None
        replay_only = bool(previous)
        if timed:
            from merlin.oot.engines.drivers.annotated_spike import REPORT, SCOPE

            scope_path = (Path(previous).resolve().parent if previous else elf.parent) / SCOPE
            binding = json.loads(scope_path.read_text())
            if binding != scope:
                raise ValueError("trace and timing need the same counter binding")
            # Replaying an archived ELF must leave the original timing receipt intact.
            report_path = (Path(temp) if replay_only else elf.parent) / REPORT
            report_path.unlink(missing_ok=True)
            command = engine.command(tools, elf, isa=isa, scope_path=scope_path, report_path=report_path)
        else:
            command = engine.command(tools, elf, isa=isa)
        if not any(arg.startswith("--extension=") for arg in command):
            raise ValueError("command replay requires an accelerator extension")
        with tempfile.TemporaryFile(mode="w+t", dir=temp) as output:
            with subprocess.Popen([command[0], "-l", "--log-commits", *command[1:]], cwd=elf.parent,
                                  stdout=output, stderr=subprocess.PIPE, text=True, env=engine.env(job)) as proc:
                with watchdog(proc, timeout, engine.name):
                    result = read(proc.stderr)
                    tail = "".join(deque((line for line in proc.stderr if not line.startswith("core")), maxlen=12))
                    status = proc.wait()
                    output.seek(0)
                    log = output.read() + tail
                    passed, _, detail = run.read_result(log, status, engine.name)
                    if timed and not replay_only:
                        (job.dest / f"{engine.name}.log").write_text(log)
                        outcome.passed, outcome.detail = passed, detail
                        outcome.profile.update(engine.profile(job, log))
                        engine.finish(job)
                        outcome.seconds += time.monotonic() - start
                    if not passed:
                        raise ValueError(f"command trace: {detail}")
    return result


def product_trace(job, choice, tools, design, params, *, timeout, evidence=None, loads=False):
    """Bind retired products and their storage effects to the checked forward invocation."""
    from merlin.contracts import load_design
    from merlin.oot.engines.drivers.annotated_spike import read_window
    from merlin.oot.grading import rtlchecks

    spec = load_design(design)
    timed = choice.engine.driver == "annotated-spike"
    scope = choice.engine.bind(tools, job) if timed else {**read_window(tools, job.elf), "elf_sha256": job.outcome.sha256}
    entry, stack = rtlchecks._trace_symbols(tools, job.elf, params)

    def inspect(lines):
        retired = []

        def records():
            inside = False
            for line in lines:
                body = record_body(line)
                if inside and body.startswith(("trap", "exception")):
                    raise ValueError("trap during forward")
                if (record := commit_body(body)) is not None:
                    if record.pc == scope["begin_pc"]:
                        inside = True
                    if inside and record.pc == scope["end_pc"]:
                        return
                    if inside and record.word & 127 in CUSTOM:
                        retired.append((record.pc, record.word))
                yield line
            raise ValueError("incomplete forward invocation")

        stream = records()
        trace = rtlchecks.parse_log(stream, entry, params, job.elf.stem, stack_args=stack, routines=frozenset())
        for _ in stream:
            pass
        issued = [(e["pc"], e["insn"]) for e in trace.events if e["op"] == "rocc"]
        if trace.error or not trace.returned or retired != issued:
            raise ValueError("forward trace and retired accelerator instructions disagree")
        return trace

    # Finish the numerical check before judging how the program produced its outputs.
    trace = _run_trace(job.outcome, scope, tools, job.target, design, timeout, inspect,
                       choice=choice, isa=job.isa)
    if not timed:  # it raises for a wrong output
        job.outcome.passed = True
    return product_flow(spec, trace, evidence=evidence, loads=loads)


def product_flow(spec, trace, *, evidence=None, loads=False):
    """Track product rows, or with ``loads`` also loaded rows, to a readout and then to output memory or a live host read."""
    import math

    from merlin.oot.grading import command_checks as checks

    products = compute_commands(spec)
    commands = checks.footprints(spec, trace.events)
    proof = evidence if evidence is not None else {}
    proof.update(commands=len(commands), prefix=[c.name for c in commands[:32]])
    outputs = [(p["address"], p["address"] + math.prod(p["shape"]) * checks.BYTES[p["element"]])
               for p in trace.params if p["output"]]
    by_event = {c.event: c for c in commands}
    live, host, pending = set(), set(), set()
    readouts = reads = 0
    for index, event in enumerate(trace.events):
        if event["op"] == "device_store":
            # Commit-log memory records belong to the immediately preceding command.
            addresses = range(event["addr"], event["addr"] + event["size"])
            host.difference_update(addresses)
            host.update(pending.intersection(addresses))
            continue
        pending.clear()
        if event["op"] in ("load", "store"):
            addresses = range(event["addr"], event["addr"] + (event["size"] or 1))
            if event["op"] == "store":
                host.difference_update(addresses)
            elif not host.isdisjoint(addresses):
                reads += 1
            continue
        if index not in by_event:
            continue
        command = by_event[index]
        touch = command.touch
        if command.error or not touch or touch.problem:
            raise ValueError(f"unknown storage effect at command {command.index}")
        if not touch.write:
            continue

        def rows(places, touch=touch, command=command):
            result = set()
            for place in places:
                for name, span in touch.rows(place):
                    if span.start < 0 or span.stop > place.store["rows"]:
                        raise ValueError(f"unsupported row range at command {command.index}")
                    result.update((name, i) for i in span)
            return result

        # All simultaneous destinations depend on the same pre-instruction state.
        sources = live.copy() if touch.parts else live
        for part in touch.parts or (touch,):
            destination = rows([part.write], touch=part)
            carries = (command.name in products or not sources.isdisjoint(rows(part.reads, touch=part))
                       or loads and any(not place.store for place in part.reads))
            if not part.write.accumulate:
                live.difference_update(destination)
            if carries:
                live.update(destination)
        if checks.writes_host(command):
            place = next(p for p in touch.writes if not p.store)
            if touch.parts:
                part = next(part for part in touch.parts if part.write is place)
                carries = command.name in products or not sources.isdisjoint(rows(part.reads, touch=part))
            height, width = touch.extent(place)
            bits = spec.numerics["formats"][place.format or touch.reads[0].format]["bits"]
            if height * width * bits > 8 * 1024 * 1024 or bits % 8:
                raise ValueError("unsupported readout size for a development probe")
            for r in range(height):
                start = place.at + r * (place.stride or 0)
                span = range(start, start + width * bits // 8)
                host.difference_update(span)
                if carries:
                    pending.update(span)
            readouts += int(carries)
    direct = sum(any(lo <= address < hi for lo, hi in outputs) for address in host)
    proof.update(product_readouts=readouts, host_reads=reads, direct_output_bytes=direct)
    if not commands:
        raise ValueError("forward() issued no accelerator command")
    if not readouts or not (reads or direct):
        raise ValueError("no product row reached a readout consumed by the host or a returned buffer")
    return proof
