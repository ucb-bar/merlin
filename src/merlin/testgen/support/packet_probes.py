"""Surround one address-program witness with its declared packet transfers.

This is a single-instruction test fixture. Every source, initial accumulator,
micro-op and expected writeback comes from the existing scalar test case.
"""

from collections.abc import Mapping
from hashlib import sha256
from itertools import pairwise
from typing import Literal

import numpy as np

from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.pipeline import Pipeline, Route
from merlin.contracts.isa.policy import forbidden
from merlin.contracts.kernels import Kernel
from merlin.contracts.model import Design
from merlin.contracts.views import Record
from merlin.testgen.qualification.packets import Command, execute
from merlin.testgen.qualification.writeback import packet_rows


def _unique(routes: list[Route], description: str) -> Route:
    if len(routes) != 1:
        raise ValueError(f"expected one {description} route, found {len(routes)}")
    return routes[0]


def _encode(design: Design, pipe: Pipeline, steps: list[tuple[Route, dict[str, int]]]) -> np.ndarray:
    """Issue neighbor tokens only at transitions between engines."""
    blocked = forbidden(design)
    for (before, producer), (after, consumer) in pairwise(steps):
        distance = pipe.engines.index(after.engine) - pipe.engines.index(before.engine)
        if distance == 0:
            continue
        if abs(distance) != 1:
            raise ValueError(f"no direct token channel from {before.engine} to {after.engine}")
        producer[pipe.signals[int(distance > 0)]] = 1
        consumer[pipe.waits[int(distance < 0)]] = 1

    modes = design.isa["instructions"]
    packets = []
    for route, fields in steps:
        if route.instruction in blocked:
            raise ValueError(f"forbidden packet {route.instruction}")
        mode, = (m for m in modes if m["id"] == route.instruction)
        args = {f["name"]: 0 for f in mode["operands"]}
        if route.select:
            args.update([route.select])
        word = encode(modes, route.instruction, args | fields)
        raw = word.to_bytes(mode["width"] // 8, mode["byteorder"])
        packets.append(np.frombuffer(raw, np.uint8))
    return np.stack(packets)


def _bytes(array: np.ndarray, pipe: Pipeline) -> bytes:
    order: Literal["<", ">"] = "<" if pipe.dma.byteorder == "little" else ">"
    return array.astype(array.dtype.newbyteorder(order)).tobytes()


def connect(design: Design, pipe: Pipeline, kernel: Kernel, row: Record,
            archive: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Populate contiguous tiles starting at zero and read back the first result."""
    rule, program = kernel.writeback, kernel.program
    if not rule or not program:
        raise ValueError("expected a packet update")
    execute_route = _unique([r for r in pipe.routes if r.action == "execute" and r.instruction == kernel.instruction
                             and r.select in (None, program.select)], "execution")
    store = _unique([r for r in pipe.routes if r.action == "write" and r.storage == rule.readout], "readout")
    finish = _unique([r for r in pipe.routes if r.action == "complete"], "completion")
    sources: dict[str, dict[int, bytes]] = {}
    for i, (memory, column) in enumerate(zip(kernel.inputs, program.order, strict=True)):
        index = row["visits"][0][column]
        sources.setdefault(memory, {})[index] = _bytes(archive[f"arg{i}"], pipe)
    images = {program.memory: archive["image"].tobytes()}
    for name, rows in sources.items():
        if name in images or sorted(rows) != list(range(len(rows))):
            raise ValueError("probe needs disjoint, contiguous address rows")
        images[name] = b"".join(rows[i] for i in range(len(rows)))

    dma = pipe.dma
    one = {dma.rows: 1, dma.columns: 1, dma.stride: 1}
    loads = []
    for name, data in images.items():
        route = _unique([r for r in pipe.routes if r.action == "read" and r.storage == name], f"{name} load")
        count = len(data) // design.software["memories"][name]["address_unit"]["bytes"]
        loads.append((route, {dma.rows: 1, dma.columns: count, dma.stride: count}))
    # Group reads on each engine, ending at the compute engine.
    stage = pipe.engines.index(execute_route.engine)
    loads.sort(key=lambda item: -abs(pipe.engines.index(item[0].engine) - stage))
    images[rule.readout] = bytes([0xA5]) * archive["readout0"].nbytes
    generated = {f"external.{name}": np.frombuffer(data, np.uint8) for name, data in images.items()}
    evidence = []
    for i, fields in enumerate(row["cases"]):
        steps = [*loads, (execute_route, dict(fields)), (store, one), (finish, {})]
        generated[f"stream{i}"] = _encode(design, pipe, [(r, f.copy()) for r, f in steps])
        evidence.append(verify_stream(design, pipe, kernel, archive | generated, i))
    row["packet_checks"] = evidence
    return generated


def verify_stream(design: Design, pipe: Pipeline, kernel: Kernel, arrays: Mapping[str, np.ndarray],
                  case: int) -> Record:
    """Replay saved bytes and check state, readout and unchanged external inputs."""
    if not kernel.writeback:
        raise ValueError("missing packet readout")
    packets = tuple(packet.tobytes() for packet in arrays[f"stream{case}"])
    images = {key.removeprefix("external."): arrays[key].tobytes() for key in arrays if key.startswith("external.")}
    actual = execute(design, packets, images)
    operations = [cmd for cmd in actual.commands.values() if cmd.kernel]
    fields, _ = packet_rows(design, kernel, arrays[f"packet{case}"].tobytes(), arrays["image"].tobytes())
    if len(operations) != 1 or operations[0].kernel != kernel:
        raise ValueError("stream must run exactly the requested equation")
    # Only the dependency bits may differ from the standalone packet.
    flags = (*pipe.waits, *pipe.signals)
    if any(operations[0].fields[key] != value for key, value in fields.items() if key not in flags):
        raise ValueError("stream and standalone packet operands disagree")
    expected = images | {kernel.writeback.readout: _bytes(arrays[f"readout{case}"], pipe)}
    if actual.external != expected or actual.local[kernel.output, 0] != _bytes(arrays[f"state{case}"], pipe):
        raise ValueError("packet replay disagrees with the update witness")
    return {
        "stream_sha256": sha256(b"".join(packets)).hexdigest(),
        "state_sha256": sha256(actual.local[kernel.output, 0]).hexdigest(),
        "readout_sha256": sha256(actual.external[kernel.writeback.readout]).hexdigest(),
        "parents": [list(actual.commands[i].parents) for i in range(len(packets))],
        "refusals": _controls(design, pipe, packets, images, actual.commands),
    }


def _controls(design: Design, pipe: Pipeline, packets: tuple[bytes, ...], images: dict[str, bytes],
              commands: dict[int, Command]) -> dict[str, str]:
    """Break completion, dependencies, DMA or the iteration space, one change at a time."""
    refusals: dict[str, str] = {}

    def refuse(case: str, stream: tuple[bytes, ...], reason: str, data: dict[str, bytes] = images) -> None:
        try:
            execute(design, stream, data)
        except ValueError as error:
            if reason not in str(error):
                raise ValueError(f"{case}: unexpected refusal ({error})") from error
            refusals[case] = str(error)
        else:
            raise ValueError(f"{case}: accepted a packet stream missing a required effect")

    def change(index: int, key: str, value: int) -> bytes:
        cmd = commands[index]
        word = encode(modes, cmd.route.instruction, cmd.fields | {key: value})
        mode = next(m for m in modes if m["id"] == cmd.route.instruction)
        return word.to_bytes(len(cmd.packet), mode["byteorder"])

    modes = design.isa["instructions"]
    work, = (i for i, command in commands.items() if command.kernel)
    kernel = commands[work].kernel
    assert kernel and kernel.program
    program = kernel.program
    refuse("incomplete", packets[:-1], "one final completion")
    refuse("short_image", packets, "external DMA range",
           images | {program.memory: images[program.memory][:-1]})

    # A direct final signal/wait makes the last store a predecessor of completion.
    i = len(packets) - 2
    delta = pipe.engines.index(commands[i + 1].route.engine) - pipe.engines.index(commands[i].route.engine)
    if delta:
        send, wait = pipe.signals[int(delta > 0)], pipe.waits[int(delta < 0)]
        before = packets[:i] + (change(i, send, 0),)
        refuse("missing_signal", before + (packets[-1],), "unbalanced tokens")
        refuse("early_completion", before + (change(i + 1, wait, 0),), "completion can precede")

    # An empty iteration still consumes its tokens. It cannot initialize the result row.
    fields = commands[work].fields
    for field in (program.end, *(count for count, _ in program.loops)):
        empty = fields[program.begin] if field == program.end else 0
        variant = packets[:work] + (change(work, field, empty),) + packets[work + 1:]
        refuse("empty_" + field, variant, "uninitialized")
    return refusals
