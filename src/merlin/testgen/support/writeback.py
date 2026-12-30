"""Generate paired accumulator and readout evidence for local stateful equations."""

from collections.abc import Iterator
from math import prod
from pathlib import Path

import numpy as np

from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.pipeline import Pipeline
from merlin.contracts.isa.policy import forbidden
from merlin.contracts.kernels import Kernel, kernels
from merlin.contracts.model import Design
from merlin.contracts.views import Record
from merlin.testgen.qualification.indexed import check_domain
from merlin.testgen.qualification.writeback import packet_rows, replay_updates


def _exercise(design: Design, kernel: Kernel, row: Record) -> dict[str, np.ndarray]:
    rule, program = kernel.writeback, kernel.program
    assert rule is not None
    check_domain(kernel.equation)
    archive: dict[str, np.ndarray] = {}
    order = program.order if program else (*range(1, len(kernel.inputs)), 0)
    # Use different addresses when two inputs reside in the same memory.
    columns = [0] * len(order)
    args = []
    for column in range(len(order)):
        slot = order.index(column)
        columns[column] = sum(kernel.inputs[order.index(c)] == kernel.inputs[slot] for c in range(column))
    for i, (column, tensor) in enumerate(zip(order, kernel.equation.inputs, strict=True)):
        # Nonuniform inputs make column swaps and transposed DMA observable.
        values = (np.arange(prod(tensor.shape)) * (i + 2) + 3 * i) % 13 - 6
        data = values.reshape(tensor.shape).astype(tensor.dtype)
        archive[f"arg{i}"] = data
        args.append({columns[column]: data})
    visits = (tuple(columns),) * 2
    fields: dict[str, int] = {}
    if program:
        modes = design.isa["instructions"]
        mode, = [m for m in modes if m["id"] == kernel.instruction]
        fields = {f["name"]: 0 for f in mode["operands"]}
        fields.update({count: 1 for count, _ in program.loops})
        fields[program.end] = len(visits)
        if program.select:
            key, code = program.select
            fields[key] = code
        image = program.table.pack(tuple(columns)) * len(visits)
        archive["image"] = np.frombuffer(image, np.uint8)
    cases: list[dict[str, int]] = []
    broadcast = program.broadcast if program else None
    for reset in ((0, 1) if rule.clear else (0,)):
        for literal in ((False, True) if broadcast else (False,)):
            if rule.clear:
                fields[rule.clear] = reset
            if broadcast:
                fields[broadcast.enable] = int(literal)
                fields[broadcast.field] = (1 << broadcast.bits) - 1 if literal else 0
            case = len(cases)
            if program:
                word = encode(modes, kernel.instruction, fields)
                packet = word.to_bytes(mode["width"] // 8, mode["byteorder"])
                decoded, addresses = packet_rows(design, kernel, packet, image)
                if tuple(addresses) != visits or decoded != fields:
                    raise ValueError("packet cannot realize repeated address witness")
                archive[f"packet{case}"] = np.frombuffer(packet, np.uint8)
            state, outputs = replay_updates(kernel, fields, visits, *args)
            archive[f"state{case}"] = state[0]
            archive[f"readout{case}"] = outputs[0]
            cases.append(dict(fields))
    row.update(clear_field=rule.clear, visits=visits, before_clear=rule.before_clear, cases=cases)
    return archive


def probe_updates(design: Design) -> Iterator[tuple[Record, dict[str, np.ndarray]]]:
    pipe = Pipeline.read(design) if "packet_pipeline" in design.software["programming"] else None
    blocked = set(forbidden(design))
    for k in kernels(design):
        if k.writeback is None:
            continue
        row: Record = {"mapping": k.name, "instruction": k.instruction, "device_executed": False, "fx_match": False}
        if k.instruction.partition(".")[0] in blocked:
            row["status"] = "forbidden"
            yield row, {}
            continue
        try:
            archive = _exercise(design, k, row)
        except ValueError as error:
            row.update(status="probe_refused", reason=str(error))
            yield row, {}
            continue
        if pipe and k.program:
            from .packet_probes import connect

            try:
                streams = connect(design, pipe, k, row, archive)
            except ValueError as error:
                row["packet_execution"] = {"status": "probe_refused", "reason": str(error)}
            else:
                archive.update(streams)
                row["packet_execution"] = {
                    "status": "checked_cpu", "cases": len(row["cases"]),
                    "packets": len(archive["stream0"]), "device_executed": False,
                    "checks": ["queue_order", "dma", "state", "readout", "completion"],
                }
        row.update(status="checked_cpu", checks=["scalar", "numpy"])
        yield row, archive


def generate_updates(root: Path, design: Design) -> list[Record]:
    rows: list[Record] = []
    for row, archive in probe_updates(design):
        rows.append(row)
        if not archive:
            continue
        dest = root / "updates" / row["mapping"]
        dest.mkdir(parents=True, exist_ok=True)
        np.savez(dest / "tensors.npz", allow_pickle=False, **archive)
        row.update(directory=str(dest.relative_to(root)))
    return rows
