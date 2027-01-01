"""Compare decoded accumulator events with indexed sums and independently read back the rows."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict

import numpy as np
from numpy.typing import NDArray

from merlin.common.digest import canonical_sha256
from merlin.contracts.hardware.lanes import VectorMode
from merlin.contracts.hardware.tiles import TileGeometry, TileIssue
from merlin.contracts.model import Design
from merlin.contracts.views import Record
from merlin.verification.tiles import TileTrace, VectorIssueError
from merlin.verification.vector_registers import (
    VectorFile,
    VectorRegisters,
    VectorState,
)

from .indexed import evaluate


def _unsigned(values: NDArray[np.int8] | NDArray[np.int32], edge: int) -> list[int | None]:
    words = values.view(f"uint{values.itemsize * 8}").tolist()
    return [*words, *([None] * (edge - len(words)))]


def replay_tile(geometry: TileGeometry, slot: int, a: NDArray[np.int8], b: NDArray[np.int8],
                seed: NDArray[np.int32] | None) -> tuple[NDArray[np.int32], Record]:
    """Test a K-major input pair. A seed is passed to an actual tile initializer or refused."""
    unit, edge = geometry.unit, geometry.edge
    if unit.operand_bits != 8 or unit.accumulator_bits != 32:
        raise ValueError("the signed tile probe requires int8 panels and int32 rows")
    if a.dtype != np.int8 or b.dtype != np.int8 or a.ndim != 2 or b.ndim != 2 or not a.shape[0] or a.shape[0] != b.shape[0]:
        raise ValueError("expected two signed byte panels with the same nonzero reduction length")
    total, rows = a.shape
    columns = b.shape[1]
    if seed is not None and (seed.dtype != np.int32 or seed.shape != (columns,)):
        raise ValueError("expected a signed accumulator row")
    trace = TileTrace(geometry)
    if total * rows * columns > 1 << 20:
        raise ValueError("tile probe exceeds the arithmetic budget")
    writes = unit.control.writes_on_width_change if unit.control else 1
    dims = {"rows": rows, "columns": columns, "depth": min(unit.depth, total), "writes": writes}
    expected = np.zeros((rows, columns), dtype=np.int32)
    if seed is None and unit.zero:
        trace.configure(trace.inputs, **dims)
        trace.zero(slot)
    else:
        trace.configure(trace.output, **dims)
        if seed is not None:
            expected[:] = seed
        trace.vectors.write(0, trace.output, _unsigned(expected[0], edge))
        if unit.broadcast:
            trace.load(slot, 0)
        else:
            for i in range(rows):
                trace.load(slot, 0, row=i)

    left, right = 0, unit.operand_registers
    for start in range(0, total, unit.depth):
        depth = min(total - start, unit.depth)
        trace.configure(trace.inputs, **{**dims, "depth": depth})
        panels = (a[start:start + depth], b[start:start + depth])
        for base, panel in zip((left, right), panels, strict=True):
            for reg, values in zip(geometry.operands(base, depth), panel, strict=True):
                trace.vectors.write(reg, trace.inputs, _unsigned(values, edge))
        trace.update(slot, left, right)
        expected[:] = evaluate(geometry.equation(rows, columns, depth), (*panels, expected))

    trace.configure(trace.output, **dims)
    actual = np.empty_like(expected)
    for row in range(rows):
        trace.read(slot, row, 0)
        values = trace.vectors.read(0, trace.output)[:columns]
        actual[row] = np.asarray(values, dtype=np.uint32).view(np.int32)
    if not np.array_equal(actual, expected):
        raise ValueError("decoded tile readout disagrees with the indexed accumulator equation")
    if unit.discard:
        trace.discard()
    return actual, {"slot": slot, "mnk": [rows, columns, total], "seeded": seed is not None,
                    "accesses": dict(Counter(event.command for event in trace.events)),
                    "output_sha256": canonical_sha256(actual.tolist())}


def qualify_tile_words(geometry: TileGeometry) -> Record:
    """Start from known precision and extents. Exercise every data word on every slot."""
    unit = geometry.unit
    enc = unit.encoding
    assert enc is not None
    edge = geometry.edge
    setup = unit.control.writes_on_width_change if unit.control else 1

    def configure(trace: TileTrace, words: list[int], signed: bool) -> None:
        assert enc is not None
        if enc.setup is None:
            trace.configure(trace.inputs if signed else trace.output, rows=edge, columns=edge, depth=1, writes=setup)
            return
        rules = enc.setup
        mode, fmt = rules.signed if signed else rules.readout
        precision = rules.precision.encode(mode=2, format=3, result=0)
        events = [(precision, {2: mode, 3: fmt})] * setup
        events.append((rules.columns.encode(result=4, request=2), {2: edge}))
        if signed:
            events.append((rules.rows.encode(result=5, request=2), {2: edge}))
            events.append((rules.depth.encode(result=6, request=2), {2: 1}))
        trace.configure_words(tuple(events))
        if state := trace.vectors.state:
            mode_group = trace.inputs if signed else trace.output
            if not state.setting or state.setting.mode != mode_group or state.setting.length != edge:
                raise ValueError("tile setup did not set the vector length and register group")
            if state.scalars.get(4) != edge or signed and (state.scalars.get(5), state.scalars.get(6)) != (edge, 1):
                raise ValueError("tile setup did not return the effective extents")
        words.extend(word for word, _ in events)

    cases = []
    for slot in unit.slots:
        mode = geometry.vector
        live = unit.issue == TileIssue.VECTOR_COLUMNS
        trace = TileTrace(geometry, VectorFile(mode.engine, mode.register_bits, VectorState()) if live else None)
        words: list[int] = []
        right = unit.operand_registers
        last = edge - 1
        selector = enc.selector(slot, last)
        fields = {} if enc.selector_slot else {"slot": slot}
        seed = 0
        if enc.broadcast:
            configure(trace, words, False)
            trace.vectors.write(0, trace.output, [5] * edge)
            words.append(enc.broadcast.encode(slot=slot, vector=0))
            trace.issue(words[-1], {})
            seed = 5
        if enc.zero:
            configure(trace, words, True)
            words.append(enc.zero.encode(slot=slot))
            trace.issue(words[-1], {})
            seed = 0
        if enc.write_row:
            configure(trace, words, False)
            trace.vectors.write(0, trace.output, [7] * edge)
            words.append(enc.write_row.encode(**fields, index=1, vector=0))
            trace.issue(words[-1], {1: selector})
            seed = 7
        configure(trace, words, True)
        trace.vectors.write(0, trace.inputs, [2] * edge)
        trace.vectors.write(right, trace.inputs, [3] * edge)
        words.append(enc.update.encode(slot=slot, lhs=0, rhs=right))
        trace.issue(words[-1], {})
        configure(trace, words, False)
        words.append(enc.read_row.encode(**fields, index=1, vector=0))
        result = trace.issue(words[-1], {1: selector})
        if result != (seed + 6,) * edge or trace.vectors.read(0, trace.output) != result:
            raise ValueError("encoded tile row differs from the expected accumulator")
        if enc.discard:
            words.append(enc.discard.encode())
            trace.issue(words[-1], {})
        cases.append({"slot": slot, "words": words, "selector": selector, "last_element": result[-1]})
    return {"status": "checked_cpu", "scope": "canonical_data_words", "cases": cases,
            "setup_words_checked": enc.setup is not None, "device_executed": False,
            "vector_setup_checked": unit.issue == TileIssue.VECTOR_COLUMNS}


def qualify_tiles(geometry: TileGeometry) -> Record:
    """Full panels, signed extremes, continuation, and a tail on clamped units."""
    unit, edge = geometry.unit, geometry.edge
    if unit.operand_bits != 8 or unit.accumulator_bits != 32:
        return {"status": "blocked", "reason": "requires int8 operands and int32 accumulators"}
    if edge > 256 or unit.depth > 64 or edge * edge * (unit.depth + 1) > 1 << 18 or len(unit.slots) > 64:
        return {"status": "blocked", "reason": "tile exceeds the bounded CPU probe budget"}
    if 2 * unit.operand_registers > geometry.vector.engine.registers:
        return {"status": "blocked", "reason": "two disjoint operand windows required by this probe"}
    cases: list[Record] = []
    rng = np.random.default_rng(21)
    for slot in unit.slots:
        for full in (True, False):
            rows, columns = (edge, edge) if full or not unit.control else (max(edge - 1, 1), max(edge // 2, 1))
            k = unit.depth if full else unit.depth + 1
            a = rng.integers(-128, 128, (k, rows), dtype=np.int8)
            b = rng.integers(-128, 128, (k, columns), dtype=np.int8)
            seed = None
            if not full and (unit.broadcast or unit.write_row):
                seed = np.full(columns, np.iinfo(np.int32).max, dtype=np.int32)
                a[:, 0] = b[:, 0] = -128
            _, case = replay_tile(geometry, slot, a, b, seed)
            cases.append(case)
    result: Record = {"status": "checked_cpu", "scope": "decoded arithmetic and register effects",
                      "cases": cases, "encoding_checked": False}
    if unit.encoding:
        result["data_words"] = qualify_tile_words(geometry)
    if unit.row_writes:
        writes = geometry.write_groups(0, 0, edge)
        result["row_writeback"] = {
            "scope": "full row to register zero, cycles from each accepted group to its write",
            "latency_by_row": [geometry.write_groups(0, row, edge)[0].latency for row in range(edge)],
            "unreserved_groups": [i for i, group in enumerate(writes) if not group.reserved],
            "untracked_groups": [i for i, group in enumerate(writes) if not group.tracked],
        }
    if unit.panel_reads:
        probes = []
        for right in (0, 1):
            groups = geometry.read_windows(0, right)
            probes.append({"sources": [0, right], "groups": [asdict(g) for g in groups],
                           "unprotected_issues": sorted({i for g in groups for i in g.exposed})})
        result["read_intent"] = {
            "scope": "accepted update issues, before any downstream write arbitration",
            "cases": probes,
        }
    return result


def qualify_issue(geometry: TileGeometry, source: Design) -> Record:
    """Exercise decoded matrix issue against the parent's live encoded vector state."""
    from .vectors import _set, _setter, _setters

    unit = geometry.unit
    if unit.issue != TileIssue.NONEMPTY_VECTOR:
        raise ValueError("no vector issue rule")
    if (not unit.broadcast or unit.depth != 1 or unit.control or geometry.edge > 256
            or 2 * unit.operand_registers > geometry.vector.engine.registers):
        return {"status": "blocked", "reason": "requires fixed full-panel update and broadcast"}
    cpu = VectorRegisters(source, register_bits=geometry.vector.register_bits)
    setters = _setters(cpu)
    if not setters:
        return {"status": "blocked", "reason": "no available vector length setter"}
    trace = TileTrace(geometry, cpu.vectors)
    edge, slot = geometry.edge, unit.slots[0]

    def select(mode: VectorMode, length: int) -> Record:
        raw = cpu.control.encode(mode.element_bits, mode.group)
        state = _set(cpu, _setter(cpu, setters[0], raw, length), raw, length)
        trace.configure(mode, rows=edge, columns=edge, depth=1)
        return state

    cases = []
    for length in sorted({0, 1, geometry.vector.active or edge, edge}):
        setup = select(trace.output, edge)
        trace.vectors.write(0, trace.output, [5] * edge)
        trace.load(slot, 0)
        gate = select(trace.inputs, length)
        left, right = 0, unit.operand_registers
        trace.vectors.write(left, trace.inputs, [2] * edge)
        trace.vectors.write(right, trace.inputs, [3] * edge)
        count = len(trace.events)
        trace.update(slot, left, right)
        issued = len(trace.events) != count
        select(trace.output, edge)
        last = trace.read(slot, edge - 1, 0)
        if issued != bool(length) or last != (5 + 6 * bool(length),) * edge:
            raise ValueError("matrix dispatch or last row disagrees with the live length gate")
        cases.append({"setup": setup["word"], "gate": gate["word"], "length": length, "issued": issued,
                      "last_element": last[-1]})

    select(trace.inputs, 1)
    cpu.start = 1
    blocked = []
    for reason in ("restart", "disabled", "illegal"):
        if reason == "disabled":
            cpu.start = 0
            cpu.state.enabled = False
        elif reason == "illegal":
            cpu.state.enabled = True
            field = cpu.control.group
            raw = 1 << (field.offset + field.bit_width - 1)
            _set(cpu, _setter(cpu, setters[0], raw, 1), raw, 1)
        count = len(trace.events)
        try:
            trace.update(slot, left, right)
        except VectorIssueError as error:
            if reason != error.reason or len(trace.events) != count:
                raise
            blocked.append(reason)
        else:
            raise ValueError(f"unexpected update with {reason} vector state")
    return {"status": "checked_cpu", "cases": cases, "refused": blocked, "tile_encoding_checked": False}
