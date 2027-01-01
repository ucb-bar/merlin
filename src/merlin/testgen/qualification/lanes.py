"""Boundary probes for logical participation. These carry no device execution evidence."""

from merlin.contracts.hardware.components import Component
from merlin.contracts.hardware.divergence import MaskTrace, Warp
from merlin.contracts.hardware.families import LaneFamily, Matrix, describe
from merlin.contracts.hardware.lanes import Activity, ScalableVector, Vector, VectorMode
from merlin.contracts.views import Record


def probes(family: LaneFamily, mode: VectorMode | None = None) -> Record:
    """Check physical grouping and representative masks independently of the arithmetic."""
    if mode is not None and mode.engine != family:
        raise ValueError("mode belongs to a different family")
    rows: list[Record] = []
    result: Record = {"declaration": describe(family), "device_execution": "unmeasured",
                      "scope": "logical participation only", "cases": rows}

    def observe(case: str, activity: Activity) -> None:
        row: Record = {"case": case, "width": activity.width, "active": hex(activity.active),
                       "preserved": hex(activity.preserved), "agnostic": hex(activity.agnostic)}
        if simd := mode.datapath if mode else family.simd:
            groups = simd.groups(activity)
            row["simd_groups"] = [hex(group) for group in groups]
        rows.append(row)

    if isinstance(family, ScalableVector):
        if mode is None:
            return {**result, "requires": "selected vector mode"}
        width = mode.capacity
    else:
        width = family.elements if isinstance(family, Vector) else family.width
    if max(width, mode.register_bits // mode.element_bits if mode else 0) > 4096:
        return {**result, "requires": "larger lane probe budget"}
    if isinstance(family, Vector):
        observe("full_row", family.activity())
    elif isinstance(family, Warp):
        if family.block:
            result["launches"] = [
                {"warps": n, "threads": family.threads(n)} for n in sorted({1, family.block.max_warps})
            ]
        full = (1 << width) - 1
        observe("all_threads", Activity(width, full))
        if family.selection:
            values = tuple(-(i % 2) for i in range(width))
            observe("predicate", Activity(width, family.predicate(full, values)))
            observe("predicate_inverted", Activity(width, family.predicate(full, values, invert=True)))
            if family.selection.fallback:
                restored = family.predicate(full, (0,) * width, fallback=full)
                observe("empty_selection", Activity(width, restored))
        if family.first is None:
            return {**result, "requires": "divergence policy"}
        if family.stack_depth and width > 1:
            trace = MaskTrace(family, full)
            marker = trace.split(1)
            observe("first_path", trace.activity)
            trace.join(marker)
            observe("second_path", trace.activity)
            trace.join(marker)
            trace.finish()
            observe("reconverged", trace.activity)
    elif mode is not None:
        if mode.interleaved_banks and mode.dlen:
            beats = mode.register_bits // mode.dlen
            bank, row = mode.bank_row(mode.engine.registers - 1, beats - 1)
            if (bank + 1) * (row + 1) != mode.engine.registers * beats:
                raise ValueError("physical rows disagree with vector register capacity")
            result["scope"] = "logical participation and register layout"
            result["register_file"] = {"banks": bank + 1, "rows_per_bank": row + 1, "row_bits": mode.dlen}
        for n in sorted({0, 1, width - 1, width}):
            observe(f"length_{n}", mode.activity(n))
    return result


def component_probes(component: Component) -> Record:
    modes = dict(component.modes)
    return {name: probes(family, modes.get(name)) for name, family in component.families
            if not isinstance(family, Matrix)}
