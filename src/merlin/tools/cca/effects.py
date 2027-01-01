"""Descriptions of affected outputs used in a lifted command report."""

from merlin.contracts.isa.effect_expression import EffectError as EffectError, Expr as Expr
from merlin.contracts.isa.effect_memory import (
    MAX_BYTES as MAX_BYTES,
    MAX_RANGES as MAX_RANGES,
    Footprint as Footprint,
    LocalAddresses as LocalAddresses,
    LocalMemory as LocalMemory,
    Region as Region,
    merged_ranges as _merge,
    constants as constants,
    footprints as footprints,
    local_addresses as local_addresses,
)

def _shape(region: dict) -> str:
    text = f"{region['rows']} rows of {region['row_bytes']} bytes every {region['row_stride']}"
    for count, stride in region.get("repeat", ()):
        text += f", {count} times every {stride}"
    return text


def write_note(command: str, effect: dict, keep: list) -> str:
    """The write-log note of one memory effect."""
    if "unbounded" in effect:
        kept = ", ".join(f"[0x{lo:x}, 0x{hi:x})" for lo, hi in keep) or "nothing"
        return f"accelerator may have written any memory except {kept} ({command}: {effect['unbounded']})"
    lo, hi = effect["ranges"][0][0], effect["ranges"][-1][1]
    regions = effect["regions"]
    action = "may have written" if any(r.get("coverage") == "upper_bound" for r in regions) else "wrote"
    if len(regions) == 1 and "name" not in regions[0]:
        r = regions[0]
        shape = "" if r["rows"] == 1 and "repeat" not in r else f", {_shape(r)}"
    else:
        shape = ": " + "; ".join(f"{r.get('name', 'region')} {_shape(r)}" for r in regions)
    if "relative_to" in effect:
        return f"accelerator {action} memory [sp0{lo:+#x}, sp0{hi:+#x}) where sp0 is {effect['relative_to']} ({command}{shape})"
    return f"accelerator {action} memory [0x{lo:x}, 0x{hi:x}) ({command}{shape})"


# ---- local addresses ------------------------------------------------------------------------
