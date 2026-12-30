"""How each contraction unit holds partial sums, derived from its mapping.

A schedule that sums over K one tile at a time needs three facts about the storage
between the steps:

``live_tiles``
    output tiles whose partial sums the unit holds at once
``continues``
    1 when a product can add to the partial sum already held
``seedable``
    1 when a partial sum can be loaded from outside before the first product

``continues`` and ``seedable`` are separate: a unit may chain products it computed itself and
still have no way to load a sum that software saved earlier.

A mapping states its stages and storage, and these facts follow from them. A mapping without a
``first_product`` stage leaves the chaining to hardware, so it has no facts here, and a pass that
needs them refuses it.
"""

from __future__ import annotations


def derive(design, name: str) -> dict[str, tuple[int, str]]:
    """``{field: (value, spec path)}`` for the mapping ``name``; a field the design leaves open is absent."""
    mapping = design.software["mappings"][name]
    where = f"sw.mappings.{name}"
    stages = {stage["role"]: stage for stage in mapping["stages"]}
    if "first_product" not in stages:
        return {}
    facts = {}
    if (tiles := _live_tiles(design, mapping)) is not None:
        facts["live_tiles"] = (tiles, where + ".result_storage")
    facts["continues"] = (int("next_product" in stages), where + ".stages")
    bindings = design.software.get("readout_bindings", {}).get(name, {})
    preload = any("bias_preload" in binding for binding in bindings.values())
    facts["seedable"] = (int("load_seed" in stages or preload),
                         f"sw.readout_bindings.{name}" if preload else where + ".stages")
    return facts


def _live_tiles(design, mapping):
    m, n, _ = mapping["tile"]
    memory = design.memory(mapping["result_storage"])
    return memory["rows"] // (m * -(-n // memory["row_elements"])) or None


__all__ = ["derive"]
