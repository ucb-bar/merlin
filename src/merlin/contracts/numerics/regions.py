"""Declarations for linear tensor regions: each output is a weighted sum of inputs plus a constant."""

OPAQUE = "opaque"
FIELDS = {"inputs", "terms", "weights", "result", "stages"}


def validate_regions(design):
    """``opaque`` moves whole-byte elements unchanged; any other result is an integer sum.

    ``terms`` bounds the inputs summed into one output, or is None when only the result format bounds them. A row with
    ``products`` names a matrix mapping, and may also sum matrix products of two inputs.
    """
    regions = design.software.get("region_mappings", {})
    formats = design.numerics["formats"]
    if not isinstance(regions, dict):
        raise ValueError("region_mappings must be a dictionary")
    taken = {name for group in ("mappings", "elementwise_mappings", "move_mappings", "indexed")
             for name in design.software.get(group, {})}
    for name, row in regions.items():
        if (not isinstance(name, str) or not name.isidentifier() or name in taken
                or not isinstance(row, dict) or set(row) - {"products"} != FIELDS):
            raise ValueError(f"{name}: invalid region mapping fields or name")
        terms, weights = row["terms"], row["weights"]
        if terms is not None and (type(terms) is not int or terms < 1):
            raise ValueError(f"{name}: terms is a positive bound or None")
        if (not isinstance(weights, list) or len(weights) != 2 or any(type(w) is not int for w in weights)
                or weights[0] > weights[1]):
            raise ValueError(f"{name}: weights is an ordered integer interval")
        if not isinstance(row["stages"], list) or not row["stages"]:
            raise ValueError(f"{name}: a region mapping requires its hardware stages")
        product = design.software["mappings"].get(row.get("products"))
        if "products" in row and not (
                product and design.numerics["reductions"][product["reduction"]]["accumulator"] == row["result"]):
            raise ValueError(f"{name}: products require a matrix mapping that accumulates in the result format")
        if row["result"] == OPAQUE:
            if (row["inputs"], terms, weights) != (OPAQUE, 1, [1, 1]):
                raise ValueError(f"{name}: an opaque result copies at most one opaque input")
            continue
        used = [*row["inputs"], row["result"]] if isinstance(row["inputs"], list) and row["inputs"] else [None]
        if any(not isinstance(fmt, str) or formats.get(fmt, {}).get("kind") != "signed_integer" for fmt in used):
            raise ValueError(f"{name}: a summed region requires signed integer inputs and result")
        if not design.software.get("readout_bindings", {}).get(name):
            raise ValueError(f"{name}: a summed region requires a readout binding")
