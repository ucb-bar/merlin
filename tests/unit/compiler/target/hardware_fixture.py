"""Synthetic hardware facts documents for family tests that have no design behind them.

Each integer is attributed to ``spec:synthetic.<path>``, so a test that changes a value keeps
its source entry and a test that adds a value gets one.
"""

from merlin.contracts.hardware import facts as hardware_facts


def synthetic(facts: dict) -> dict:
    """A ``merlin.hardware_facts`` document for ``facts`` (a mapping with a ``target``)."""
    values = {key: value for key, value in facts.items() if key != "target"}
    sources = {}

    def walk(value, path):
        if isinstance(value, dict):
            for key, item in value.items():
                walk(item, (*path, key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, (*path, index))
        elif type(value) is int:
            sources["/".join(map(str, ("facts", *path)))] = "spec:synthetic." + ".".join(map(str, path))

    walk(values, ())
    return hardware_facts.document(facts["target"], values, sources)


def dma_mover(max_row_bytes: int, size_multiple: int = 1, address_multiple: int = 1) -> dict:
    """The transfer facts of a mover with the same limits in both directions."""
    limit = {"max_row_bytes": max_row_bytes, "size_multiple": size_multiple, "address_multiple": address_multiple}
    return {"load": limit, "store": dict(limit)}


def dma_bounds(max_row_bytes: int, direction: str = "load"):
    """Transfer bounds of a synthetic ``dma`` mover, resolved from facts as a design's are."""
    from merlin.compiler.target.common.transfers import resolve_transfer_bounds

    facts = synthetic({"target": "neutral", "transfers": {"dma": dma_mover(max_row_bytes)}})
    return resolve_transfer_bounds(facts, "dma", direction)


# ---- invented machines -------------------------------------------------------------------------------
# A pass that claims to serve any target is tested on machines nobody built. The real designs share
# habits (a size unit equal to the address unit, limits that are powers of two) that hide bugs.


def invented_movement(rng):
    """A random data mover: independent size, address and local-row units, and maybe a few channels."""
    from merlin.compiler.target.common.movement.rows import Movement
    from merlin.compiler.target.common.transfers import TransferBounds

    def bounds(direction):
        size = rng.choice((1, 2, 3, 4, 8, 12))
        return TransferBounds("dma", direction, size * rng.randint(1, 12), size, rng.choice((1, 2, 4, 6, 8)))

    return Movement(bounds("load"), bounds("store"), (rng.choice((1, 2, 4, 8)),), rng.choice((None, 1, 2, 5)))


def invented_unit(rng):
    """A random contraction unit: any tile, any number of live sums, with or without chaining and seeding."""
    from merlin.compiler.target.common.contraction.accumulate import Accumulator

    tile = tuple(rng.randint(1, 5) for _ in range(3))
    return Accumulator("unit", tile, rng.choice((1, 2, 3, 7)), rng.random() < 0.8, rng.random() < 0.5)
