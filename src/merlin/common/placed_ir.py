"""Names and the entry of a placed program, shared by its producer and its consumers."""

PLACEMENT = "merlin.placement"
UNITS = "merlin.units"
REUSE = "merlin.tile_reuse"


def entry_function(module):
    """The one function with a body that is not a placed computation."""
    functions = [op for op in module.ops if op.name == "func.func" and op.body.blocks and PLACEMENT not in op.attributes]
    if len(functions) != 1:
        raise ValueError(f"expected one function with a body, found {len(functions)}")
    return functions[0]
