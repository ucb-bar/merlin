"""Schedule families for a systolic array fed by row-addressed stores.

Requires: systolic, scratchpad, accumulator, explicit_dma.

The block edge, operand rows, bank rows and accumulator rows come from
``merlin.compiler.schedule.geometry_from_machine``; a design without a square
array edge or an addressable accumulator store is refused.

Its arithmetic is signed modular integer accumulation, so :func:`refusal` also refuses a
design whose contractions declare no integer operand and accumulator formats.
"""


def refusal(design):
    """Why this family cannot schedule ``design``'s contractions beyond its traits, or None."""
    from merlin.compiler.target.systolic.dense.contracts import dense_format_refusal

    return dense_format_refusal(design.numerics, design.software.get("mappings") or {})
