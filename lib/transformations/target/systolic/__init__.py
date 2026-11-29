"""Schedule families for a systolic array fed by row-addressed stores.

Requires: systolic, scratchpad, accumulator, explicit_dma.

The block edge, operand rows, bank rows and accumulator rows come from
``merlin.compiler.schedule.geometry_from_machine``; a design without a square
array edge or an addressable accumulator store is refused.
"""
