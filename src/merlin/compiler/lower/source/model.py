# Migrated from merlin-refactored@2451b8134: src/merlin/compiler/lower/source/model.py
"""Source regions shared by the dense source families.

A region names the original SSA operations, inputs and results that one checked
computation replaces. The donor's model preparation and provider link
transaction is not migrated; families here only check SSA ownership.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass

# ---- source_model ------------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceRegion:
    """Internal SSA replacement, not another computation or target IR."""

    compilation: object
    operations: tuple
    inputs: tuple
    shape: tuple[int, ...]
    #: Explicit original SSA results for a checked multi-output composition.
    outputs: tuple = ()


def _region_results(region):
    """Check complete output ownership before constructing a replacement call.

    Computation/effect admission remains the family's checker. This verifies
    only the new plural bridge's SSA membership, placement and observers. The
    legacy singleton route keeps its existing last-operation result convention.
    """
    if type(region.outputs) is not tuple:
        raise ValueError("source results require an immutable ordered SSA tuple")
    if not region.outputs:
        return (region.operations[-1].results[0],)
    operations, outputs = region.operations, region.outputs
    if (
        type(operations) is not tuple
        or not 2 <= len(outputs) <= 128
        or not operations
        or len(set(operations)) != len(operations)
        or len(set(outputs)) != len(outputs)
    ):
        raise ValueError("plural source results require distinct original operations and ordered outputs")
    block = operations[0].parent
    if block is None or any(operation.parent is not block for operation in operations):
        raise ValueError("plural source operations require one current block")
    current = tuple(block.ops)
    positions = {operation: index for index, operation in enumerate(current)}
    first, last = positions[operations[0]], positions[operations[-1]]
    if current[first : last + 1] != operations:
        raise ValueError("plural source composition cannot cross an intervening operation or effect")
    available = tuple(result for operation in operations for result in operation.results)
    if any(output not in available for output in outputs):
        raise ValueError("plural source output is not an original member result")
    from xdsl.ir import Operation

    for value in region.inputs:
        owner = value.owner
        anchor = operations[0]
        while anchor.parent is not None:
            if owner is anchor.parent or (
                isinstance(owner, Operation) and owner.parent is anchor.parent and owner.is_before_in_block(anchor)
            ):
                break
            anchor = anchor.parent_op()
            if anchor is None:
                break
        else:
            anchor = None
        if anchor is None:
            raise ValueError("plural source input does not dominate the complete independent composition")
    for result in available:
        for use in result.uses:
            if use.operation in operations:
                continue
            if result not in outputs:
                raise ValueError("plural source composition omits an observed member result")
            observer = use.operation
            while observer is not None and observer.parent is not block:
                observer = observer.parent_op()
            if observer is None or positions[observer] <= last:
                raise ValueError("plural source replacement does not dominate an original observer")
    return outputs


def _values(value):
    if is_dataclass(value) and not isinstance(value, type):
        return type(value), tuple((f.name, _values(getattr(value, f.name))) for f in fields(value))
    if isinstance(value, (tuple, list)):
        return type(value), tuple(_values(v) for v in value)
    if isinstance(value, dict):
        return type(value), tuple((_values(k), _values(v)) for k, v in value.items())
    return value
