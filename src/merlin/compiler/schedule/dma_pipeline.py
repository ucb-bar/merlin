"""Overlap independent tagged transfers in a bounded native SCF body."""

from collections import Counter

from xdsl.dialects import scf

from merlin.compiler.frontend.ir import op_name
from merlin.compiler.schedule.dma import _INDEX_OPS, _dma_operands, _space, verify


def _overlaps(left, right):
    return left is not None and right is not None and left.overlaps(right)


def _effects(accesses):
    """Preserve every memory access and the order of conflicting instances."""
    counters = Counter()
    rows = []
    for access in accesses:
        rows.append((access, counters[access]))
        counters[access] += 1
    conflicts = set()
    for earlier, left in enumerate(rows):
        for right in rows[earlier + 1:]:
            (left_read, left_write, _), _ = left
            (right_read, right_write, _), _ = right
            if (_overlaps(left_write, right_read) or _overlaps(left_read, right_write)
                    or _overlaps(left_write, right_write)):
                conflicts.add((left, right))
    return counters, conflicts


def _promote_next_read(loop, caller_buffers, alternative):
    block = loop.body.block
    # Match the direct scheduling sites. Verification includes effects
    # in nested loops between them.
    effects = [op for op in block.ops if op_name(op) in ("memref.dma_start", "memref.dma_wait")]
    if len(effects) % 2 or any(
        op_name(op) != ("memref.dma_wait" if index % 2 else "memref.dma_start")
        for index, op in enumerate(effects)
    ):
        return False
    reads = []
    for start, wait in zip(effects[::2], effects[1::2], strict=True):
        (src, _), (dst, _), _, _ = _dma_operands(start)
        if src in caller_buffers and dst not in caller_buffers:
            reads.append((start, wait, _space(src), _space(dst)))

    # Hoist only pure definitions needed to issue the next load. The original
    # waits stay in order, with the matching wait for that load.
    for earlier, later in zip(reads, reads[1:]):
        _, anchor, source_space, local_space = earlier
        trial, _, next_source, next_local = later
        if (source_space, local_space) != (next_source, next_local):
            continue
        definitions = {trial}
        pending = list(trial.operands)
        while pending:
            op = pending.pop().owner
            if getattr(op, "parent", None) is block and op not in definitions and not op.is_before_in_block(anchor):
                if not isinstance(op, _INDEX_OPS):
                    break
                definitions.add(op)
                pending.extend(op.operands)
        else:
            if alternative:
                alternative -= 1
                continue
            for op in tuple(block.ops):
                if op in definitions:
                    block.detach_op(op)
                    block.insert_op_before(op, anchor)
            return True
    return False


def overlap_transfers(module, *, external_buffers_disjoint, max_operations, max_candidates=16):
    """Check alternatives in lexical order and keep the first valid overlap."""
    if type(max_candidates) is not int or not 1 <= max_candidates <= 64:
        raise ValueError("DMA overlap requires a candidate budget in [1, 64]")
    options = dict(external_buffers_disjoint=external_buffers_disjoint, max_operations=max_operations,
                   record_accesses=True)
    original = verify(module, **options)
    if not original["transfers"] or len(original["accesses"]) > 256:
        return module, {"status": "unchanged", "reason": "expected 1 to 256 bounded memory effects"}
    effects = _effects(original["accesses"])
    refusals = []
    for index, operation in enumerate(module.body.block.first_op.body.block.ops):
        if not isinstance(operation, scf.ForOp):
            continue
        for alternative in range(max_candidates - len(refusals)):
            trial = module.clone()
            entry = trial.body.block.first_op
            loop = tuple(entry.body.block.ops)[index]
            if not _promote_next_read(loop, set(entry.args), alternative):
                break
            try:
                proof = verify(trial, **options)
            except ValueError as error:
                refusals.append(str(error))
                continue
            if effects != _effects(proof["accesses"]):
                refusals.append("transfer payload or dependency order changed")
            elif proof["peak_pending"] <= original["peak_pending"]:
                refusals.append("no additional overlap")
            else:
                return trial, {"status": "applied", "source_sha256": original["generic_mlir_sha256"],
                               "original_peak_pending": original["peak_pending"],
                               "candidates_checked": len(refusals) + 1, "refusals": refusals}
    reason = refusals[0] if refusals else "no serialized loop with two private DMA loads"
    return module, {"status": "unchanged", "reason": reason, "candidates_checked": len(refusals),
                    "candidate_budget_exhausted": len(refusals) == max_candidates}
