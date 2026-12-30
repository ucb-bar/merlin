"""Specialize finite integer recurrences in LLVM dialect without changing command order.

Only replace an integer value when its complete sequence is constant or
the iteration number. The iteration number needs one shift when the
induction starts at zero and advances by a fixed power of two. Refuse
unknown values, wraparound, signed truncation and divisibility assumptions.
"""

from xdsl.dialects import llvm
from xdsl.dialects.builtin import IntegerAttr, IntegerType

from merlin.compiler.frontend.ir import op_name, parse_stage, print_generic


def _literal(value):
    if isinstance(value.owner, llvm.ConstantOp):
        attr = value.owner.value
        if isinstance(attr, IntegerAttr):
            return attr.value.data
    return None


def _bounded(value, number):
    """Use the intersection of signed and unsigned nonnegative ranges."""
    if not isinstance(value.type, IntegerType) or not 1 <= value.type.width.data <= 64:
        return False
    bits = value.type.width.data
    return 0 <= number < (2 if bits == 1 else 1 << (bits - 1))


def _evaluate(op, args):
    name = op_name(op)
    if name in ("llvm.freeze", "llvm.trunc", "llvm.sext", "llvm.zext") and len(args) == 1:
        if name == "llvm.sext" and op.operands[0].type.width.data == 1:
            return None
        return args[0]
    if name == "llvm.select":
        return args[1] if args[0] else args[2]
    if len(args) != 2 or op.operands[0].type.width.data == 1:
        return None
    x, y = args
    if name == "llvm.icmp":
        pred = llvm.ICmpPredicateFlag.from_int(op.predicate.value.data)
        comparisons = {"eq": x == y, "ne": x != y, "slt": x < y,
                       "sgt": x > y, "sle": x <= y, "sge": x >= y}
        return int(comparisons[pred]) if pred in comparisons else None
    if name == "llvm.add":
        return x + y
    if name == "llvm.sub":
        return x - y
    if name == "llvm.mul":
        return x * y
    if name == "llvm.shl" and y < op.operands[0].type.width.data:
        return x << y
    if name in ("llvm.sdiv", "llvm.udiv") and y and not (x % y and ("isExact" in op.properties or "exact" in op.attributes)):
        return x // y
    if name in ("llvm.srem", "llvm.urem") and y:
        return x % y
    return None


def _recurrence(branch):
    block = branch.parent
    if (branch.then_block is not block or branch.else_block is block or len(block.args) != 1
            or len(branch.then_arguments) != 1):
        return None
    entries = [pred.last_op for pred in block.predecessors() if pred is not block]
    if len(entries) != 1 or not isinstance(entries[0], llvm.BrOp) or len(entries[0].operands) != 1:
        return None
    iv = block.args[0]
    if _literal(entries[0].operands[0]) != 0 or not _bounded(iv, 2):
        return None
    update = branch.then_arguments[0]
    if not isinstance(update.owner, llvm.AddOp) or iv not in update.owner.operands:
        return None
    condition = branch.cond.owner
    if not isinstance(condition, llvm.ICmpOp) or condition.operands[0] != update:
        return None
    if llvm.ICmpPredicateFlag.from_int(condition.predicate.value.data) != "slt":
        return None
    bound = _literal(condition.operands[1])
    if bound is None or bound <= 0 or not _bounded(iv, bound):
        return None
    return iv, update, bound


def _sequences(branch, *, budget=65536):
    """Follow the actual back edge using only a closed, side-effect-free slice."""
    loop = _recurrence(branch)
    if loop is None:
        return None
    iv, update, bound = loop
    body = [op for op in branch.parent.ops if len(op.results) == 1 and isinstance(op.results[0].type, IntegerType)]
    if not body:
        return None
    histories = {}
    current = 0
    for iteration in range(budget // len(body)):
        known = {iv: current}
        for op in body:
            if len(op.operands) > 3 or op.regions or op.successors:
                continue
            args = [known.get(arg, _literal(arg)) for arg in op.operands]
            if any(x is None or not _bounded(arg, x) for arg, x in zip(op.operands, args, strict=True)):
                continue
            value = op.results[0]
            result = _evaluate(op, args)
            if result is not None and _bounded(value, result):
                known[value] = result
                histories.setdefault(value, []).append(result)
        if update not in known or known[update] <= current:
            return None
        current = known[update]
        if current >= bound:
            trips = iteration + 1
            steps = histories[update]
            step = steps[0]
            if (trips < 2 or current != bound or step & (step - 1)
                    or any(k != i * step for i, k in enumerate(steps, 1))):
                return None
            return iv, step, {v: values for v, values in histories.items() if len(values) == trips}
    return None


def _simplify(branch):
    result = _sequences(branch)
    if result is None:
        return 0
    iv, step, sequences = result
    block = branch.parent
    replacements = []
    for value, series in reversed(list(sequences.items())):
        if not value.uses:
            continue
        if min(series) == max(series) and value.type.width.data > 1:
            replacement = llvm.ConstantOp(IntegerAttr(series[0], value.type), value.type)
        elif (value.type == iv.type and all(x == i for i, x in enumerate(series))
              and not isinstance(value.owner, llvm.LShrOp)):
            bits = llvm.ConstantOp(IntegerAttr(step.bit_length() - 1, iv.type), iv.type)
            block.insert_op_before(bits, value.owner)
            replacement = llvm.LShrOp(iv, bits.results[0])
        else:
            continue
        block.insert_op_before(replacement, value.owner)
        value.replace_all_uses_with(replacement.results[0])
        replacements.append(replacement)
    if replacements:
        for value in reversed(sequences):
            if not value.uses:
                block.erase_op(value.owner)
        for op in replacements:
            if not op.results[0].uses:
                block.erase_op(op)
    return len(replacements)


def specialize(text, design, unchanged=None):
    """Fold regular scalar loop arithmetic, retaining the original control flow."""
    module = parse_stage(text)
    branches = [op for op in module.walk() if isinstance(op, llvm.CondBrOp)]
    if not sum(_simplify(op) for op in branches):
        if unchanged is not None:
            unchanged["module"] = "no proved constant or ordinal in a regular counted loop"
        return text
    return print_generic(module) + "\n"


def check(before, after, design):
    """Accept only the canonical specialization or a structurally identical no-op."""
    # Compare the complete canonical serialization. A block-local SSA comparison
    # cannot bind a back edge to a forward-declared successor in a second module.
    if before == after:
        return {"changed": False}
    expected = specialize(before, design)
    if after != expected:
        raise ValueError("unexpected change outside the proved loop specialization")
    return {"changed": True}
