"""Relate scoped CPU work to the selected dispatch and its logical output.

Static operation sites are clues for inspection. Only command replay can
establish which instructions actually computed and stored the result.
"""

import json
import math
from pathlib import Path

from merlin.common.digest import sha256_file


def issue_cost(instructions, counters, useful):
    """Custom instructions are a subset of retired instructions, excluding fences."""
    custom = counters.get("cpu.custom")
    if type(custom) is not int or not 0 < custom <= instructions:
        return {}
    other = instructions - custom
    result = {"custom_instructions": custom, "other_instructions": other,
              "other_per_custom": other / custom}
    if type(useful) is int and useful > 0:
        result["other_per_mac"] = other / useful
        result["instructions_per_mac"] = instructions / useful
    for key in ("branch", "bitmanip", "divide", "load", "store"):
        count = counters.get("cpu." + key)
        if type(count) is int and 0 <= count <= other:
            result[key] = count
    return result


def _file(root, name):
    file = root / name
    if not file.is_file() or file.resolve() != file or not file.is_relative_to(root):
        raise ValueError("unbound compilation artifact")
    return file


def _complete_output(block, call):
    """Require a single unbroken value path, modulo static layout changes."""
    from xdsl.dialects import tensor
    from xdsl.dialects.linalg.ops import TransposeOp

    from merlin.compiler.discovery.convolution_window import transpose_source

    if len(call.results) != 1 or block.last_op.name != "func.return" or len(block.last_op.operands) != 1:
        return False
    value = block.last_op.operands[0]
    allowed = {call, block.last_op}
    while value is not call.results[0]:
        op = value.owner
        if isinstance(op, (tensor.ExpandShapeOp, tensor.CollapseShapeOp)) and len(op.operands) == 1:
            source = op.src
        elif isinstance(op, TransposeOp) and len(op.outputs) == 1:
            dest = op.outputs[0].owner
            if not isinstance(dest, tensor.EmptyOp) or dest.operands or len(op.inputs) != 1:
                return False
            allowed.add(dest)
            perm = tuple(op.permutation.get_values())
            source = transpose_source(value, perm)
            if source is None:
                return False
            shape = source.type.get_shape()
            if sorted(perm) != list(range(len(shape))) or tuple(shape[i] for i in perm) != value.type.get_shape():
                return False
        else:
            return False
        before, after = source.type, value.type
        if (before.element_type != after.element_type or any(x <= 0 for x in after.get_shape())
                or math.prod(before.get_shape()) != math.prod(after.get_shape())):
            return False
        allowed.add(op)
        value = source
    return allowed == set(block.ops)


def output_cost(root, instructions, traffic):
    """Count the whole invocation per output element, including any layout work."""
    from merlin.compiler.frontend import ir
    from merlin.compiler.placement import outlined

    path = root / "input.interface.mlir"
    if not path.is_file():
        return {}
    module = ir.parse(_file(root, path.name).read_text())
    entry = ir.entry_function(module)
    if len(entry.body.blocks) != 1:
        return {}
    block = entry.body.block
    dispatches = outlined.dispatches(module)
    if len(dispatches) != 1:
        return {}
    dispatch = dispatches[0]
    call = dispatch.call
    if not _complete_output(block, call):
        return {}
    result = call.results[0].type
    bits = getattr(result.element_type, "bitwidth", None)
    if not bits or bits % 8 or any(d <= 0 for d in result.get_shape()):
        return {}
    count = math.prod(result.get_shape())
    size = count * (bits // 8)
    cost = {"output_elements": count, "output_bytes": size, "instructions_per_output": instructions / count}
    if "device" in traffic:
        cost["write_ratio"] = traffic["device"]["write"] / size
    if dispatch.schedule == "direct_convolution":
        window = dispatch.window().window
        y, x = window.interior
        rows = math.prod(window.output_spatial)
        cost.update(interior_positions=len(y) * len(x), positions_per_image=rows,
                    patch_elements=window.input_shape[0] * rows * math.prod(window.kernel) * window.input_shape[3])
        item_bytes = _bytes(call.operands[0].type.element_type)
        if item_bytes:
            cost["full_window_bytes"] = cost["patch_elements"] * item_bytes
            cost["source_bytes"] = math.prod(window.input_shape) * item_bytes
    return cost


def _bytes(typ):
    from xdsl.dialects.llvm import LLVMArrayType

    elements = 1
    while isinstance(typ, LLVMArrayType):
        elements *= typ.size.data
        typ = typ.type
    bits = getattr(typ, "bitwidth", None)
    return elements * (bits // 8) if bits and not bits % 8 else None


def _clipped_store(store):
    """Follow the value operand. Nearby min/max or a pointer cast is insufficient."""
    value = store.operands[0]
    if getattr(value.owner, "name", "") != "llvm.trunc":
        return False
    frontier = [value.owner.operands[0]]
    for _ in range(2):
        frontier = [arg for v in frontier if getattr(v.owner, "name", "") in ("llvm.intr.smax", "llvm.intr.smin")
                    for arg in v.owner.operands]
    return any(getattr(v.owner, "name", "") == "llvm.load" for v in frontier)


def _written_asm_buffer(pointer):
    """Look for a store and an assembly argument derived from one allocation.

    This is a static use check. It does not establish execution order or the
    direction of a transfer. Stop at unknown aliases and control-flow joins.
    """
    from merlin.compiler.frontend.ir import op_name

    pending = [pointer]
    stored = passed = False
    while pending:
        for use in pending.pop().uses:
            op = use.operation
            name = op_name(op)
            if name in ("llvm.getelementptr", "llvm.bitcast") and use.index == 0:
                pending.extend(op.results)
            elif name == "llvm.store" and use.index == 1:
                stored = True
            elif name == "llvm.inline_asm":
                passed = True
            elif name == "llvm.ptrtoint":
                passed |= any(op_name(u.operation) == "llvm.inline_asm" for u in op.results[0].uses)
            if stored and passed:
                return True
    return False


def inventory(module):
    """Count static sites and known storage, excluding constants and ABI buffers."""
    cost = dict(clipped_store_sites=0, division_sites=0, stack_bytes=0, mutable_global_bytes=0,
                unknown_allocations=0)
    for op in module.walk():
        if op.name == "llvm.store":
            cost["clipped_store_sites"] += _clipped_store(op)
        elif op.name in ("llvm.udiv", "llvm.sdiv", "llvm.urem", "llvm.srem"):
            cost["division_sites"] += 1
        elif op.name == "llvm.mlir.global" and "constant" not in op.properties:
            size = _bytes(op.properties["global_type"])
            if size is None:
                cost["unknown_allocations"] += 1
            else:
                cost["mutable_global_bytes"] += size
        elif op.name == "llvm.alloca":
            size = _bytes(op.properties["elem_type"])
            count = op.operands[0].owner
            value = count.properties.get("value") if getattr(count, "name", "") == "llvm.mlir.constant" else None
            n = getattr(getattr(value, "value", None), "data", None)
            if size is None or type(n) is not int or n < 0:
                cost["unknown_allocations"] += 1
            else:
                cost["stack_bytes"] += n * size
                if n * size > cost.get("largest_asm_buffer_bytes", 0) and _written_asm_buffer(op.results[0]):
                    cost["largest_asm_buffer_bytes"] = n * size
    return cost


def device_sites(root):
    from merlin.compiler.frontend.ir import parse_stage

    if not (root / "dispatch-lowering.json").is_file():
        return {}
    rows = json.loads(_file(root, "dispatch-lowering.json").read_bytes())
    if not rows:
        return {}
    stages = json.loads(_file(root, "compile.json").read_bytes())["stages"]
    if not stages or stages[-1]["level"] != "llvm":
        return {}
    name = Path(stages[-1]["ir"])
    if name.parent != Path("ir"):
        raise ValueError("unexpected device stage")
    path = _file(root, name)
    if {row["device_ir_sha256"] for row in rows} != {sha256_file(path)}:
        raise ValueError("device stage does not match dispatch evidence")
    return inventory(parse_stage(path.read_text()))
