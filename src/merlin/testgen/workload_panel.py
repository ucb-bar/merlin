"""Extract a bounded floating-point product from the live operands of a captured phase."""

from collections import Counter
from hashlib import sha256

import numpy as np

from merlin.api import load_bundle
from merlin.common.digest import sha256_file
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import prepare_program
from merlin.verification.numerical import load_program
from merlin.verification.reference import evaluate_op


def _product(op):
    if (op.name != "linalg.matmul" or len(op.inputs) != 2 or len(op.outputs) != 1
            or any(ir.element_type(v.type) != "f32" for v in op.operands)
            or not ir.is_zero_splat(op.outputs[0])):
        return False
    maps = op.properties.get("indexing_maps")
    if maps is not None and [str(m.data) for m in maps] != [
            "(d0, d1, d2) -> (d0, d2)", "(d0, d1, d2) -> (d2, d1)", "(d0, d1, d2) -> (d0, d1)"]:
        return False
    block = op.body.block
    if [step.name for step in block.ops] != ["arith.mulf", "arith.addf", "linalg.yield"]:
        return False
    mul, add, end = block.ops
    return (tuple(mul.operands) == tuple(block.args[:2])
            and tuple(add.operands) == (mul.result, block.args[2])
            and tuple(end.operands) == (add.result,))


def _dependencies(value, block):
    """Retain top-level producers and their function arguments, including region captures."""
    ops, arguments, pending = set(), set(), [value]
    while pending:
        current = pending.pop()
        if current.owner is block:
            arguments.add(current.index)
            continue
        op = current.owner
        if op in ops or op.parent is not block:
            continue
        ops.add(op)
        pending.extend(v for step in op.walk() for v in step.operands
                       if v.owner is block or getattr(v.owner, "parent", None) is block)
    return ops, arguments


def panel_from_program(bundle, program, tile_mnk, *, full_reduction=False):
    """Select the first eligible zero-initialized rank-two matmul in source order.

    Evaluate only the producers of the two operands. For W @ X, return X.T and
    W.T in activation/weight order. Full reductions retain both complete source
    arrays for observer calibration and check the selected, unmodified parent op.
    """
    tm, tn, tk = tile_mnk
    if min(tm, tn, tk) <= 0 or bundle.format != "fp32":
        raise ValueError("expected a positive tile and an FP32 workload capture")
    block = ir.entry_function(program.module).body.block
    record = program.program
    for index, op in enumerate(block.ops):
        if not _product(op):
            continue
        dependencies = [_dependencies(operand, block) for operand in op.inputs]
        kinds = [{record.arguments[i].kind for i in args} for _, args in dependencies]
        weights = [i for i, kind in enumerate(kinds) if "parameter" in kind and "input" not in kind]
        if len(weights) != 1 or "input" not in kinds[1 - weights[0]]:
            continue
        (m, k), (_, n) = (operand.type.get_shape() for operand in op.inputs)
        transpose = weights[0] == 0
        pm, pn = (tn, tm) if transpose else (tm, tn)
        if m >= pm and n >= pn and k >= tk:
            break
    else:
        raise ValueError("no full input tile for a canonical FP32 product of a live input and stored weight")

    data = load_program(bundle.path, program.name, io_only=True)
    needed = dependencies[0][0] | dependencies[1][0]
    env = {id(arg): value for arg, value in zip(block.args, data.arguments, strict=True)}
    if full_reduction:
        init_ops, _ = _dependencies(op.outputs[0], block)
        needed |= init_ops
    for producer in block.ops:
        if producer in needed:
            env.update((id(result), value) for result, value in
                       zip(producer.results, evaluate_op(producer, env), strict=True))
    a, b = (env[id(v)] for v in op.inputs)
    selected_k = k if full_reduction else tk
    left, right = (a, b) if full_reduction else (a[:pm, :tk], b[:tk, :pn])
    if transpose:
        left, right = right.T, left.T
    arrays = tuple(np.ascontiguousarray(v) for v in (left, right))
    if not all(v.dtype == np.float32 and np.isfinite(v).all() for v in arrays):
        raise ValueError("captured FP32 panel contains nonfinite or unexpected values")
    source = {
        "workload": bundle.workload, "program": program.name, "mapping_tile_mnk": list(tile_mnk),
        "capture_frontend": bundle.manifest.get("m2m"), "workload_source": bundle.manifest["workload"],
        "bundle_sha256": sha256_file(bundle.path / "bundle.json"), "source_files": record.record["files"],
        "prepared_sha256": program.prepared_sha256, "operation_index": index,
        "parent_mkn": [m, k, n], "parent_window_mkn": [[0, pm], [0, selected_k], [0, pn]],
        "parent_result_transposed": transpose, "complete_reduction": selected_k == k,
        "provenance": {key: op.attributes[key].data for key in
                       ("prov.aten", "prov.region_id", "prov.fqn", "prov.module") if key in op.attributes},
        "evaluated_producers": dict(sorted(Counter(producer.name for producer in needed).items())),
        "parent_operand_arguments": [[record.record["arguments"][i] for i in sorted(args)]
                                     for _, args in dependencies],
    }
    if full_reduction:
        # Check the live unmodified parent matmul, including its captured accumulator.
        full, = evaluate_op(op, env)
        observed = full[:pm, :pn].T if transpose else full[:pm, :pn]
        x, w = arrays[0][:tm].astype(np.float64), arrays[1][:, :tn].astype(np.float64)
        exact = x @ w
        # Each original f32 term can incur one product and one addition rounding.
        bound = 2 * k * 2**-24
        if bound >= 1 or not np.isfinite(observed).all():
            raise ValueError("source matrix product exceeds the finite FP32 forward-error check")
        allowed = (bound / (1 - bound)) * (np.abs(x) @ np.abs(w)) + 2 * k * 2**-149
        error = np.abs(exact - observed)
        if np.any(error > allowed):
            raise ValueError("source product output differs from independently accumulated live operands")
        source["model2mlir_parent_check"] = {
            "checked_output_elements": int(observed.size),
            "source_f32_sha256": sha256(observed.astype("<f4", copy=False).tobytes()).hexdigest(),
            "comparison": "FP64 dot with FP32 forward-error bound for the complete source reduction",
            "max_abs_error": float(np.max(error)), "max_abs_bound": float(np.max(allowed)),
        }
        source["observer_operand_shapes"] = [list(v.shape) for v in arrays]
    return *arrays, source


def workload_panel(design, bundle_path, phase, mapping, *, full_reduction=False):
    """Bind a declared application phase and hardware tile to a checked model2MLIR capture."""
    bundle = load_bundle(bundle_path)
    apps = [w for w in design.application.get("workloads", ()) if w.get("capture") == bundle.workload]
    if len(apps) != 1 or phase not in apps[0]["phases"]:
        raise ValueError(f"phase {phase!r} is not bound to capture {bundle.workload!r} by app.py")
    app = apps[0]
    phases = {p: app.get("capture_phases", {}).get(p, p) for p in app["phases"]}
    if list(phases.values()) != [p.name for p in bundle.programs]:
        raise ValueError("bundle programs differ from phases bound by app.py")
    binding = design.software["mappings"][mapping]
    if binding["operation"] != "matmul":
        raise ValueError("the selected mapping must be a matrix product")
    program = prepare_program(bundle.program(phases[phase]), bundle.format)
    lhs, rhs, source = panel_from_program(bundle, program, binding["tile"], full_reduction=full_reduction)
    return lhs, rhs, dict(source, phase=phase, mapping=mapping, design_sha256=design.sha256)
