"""Find workload sites for alternative numerical reference programs before PT2E calibration."""

import math
import operator

from merlin.common.digest import sha256_text
from merlin.contracts.numerics.arithmetic import bounded_signed_dot
from merlin.contracts.numerics.readout import recipe


def _op(node):
    return str(node.target) if getattr(node, "op", None) == "call_function" else ""


def _float_shape(node):
    value = getattr(node, "meta", {}).get("val")
    if not getattr(value, "is_floating_point", lambda: False)():
        return ()
    return (
        tuple(value.shape) if all(type(d) is int and d > 0 for d in value.shape) else ()
    )


def _single_reader(node):
    return next(iter(node.users)) if len(node.users) == 1 else None


def _conv_output(node, constants):
    """Recognize a foldable inference batch norm's value result and optional ReLU."""
    nxt = _single_reader(node)
    if (
        _op(nxt) == "aten._native_batch_norm_legit_no_training.default"
        and nxt.args[0] is node
    ):
        if any(arg not in constants for arg in nxt.all_input_nodes if arg is not node):
            return None
        extract = _single_reader(nxt)
        if not extract or extract.target != operator.getitem or extract.args[1] != 0:
            return None
        node = extract
    nxt = _single_reader(node)
    return nxt if _op(nxt) == "aten.relu.default" else node


def analyze_graph(design, mapping, program, base):
    graph = program.graph
    signature = program.graph_signature
    immutable = set(signature.inputs_to_parameters) | set(
        signature.inputs_to_lifted_tensor_constants
    )
    immutable.update(
        k
        for k, v in signature.inputs_to_buffers.items()
        if v not in signature.buffers_to_mutate.values()
    )
    constants = {
        n for n in graph.nodes if n.op == "placeholder" and n.name in immutable
    }
    contractions = set()
    for node in graph.nodes:
        kind = _op(node)
        if (
            kind not in ("aten.conv2d.default", "aten.linear.default")
            or node.args[1] not in constants
        ):
            continue
        weight = _float_shape(node.args[1])
        activation = _float_shape(node.args[0])
        if not activation or len(weight) != (4 if kind == "aten.conv2d.default" else 2):
            continue
        if kind == "aten.conv2d.default" and (
            len(activation) != 4 or weight[1] != activation[1]
        ):
            continue
        if kind == "aten.linear.default" and weight[1] != activation[-1]:
            continue
        if bounded_signed_dot(design, mapping, math.prod(weight[1:])):
            contractions.add(node)
    sites = {
        "shared_grid_add": [],
        "integer_global_mean": [],
        "narrow_before_max_pool": [],
    }
    report = {
        "graph_sha256": sha256_text(str(graph)),
        "sites": sites,
        "contraction_exits": {},
    }
    if not base.get("epilogue", {}).get("exits", {}).get("requant"):
        return report
    # Resolve residual-to-residual edges from consumers back to producers.
    # A wide graph output or an unknown reader breaks shared-grid closure.
    closed = set()
    means = set()

    def grid_reader(user, value):
        if user in closed:
            return value in user.args[:2]
        return (user in means or user in contractions) and user.args[0] is value

    for node in reversed(list(graph.nodes)):
        op = _op(node)
        if op == "aten.add.Tensor":
            lhs, rhs = node.args[:2]
            shape = _float_shape(lhs)
            if (
                shape
                and shape == _float_shape(rhs) == _float_shape(node)
                and node.kwargs.get("alpha", 1) == 1
                and lhs.meta["val"].dtype == rhs.meta["val"].dtype
                and bounded_signed_dot(design, mapping, 2)
            ):
                # A new shared scale makes integer addition possible. Keep externally
                # observed wide values intact; closure is checked again at annotation.
                out = _single_reader(node)
                last = out if _op(out) == "aten.relu.default" else node
                if last.users and all(grid_reader(u, last) for u in last.users):
                    closed.add(node)
                    sites["shared_grid_add"].append(
                        {
                            "site": node.name,
                            "shape": list(shape),
                            "relu": last is not node,
                        }
                    )
        elif op == "aten.adaptive_avg_pool2d.default":
            shape = _float_shape(node.args[0])
            if len(shape) == 4 and tuple(node.args[1]) == (1, 1):
                window = math.prod(shape[-2:])
                if bounded_signed_dot(design, mapping, window):
                    means.add(node)
                    sites["integer_global_mean"].append(
                        {
                            "site": node.name,
                            "shape": list(shape),
                            "window_elements": window,
                            "weight_elements": window,
                            "macs": math.prod(shape),
                        }
                    )
        elif node in contractions:
            last = _conv_output(node, constants)
            pool = _single_reader(last) if last is not None else None
            if _op(pool) != "aten.max_pool2d.default" or pool.args[0] is not last:
                continue
            padding = (
                pool.args[3]
                if len(pool.args) > 3
                else pool.kwargs.get("padding", (0, 0))
            )
            # Framework max pooling pads with -infinity. Zero is equivalent on a
            # ReLU output. All other padded cases need a separate numerical proof.
            if any(padding) and _op(last) != "aten.relu.default":
                continue
            if (
                not _float_shape(pool)
                or not pool.users
                or not all(grid_reader(u, pool) for u in pool.users)
            ):
                continue
            sites["narrow_before_max_pool"].append(
                {
                    "producer": node.name,
                    "operator": op.split(".")[1],
                    "pool": pool.name,
                    "padding": list(padding),
                    "nonnegative_input": _op(last) == "aten.relu.default",
                }
            )
    for rows in sites.values():
        rows.reverse()
    pooled = {r["producer"] for r in sites["narrow_before_max_pool"]}
    for node in graph.nodes:
        if node not in contractions:
            continue
        last = _conv_output(node, constants)
        if node.name in pooled or (
            last is not None
            and last.users
            and all(grid_reader(u, last) for u in last.users)
        ):
            report["contraction_exits"][node.name] = "requant"
        else:
            report["contraction_exits"][node.name] = "accumulator"
    return report


def infer_policy(design, mapping, workload, settings, *, calibration_count=None):
    from m2m.export import export_module, is_exported_program
    from m2m.workload import load_workload

    app = next(
        (w for w in design.application["workloads"] if w["id"] == workload), None
    )
    if app and not app.get("capture"):
        raise ValueError("selected application has no capture binding")
    source = load_workload(app["capture"] if app else workload, settings)
    base = recipe(
        design,
        mapping,
        workload=workload if app else None,
        calibration_count=calibration_count,
    )
    programs = {}
    for phase in source.build(seed=source.seed):
        source_graph = (
            phase.module
            if is_exported_program(phase.module)
            else export_module(phase.module, phase.inputs)
        )
        exported = source_graph.run_decompositions({})
        programs[phase.name] = analyze_graph(design, mapping, exported, base)
    if app and list(programs) != [
        app.get("capture_phases", {}).get(p, p) for p in app["phases"]
    ]:
        raise ValueError("exported program roster differs from app.py")
    kinds = {
        key: [row for p in programs.values() for row in p["sites"][key]]
        for key in ("shared_grid_add", "integer_global_mean", "narrow_before_max_pool")
    }
    # Each extension changes a quantized reference and can be independently left off.
    extensions = {}
    if kinds["shared_grid_add"]:
        extensions["operand_sum_grid"] = {"schema": "shared_grid_operand_sum_v1"}
    if means := kinds["integer_global_mean"]:
        extensions["integer_mean"] = {
            "schema": "integer_mean_contraction_v1",
            **{
                "max_" + key: max(m[key] for m in means)
                for key in ("window_elements", "weight_elements", "macs")
            },
        }
    if pools := kinds["narrow_before_max_pool"]:
        extensions["output_quantization"] = {
            "schema": "contraction_output_quantization_v1",
            "operators": sorted({p["operator"] for p in pools}),
            # A shared-grid residual owns its input scales. Introducing a second
            # independent observed grid on that edge would change its arithmetic.
            "reader_policy": "non_add_compute"
            if kinds["shared_grid_add"]
            else "compute",
        }
    families = list(base["families"])
    if "operand_sum_grid" in extensions:
        families.append("operand_sum")
    if "integer_mean" in extensions:
        families.append("window_mean")
    return {
        "schema": "merlin.quantization_dataflow",
        "design_sha256": design.sha256,
        "workload": workload,
        "settings": settings,
        "workload_seed": source.seed,
        "programs": programs,
        "base_recipe": base,
        "candidate_families": families,
        "candidate_extensions": extensions,
        "status": "candidate_requiring_calibration_and_frontend_realization",
    }


def compare_reference(report, reference):
    """Compare just the named arithmetic fields. All other reference fields remain visible."""
    base = report["base_recipe"]
    checks = {}
    for key in ("activation", "weight", "accumulator_dtype", "bias_domain"):
        checks[key] = base[key] == reference.get(key)
    checks["families"] = set(report["candidate_families"]) == set(
        reference.get("families", ())
    )
    epilogue = reference.get("epilogue", {})
    for key in ("activation", "bias", "convert", "scale", "requant", "exits"):
        checks["epilogue." + key] = (
            key in epilogue and base.get("epilogue", {}).get(key) == epilogue[key]
        )
    extensions = report["candidate_extensions"]
    checks["operand_sum_grid"] = extensions.get("operand_sum_grid") == reference.get(
        "operand_sum_grid"
    )
    checks["epilogue.output_quantization"] = extensions.get(
        "output_quantization"
    ) == epilogue.get("output_quantization")
    pools = any(
        p["sites"]["narrow_before_max_pool"] for p in report["programs"].values()
    )
    if pools or "pool" in epilogue:
        checks["epilogue.pool.max"] = pools and epilogue.get("pool", {}).get(
            "reductions"
        ) == ["max"]
    checks["epilogue.order"] = epilogue.get("order") == base.get("epilogue", {}).get(
        "order", []
    ) + (["pool"] if pools else [])
    mean, archive = extensions.get("integer_mean"), reference.get("integer_mean")
    checks["integer_mean.budgets_cover_candidate"] = (
        mean == archive
        if not mean or not archive
        else (
            mean["schema"] == archive.get("schema")
            and all(
                type(archive.get(k)) is int and archive[k] >= mean[k]
                for k in mean
                if k.startswith("max_")
            )
        )
    )
    checks["calibration_count"] = base["framework_capture_policy"][
        "calibration_count"
    ] == reference.get("framework_capture_policy", {}).get("calibration_count")
    return {
        "checks": checks,
        "all_checked_fields_agree": all(checks.values()),
        "reference_integer_mean": archive,
        "reference_top_level_fields": sorted(reference),
        "scope": "selected arithmetic and workload policy fields; excludes calibration values, full recipe identity and execution",
    }


def compare_realization(report, reference, capture):
    """Independently compare one inferred phase with the archived PT2E rewrite counters."""
    from collections import Counter

    from merlin.common.digest import canonical_sha256

    digest = canonical_sha256(
        {k: v for k, v in reference.items() if k not in ("why", "recipe_sha256")}
    )
    stats = capture["quantization_stats"]
    if not all(
        value == digest
        for value in (
            reference.get("recipe_sha256"),
            capture.get("recipe_sha256"),
            stats.get("recipe_sha256"),
        )
    ):
        raise ValueError("capture and historical recipe identities do not agree")
    if len(report["programs"]) != 1:
        raise ValueError("one archived capture record requires one workload phase")
    (program,) = report["programs"].values()
    inferred = {
        "contraction_exits": dict(Counter(program["contraction_exits"].values())),
        "shared_grid_adds": len(program["sites"]["shared_grid_add"]),
        "integer_means": sorted(
            (s["window_elements"], s["weight_elements"], s["macs"])
            for s in program["sites"]["integer_global_mean"]
        ),
    }
    realized = {
        "contraction_exits": {
            k: v for k, v in stats["integer_epilogue"]["by_exit"].items() if v
        },
        "shared_grid_adds": stats["shared_grid_operand_sums"]["rewritten"],
        "integer_means": sorted(
            (s["window_elements"], s["weight_bytes"], s["macs"])
            for s in stats["integer_mean"]["sites"]
            if s["status"] == "rewritten"
        ),
    }
    return {
        "reference_recipe_sha256": digest,
        "inferred": inferred,
        "archived": realized,
        "counts_and_shapes_agree": inferred == realized,
        "historical_calibration_samples": stats["calibration_samples"],
    }
