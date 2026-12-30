"""Find workload sites for alternative numerical reference programs before PT2E calibration."""

from merlin.compiler.quantization.dataflow import analyze_graph

from merlin.contracts.numerics.recipes import recipe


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
        raise ValueError("the exported programs are not the phases app.py lists, in the same order")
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
