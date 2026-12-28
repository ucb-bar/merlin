"""Select precision probes and held-out obligations from declared mappings and source graphs."""

from collections import defaultdict
from math import prod

from merlin.common.digest import canonical_sha256
from merlin.contracts.numerics.arithmetic import bounded_signed_dot
from merlin.contracts.numerics.formats import mapping_formats
from merlin.contracts.numerics.recipes import recipe
from merlin.testgen.workload.study_geometry import (
    AXES, attention_batch_cases, attention_candidates, contraction_shape_cases, convolution_candidates, fits_probe,
    physical_shape_cases, tile_grid,
)


def precision_matrix(design, captures, geometry, *, virtual):
    """Keep logical shapes and physical mapping contracts separate until quantization."""
    formats = {name: mapping_formats(design, name) for name in design.software["mappings"]}
    products = defaultdict(list)
    for app in captures:
        for phase in app["phases"]:
            calls = phase["aten_signatures"]
            for row in phase["operand_obligations"]:
                call = calls[row["signature"]]
                for product in row["products"]:
                    if min(product["mkn"]) < 1:
                        continue
                    key = (product["kind"], tuple(product["mkn"]))
                    products[key].append({"application": app["application"], "phase": phase["phase"],
                                          "signature": row["signature"], "sites": call["sites"],
                                          "products": product})
            for chain in phase["deployed_fx_modules"].get("attention_chains", ()):
                if min(chain["mkn"]) > 0:
                    key = (chain["kind"], tuple(chain["mkn"]))
                    products[key].append({"application": app["application"], "phase": phase["phase"],
                                          "sites": chain["sites"], "products": chain})
    rows = []
    for mapping in geometry:
        name = mapping["mapping"]
        tile = mapping.get("logical_tile_mkn")
        if tile is None:
            continue
        numeric = formats[name]
        for (kind, shape), origins in sorted(products.items()):
            options = {canonical_sha256(origin["products"]["options"]): origin["products"]["options"]
                       for origin in origins if kind == "convolution"}
            attention = {canonical_sha256(origin["products"]): origin["products"]
                         for origin in origins if kind == "qk"}
            rows.append({
                "mapping": name, "family": kind, "mkn": shape, "origins": origins,
                "probe_domain": "precision_and_schedule_admission_required",
                **({"convolution_shape_cases": [case for conv in options.values() for case in convolution_candidates(conv, tile)]}
                   if options else {}),
                **({"attention_shape_cases": [case for qk in attention.values() for case in attention_candidates(qk, tile)],
                    "attention_batch_cases": [case for qk in attention.values() for case in attention_batch_cases(qk)]}
                   if attention else {}),
            })
        # A target can export a physical tile without any compatible logical application capture.
        representative = min((shape for _, shape in products), default=tuple(tile), key=lambda shape: (prod(shape), shape))
        probes = contraction_shape_cases(representative, tile)
        if name in virtual:
            probes = list(physical_shape_cases(probes, virtual[name]))
        mapping["logical_probes"] = {"anchor": representative, "shapes": probes}
        mapping["numerical_formats"] = numeric
    return rows


def integer_recipe_pairs(design, mapping, capture_count):
    """Vary one explicit factor from the full-width established PT2E baseline."""
    formats = mapping_formats(design, mapping)
    accepted = set(formats["static_int8_adapter"]["formats"])
    if not accepted:
        return {}
    full = next(grid for grid in formats["integer_grids"] if grid["full_port_width"])
    if full["format"] not in accepted:
        return {}
    observers = formats["static_int8_adapter"]["activation_observers"]
    widths = formats["static_int8_adapter"]["weight_scale_columns"]
    defaults = {"observer": observers[0], "quant_format": full["format"], "weight_scale_columns": widths[0]}
    arms = [defaults]
    arms.extend(defaults | {"observer": other} for other in observers[1:])
    arms.extend(defaults | {"weight_scale_columns": width} for width in widths[1:])
    # The extreme supported widths exercise a changed range in each operand independently.
    grids = [row for row in formats["integer_grids"] if row["format"] in accepted]
    for role, other in (("weight_bits", "activation_bits"), ("activation_bits", "weight_bits")):
        varying = [row for row in grids if row[other] == full[other]]
        edge = min(varying, key=lambda row: row[role])
        arms.append(defaults | {"quant_format": edge["format"]})
    output = {}
    for options in arms:
        body = recipe(design, mapping, calibration_count=capture_count, **options)
        output[body["recipe_sha256"]] = {"recipe": body, "parameters": options}
    return output


def choose_schedules(results, *, engine, baseline):
    """Compare checked whole calls within one fidelity, retaining refusals and ties."""
    rows = []
    for case in results:
        times = {}
        for name, arm in case["arms"].items():
            for run in arm.get("runs", ()):
                cycles = run.get("timed_cycles")
                if run["engine"] == engine and run["passed"] and type(cycles) is int and cycles > 0:
                    times[name] = cycles
        incumbent = times.get(baseline)
        best = min(times.values()) if times else None
        winners = sorted(name for name, cycles in times.items() if cycles == best)
        rows.append({"case": case["name"], "mkn": case["shape_mkn"], "engine": engine, "exact_cycles": times,
                     "best_checked": winners, "paired": incumbent is not None and len(times) > 1,
                     "baseline_regret": (incumbent / best - 1) if incumbent is not None and best else None,
                     "unchecked_arms": sorted(set(case["arms"]) - times.keys())})
    return rows


def shape_cohorts(captures):
    """Nominate application shapes for later holdout selection.

    The study catalog is visible development evidence. A frozen run must keep
    these geometries out of all tuning inputs or use a fresh cohort instead.
    """
    grouped = defaultdict(lambda: defaultdict(set))
    for app in captures:
        for phase in app["phases"]:
            for row in phase["operand_obligations"]:
                for product in row["products"]:
                    grouped[product["kind"]][tuple(product["mkn"])].add(row["signature"])
    result = {}
    for family, by_shape in sorted(grouped.items()):
        ordered = sorted(by_shape, key=lambda shape: canonical_sha256([family, shape]))
        split = 1 if len(ordered) > 1 else 0

        rows = [{"mkn": shape, "signatures": sorted(by_shape[shape])} for shape in ordered]
        result[family] = {"development": rows[split:], "holdout_candidates": rows[:split]}
    return result


def dense_holdout(design, report):
    """Derive fresh shapes on both sides of tile boundaries, outside the full visible roster."""
    visible = {tuple(row["shape_mkn"]) for row in report["performance_candidates"].values()}
    picked = set()
    cases = {}
    for contract in report["functional_mapping_contracts"]:
        mapping = contract["mapping"]
        grids = {tuple(row["grid_mkn"]) for row in report["performance_candidates"].values()
                 if row["mapping"] == mapping and "grid_mkn" in row}
        if grids:
            # New K grids, not simply different padding of a public case.
            m, k, n = contract["logical_tile_mkn"]
            for offset in (-1, 1):
                for boundary in range(2, len(grids) + 4):
                    shape = (m, boundary * k + offset, n)
                    grid = tile_grid(shape, (m, k, n))
                    if grid in grids or not fits_probe(grid, (m, k, n)):
                        continue
                    key = f"{mapping}:{'x'.join(map(str, shape))}"
                    cases[key] = {"mapping": mapping, "shape_mkn": shape, "grid_mkn": grid,
                                  "axis": "k", "boundary": boundary * k, "offset": offset}
                    grids.add(grid)
                    break
            continue
        if "tile_mkn" not in contract:
            continue
        tile = tuple(contract["tile_mkn"])
        anchors = {tuple(row["shape_mkn"]) for row in report["performance_candidates"].values()
                   if row["mapping"] == mapping and row.get("application_occurrences")}
        # Prefer compact anchors. Try larger application shapes if those are already visible.
        anchors = sorted(anchors | {tile}, key=lambda shape: (prod(shape), shape))
        for i, (axis, step) in enumerate(zip(AXES, tile, strict=True)):
            for direction in (-1, 1):
                for anchor in anchors:
                    center = max(3 * step, (anchor[i] + step - 1) // step * step)
                    shape = (*anchor[:i], center + direction, *anchor[i + 1:])
                    if shape[i] < 1 or shape in visible or shape in picked:
                        continue
                    if not bounded_signed_dot(design, mapping, shape[1]):
                        continue
                    key = f"{mapping}:{'x'.join(map(str, shape))}"
                    picked.add(shape)
                    cases[key] = {"mapping": mapping, "shape_mkn": shape, "anchor": anchor,
                                  "axis": axis, "boundary": center, "offset": direction}
                    break
    return {"schema": "merlin.dense_shape_holdout.v1", "source_panel_sha256": canonical_sha256(report),
            "design_sha256": design.sha256, "performance_candidates": cases,
            "performance_cover": {"selected_cases": list(cases)}}
