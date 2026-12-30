"""Plan a bounded study from declared mappings, RTL facts, and application captures."""

import json
from collections import Counter, defaultdict
from math import prod
from os.path import relpath
from pathlib import Path

from merlin.api import load_bundle
from merlin.compiler.frontend import ir, prepare
from merlin.compiler.frontend.sections import partition, unique
from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json
from merlin.compiler.schedule.derive import from_design, load_facts
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.contracts.isa.policy import instruction_uses
from merlin.contracts.numerics.arithmetic import bounded_signed_dot, signed_bounds
from merlin.oot.grading.qualify import sites
from merlin.testgen.workload.applications import declared_capture
from merlin.testgen.workload.study_geometry import (
    AXES, dense_probes, fits_probe, landmarks, operand_obligation, rectifier, returns_seed, seeded_probes,
    shape_probes, tile_grid,
)
from merlin.testgen.workload.study_precision import precision_matrix, shape_cohorts
from merlin.testgen.workload.study_report import fx_modules


def _shapes(anchor, tile, scratchpad, accumulator):
    """Cross the transitions in three explicit dense storage models."""
    m, k, n = anchor
    tm, tk, tn = tile

    def pad(extent, step):
        return ((extent + step - 1) // step) * step

    pm, pk, pn = (pad(x, step) for x, step in zip(anchor, tile, strict=True))
    # Full A and B residency, with one or two resident copies of each.
    transitions = []
    for buffers in (1, 2):
        capacity = scratchpad // buffers
        transitions.extend([
            (f"operand:{buffers}:m", 0, (capacity - pk * pn) // pk),
            (f"operand:{buffers}:k", 1, capacity // (pm + pn)),
            (f"operand:{buffers}:n", 2, (capacity - pm * pk) // pk),
        ])
    # accumulator is expressed in logical i32 lanes.
    transitions.extend([("result:m", 0, accumulator // pn), ("result:n", 2, accumulator // pm)])
    transitions.extend((f"tile:{axis}", i, step) for i, (axis, step) in enumerate(zip(AXES, tile, strict=True)))

    for label, index, extent in transitions:
        step = tile[index]
        boundary = extent // step * step
        if boundary < step:
            continue
        for side, value in (("below", boundary - 1), ("at", boundary), ("above", boundary + 1)):
            if value < 1:
                continue
            shape = list(anchor)
            shape[index] = value
            yield tuple(shape), f"{label}:{side}"


def _storage(shape, tile, *, result_bytes=4):
    m, k, n = (((x + step - 1) // step) * step for x, step in zip(shape, tile, strict=True))
    return {"single_operands": k * (m + n), "double_operands": 2 * k * (m + n), "accumulator": result_bytes * m * n}


def dense_sweep(design, report):
    """Vary one axis at a time after selection. The center tile belongs to all three curves."""
    if report["design_sha256"] != design.sha256:
        raise ValueError("a sweep requires the study panel's exact design")
    signatures = virtual_tile_signatures(design)
    cases, omitted = {}, {}
    for contract in report["functional_mapping_contracts"]:
        name = contract["mapping"]
        seeded = seeded_probes(design, name, signatures.get(name))
        if not seeded and "tile_mkn" not in contract:
            continue
        tile = tuple(contract["logical_tile_mkn"] if seeded else contract["tile_mkn"])
        m, k, n = tile
        spec = design.software["mappings"][name]
        rule = design.numerics["reductions"][spec["reduction"]]
        result_bytes = design.numerics["formats"][rule["accumulator"]]["bits"] // 8
        # Both dense exporters store one byte per operand. Keep one output live in a shared store.
        space = design.memory(spec["operand_storage"])["bytes"]
        if spec["operand_storage"] == spec["result_storage"]:
            space -= result_bytes * m * n
        limit = space // ((m + n) * k) * k
        for i, axis in enumerate(AXES):
            extents = set(landmarks(tile[i]))
            if axis == "k" and limit >= k:
                extents.update(1 << bit for bit in range(limit.bit_length() + 1))
                extents.update((limit - 1, limit, limit + 1))
            for extent in sorted(extents - {0}):
                shape = (*tile[:i], extent, *tile[i + 1:])
                grid = tile_grid(shape, tile)
                key = f"{name}:{'x'.join(map(str, shape))}"
                if seeded and not fits_probe(grid, tile):
                    omitted[key] = "too many unrolled tiles or operations"
                    continue
                if not seeded and not bounded_signed_dot(design, name, shape[1]):
                    omitted[key] = "no signed dot-product bound"
                    continue
                row = cases.setdefault(key, {
                    "mapping": name, "shape_mkn": shape, "axes": [], "operand_limit_k": limit,
                    "useful_macs": prod(shape), "padded_macs": prod(grid) * prod(tile),
                    "padded_storage_bytes": _storage(shape, tile, result_bytes=result_bytes),
                    **({"grid_mkn": grid} if seeded else {}),
                })
                row["axes"].append(axis)
    if not cases:
        raise ValueError("no supported dense sweep for this study")
    return {"source_panel_sha256": canonical_sha256(report), "design_sha256": design.sha256, "omitted": omitted,
            "performance_candidates": cases, "performance_cover": {"selected_cases": list(cases)}}


def _seeded_cases(mapping, signature, probes, precision, phases, omitted, *, consumer=None):
    """Keep one representative per grid and logical K, with the sites each window covers."""
    m, n, k = signature.mnk
    tile = m, k, n
    grids = {}

    def offer(shape, label, family):
        grid = tile_grid(shape, tile)
        obligation = f"{mapping}:{label}:witness"
        if not fits_probe(grid, tile):
            key = f"{mapping}:{'x'.join(map(str, shape))}"
            omitted.setdefault(key, set()).add(obligation)
            return None
        case = grids.setdefault((grid, shape[1]), {
            "mapping": mapping, "shape_mkn": shape, "grid_mkn": grid, "family": family, "cost": prod(shape),
            "padded_storage_bytes": _storage(shape, tile, result_bytes=2), "anchors": set(), "covers": set(),
        })
        case["covers"].add(obligation)
        return case

    for label, shape in probes.items():
        offer(shape, label, "shared-projection" if label.startswith("shared_") else "reduction")

    if consumer and (case := offer(tile, f"handoff:{consumer}", "matrix-vector")):
        case["consumer"] = consumer

    # Rank before cropping. These are source-shaped probes, not application tensors.
    sources = defaultdict(lambda: defaultdict(set))
    for row in precision:
        if row["mapping"] == mapping:
            for origin in row["origins"]:
                phase = origin["application"], origin["phase"]
                sources[phase][tuple(row["mkn"])].update(origin["sites"])
    for phase, shapes in sorted(sources.items()):
        # Once a pair of K strips exceeds the store, keep a single output
        # tile and preserve the full reduction, even on a narrow decode.
        for anchor in sorted(shapes, key=lambda s: (-prod(s) * len(shapes[s]), s)):
            rows, depth, cols = anchor
            width = 1 if depth > probes["operand_pressure"][1] - k else 2
            shape = min(rows, width * m), depth, min(cols, width * n)
            case = offer(shape, "window:" + ":".join(phase), "application-window")
            if case is None:
                continue
            case["anchors"].add(anchor)
            sites = case.setdefault("application_sites", [])
            sites.extend({"application": phase[0], "program": phases[phase]["program"],
                          "site": name, "shape_mkn": anchor} for name in sorted(shapes[anchor]))
            count = len(shapes[anchor]) * phases[phase]["invocations"]
            case["application_occurrences"] = case.get("application_occurrences", 0) + count
            break
    yield from grids.values()


def _cover(candidates, obligations):
    """Deterministic cost-weighted greedy cover with an auditable missing set."""
    missing = set(obligations)
    selected = []
    while missing:
        choices = [(key, missing.intersection(row["covers"])) for key, row in candidates.items()]
        choices = [(key, covered) for key, covered in choices if covered]
        if not choices:
            break
        key, covered = min(choices, key=lambda item: (
            -len(item[1]) / candidates[item[0]]["cost"], -len(item[1]), item[0]
        ))
        selected.append(key)
        missing.difference_update(covered)
    counts = Counter(item for key in selected for item in candidates[key]["covers"])
    for key in reversed(selected.copy()):
        labels = candidates[key]["covers"]
        if all(counts[item] > 1 for item in labels):
            selected.remove(key)
            counts.subtract(labels)
    return {"selected": selected, "uncovered": sorted(missing)}


def plan(design, facts_path, bundles, *, commands=None, rtl_config=None, root=None, elements=frozenset()):
    """Derive candidate coverage and shape probes before compiling or timing them."""
    facts_path = Path(facts_path)
    facts_path = facts_path / "facts.json" if facts_path.is_dir() else facts_path
    facts = load_facts(facts_path)
    if isinstance(rtl_config, dict):
        configuration = rtl_config
        rtl_digest = canonical_sha256(configuration)
    else:
        configuration = json.loads(Path(rtl_config).read_text()) if rtl_config else {}
        rtl_digest = sha256_file(rtl_config) if rtl_config else None
    if facts.design != configuration.get("name", design.name) or facts.top != configuration.get("top", facts.top):
        raise ValueError(f"RTL facts do not match the declared extraction identity for {design.name}")
    if not commands and facts.design != design.name:
        raise ValueError("an alternate RTL extraction name requires an ISA binding to the selected spec")
    machine = from_design(design, facts, commands)
    captures, anchor_counts = [], Counter()
    anchor_sources = defaultdict(list)
    root = Path.cwd() if root is None else Path(root).resolve()
    supplied = set()
    for path in bundles:
        bundle = load_bundle(path)
        phase_map = bundle.path.parent / "phase-outputs.json"
        app = declared_capture(design, bundle, phase_outputs=json.loads(phase_map.read_text()) if phase_map.is_file() else None)
        if app["id"] in supplied:
            raise ValueError(f"provide one development capture for {app['id']}")
        supplied.add(app["id"])
        # Explicit extensions apply to authored captures. Standard model2MLIR
        # captures still go through the original, restricted frontend contract.
        authored = elements if bundle.format == "as_authored" else frozenset()
        prepared = prepare(bundle, elements=authored)
        partitions = [partition(ready) for ready in prepared]
        groups = unique(section for part in partitions for section in part.sections)
        phase_rows = []
        for ready, part, phase in zip(prepared, partitions, app["phases"], strict=True):
            weight = app.get("repeats", {}).get(phase, 1)
            program = ready.program
            contractions = sites(ready.module, program.name)
            overloads = program.record.get("original_aten_sites", ())
            signatures = {}
            for call in overloads:
                signature = {field: call.get(field) for field in ("overload", "args", "kwargs", "result")}
                key = canonical_sha256(signature)
                signatures.setdefault(key, {**signature, "sites": []})["sites"].append(call["site"])
            for site in contractions:
                if len(site.shape) == 3:
                    anchor_counts[site.shape] += weight
                    anchor_sources[site.shape].append({
                        "application": app["id"], "program": program.name, "site": site.name,
                    })
            floating = []
            for i, op in enumerate(ir.entry_function(ready.module).body.block.ops):
                if ir.float_contraction(op):
                    floating.append({"operation": i, "operand_types": [str(v.type) for v in op.inputs],
                                     "result_types": [str(v.type) for v in op.results]})
            phase_rows.append({
                "program": program.name, "phase": phase, "invocations": weight,
                "aten_overloads": dict(sorted(Counter(row["overload"] for row in overloads).items())),
                "aten_signatures": signatures,
                "operand_obligations": [row for key, sig in signatures.items() if (row := operand_obligation(key, sig))],
                "contractions": [{"site": site.name, "shape": site.shape, "macs": site.macs} for site in contractions],
                "float_contractions_requiring_precision_admission": floating,
                "boundary_graph": part.boundary_graph(),
                "deployed_fx_modules": fx_modules(program),
            })
        captures.append({"application": app["id"], "bundle": relpath(bundle.path, root),
                         "bundle_sha256": sha256_file(bundle.path / "bundle.json"),
                         "format": bundle.format, "quality": app.get("quality"), "phase_bindings": bundle.bindings,
                         **({"phase_outputs": app["phase_outputs"], "phase_outputs_sha256": sha256_file(phase_map)}
                            if "phase_outputs" in app else {}),
                         "phases": phase_rows, "live_sections": [
                             group.describe() for group in groups if group.sections[0].outputs
                         ]})

    functional = []
    virtual = virtual_tile_signatures(design)
    omitted_shapes = {}
    candidates = {}
    panels = {}
    for name, mapping in design.software["mappings"].items():
        reduction = design.numerics["reductions"][mapping["reduction"]]
        formats = design.numerics["formats"]
        row = {
            "mapping": name, "reduction": mapping["reduction"], "arithmetic": reduction,
            "readouts": design.software.get("readout_bindings", {}).get(name, {}),
            "instructions": sorted(instruction_uses(design, name)),
        }
        outputs = design.numerics.get("readouts", {})
        row["readout_semantics"] = {key: outputs[key] for key in row["readouts"]}
        if mapping["operation"] == "matmul":
            signature = virtual.get(name)
            m, n, k = signature.mnk if signature is not None else mapping["tile"]
            row["logical_tile_mkn"] = [m, k, n]
            row["transposed_weights"] = mapping["transpose_weights"]
        functional.append(row)
        operand, result = (formats[reduction[role]] for role in ("operand", "accumulator"))
        if (mapping["operation"] != "matmul" or operand["kind"] != "signed_integer"
                or operand["bits"] != 8 or result["kind"] != "signed_integer" or result["bits"] != 32):
            continue
        scratch = machine.memory(mapping["operand_storage"])
        acc = machine.memory(mapping["result_storage"])
        if scratch.nbytes is None or acc.nbytes is None:
            raise ValueError(f"{name}: storage capacities are required for boundary generation")
        m, n, k = mapping["tile"]
        tile = (m, k, n)
        row["tile_mkn"] = tile
        row["operand_storage_bytes"] = scratch.nbytes
        row["accumulator_storage_bytes"] = acc.nbytes
        for anchor, occurrences in sorted(anchor_counts.items()):
            boundary_shapes = defaultdict(set)
            boundaries = defaultdict(dict)
            for shape, predicate in _shapes(anchor, tile, scratch.nbytes, acc.nbytes // 4):
                boundary_shapes[shape].add(f"{name}:{predicate}")
                transition, side = predicate.rsplit(":", 1)
                boundaries[transition][side] = shape
            anchor_id = f"{name}:{'x'.join(map(str, anchor))}"
            boundary_shapes[anchor].add(f"{anchor_id}:application")
            local_probes = {}
            for shape, predicate in shape_probes(anchor, tile):
                label = f"{name}:{predicate}:witness"
                boundary_shapes[shape].add(label)
                local_probes[predicate] = shape
            for shape, covered in sorted(boundary_shapes.items()):
                key = f"{name}:{'x'.join(map(str, shape))}"
                if not bounded_signed_dot(design, name, shape[1]):
                    omitted_shapes.setdefault(key, set()).update(covered)
                    continue
                case = candidates.setdefault(key, {"shape_mkn": shape, "mapping": name, "covers": set(),
                                                   "anchors": set(), "cost": prod(shape),
                                                   "padded_storage_bytes": _storage(shape, tile)})
                case["covers"].update(covered)
                case["anchors"].add(anchor)
                if shape == anchor:
                    case["application_occurrences"] = occurrences
                    case["application_sites"] = anchor_sources[anchor]
            if anchor_id in candidates:
                panels[anchor_id] = {"cases": [anchor_id], "covers": {f"{anchor_id}:application"},
                                    "cost": prod(anchor)}
            for predicate, shape in local_probes.items():
                key = f"{name}:{'x'.join(map(str, shape))}"
                if key in candidates:
                    panels[f"{anchor_id}:{predicate}"] = {"cases": [key], "covers": {f"{name}:{predicate}"},
                                                         "cost": prod(shape)}
            for transition, shapes in boundaries.items():
                cases = [f"{name}:{'x'.join(map(str, x))}" for x in shapes.values()]
                if set(shapes) == {"below", "at", "above"} and all(key in candidates for key in cases):
                    panels[f"{anchor_id}:{transition}"] = {
                        "cases": cases, "covers": {f"{name}:{transition}"}, "cost": sum(prod(x) for x in shapes.values()),
                    }
        if bounded_signed_dot(design, name, tile[1]):
            key = f"{name}:{'x'.join(map(str, tile))}"
            label = f"{name}:native_tile:aligned"
            case = candidates.setdefault(key, {"shape_mkn": tile, "mapping": name, "covers": set(),
                                               "anchors": set(), "cost": prod(tile),
                                               "padded_storage_bytes": _storage(tile, tile)})
            case["covers"].add(label)
            panels[key + ":aligned"] = {"cases": [key], "covers": {f"{name}:native_tile"}, "cost": prod(tile)}

        # Keep the same resource probes available with any application capture.
        probes = dense_probes(design, name)
        if probes:
            label = f"{name}:operand_strips"
            for key, shape in probes.items():
                case = candidates.setdefault(key, {"shape_mkn": shape, "mapping": name, "covers": set(),
                                                   "anchors": set(), "cost": prod(shape),
                                                   "padded_storage_bytes": _storage(shape, tile)})
                case["covers"].add(label + ":witness")
            panels[label] = {"cases": list(probes), "covers": {label}, "cost": sum(map(prod, probes.values()))}

    precision = precision_matrix(design, captures, functional, virtual=virtual)
    oversized = {}
    phases = {(app["application"], row["phase"]): row for app in captures for row in app["phases"]}
    for mapping, signature in virtual.items():
        probes = seeded_probes(design, mapping, signature)
        if not probes:
            continue
        consumer = rectifier(design, mapping, signature)
        for row in _seeded_cases(mapping, signature, probes, precision, phases, oversized, consumer=consumer):
            if row.get("consumer") and returns_seed(design, mapping, consumer):
                row["family"] = "matrix-vector-matrix"
                row["cost"] *= 2
                m, k, n = row["shape_mkn"]
                row["padded_storage_bytes"] = _storage((2 * m, k, n), (m, k, n), result_bytes=2)
                row["covers"].add(f"{mapping}:seed:{consumer}:witness")
            key = f"{row['mapping']}:{'x'.join(map(str, row['shape_mkn']))}"
            candidates[key] = row
            panels[key] = {"cases": [key], "covers": {item.rsplit(":", 1)[0] for item in row["covers"]},
                           "cost": row["cost"]}

    # The report is a design-capacity screen. Actual schedule legality and measured
    # crossovers require candidate schedules and matching execution receipts.
    labels = {item for row in candidates.values() for item in row["covers"]}
    labels.update(item for items in omitted_shapes.values() for item in items)
    obligations = {label.rsplit(":", 1)[0] if not label.endswith(":application") else label for label in labels}
    obligations.update(item.rsplit(":", 1)[0] for group in oversized.values() for item in group)
    cover = _cover(panels, obligations)
    cover["selected_cases"] = sorted({case for key in cover["selected"] for case in panels[key]["cases"]})
    dense_mappings = {row["mapping"] for row in candidates.values()}
    precision_shapes = defaultdict(set)
    for row in precision:
        precision_shapes[row["mapping"]].add(tuple(row["mkn"]))
    return {
        "schema": "merlin.study_panel.v1", "target": design.name, "design_sha256": design.sha256,
        "facts_sha256": sha256_file(facts_path), "machine_sha256": machine.digest(),
        "rtl_config_sha256": rtl_digest,
        "machine": machine.to_dict(), "commands_sha256": sha256_file(commands) if commands else None,
        "captures": captures,
        "unprovided_applications": sorted(w["id"] for w in design.application["workloads"] if w["id"] not in supplied),
        "functional_mapping_contracts": functional, "performance_cover": cover,
        "unrealized_performance_mappings": {
            row["mapping"]: {"application_shapes": len(precision_shapes[row["mapping"]]),
                             "reason": "no executable dense schedule roster for this arithmetic"}
            for row in functional if "logical_tile_mkn" in row and row["mapping"] not in dense_mappings
        },
        "application_precision_candidates": precision, "candidate_shape_split": shape_cohorts(captures),
        "excluded_arithmetic_shapes": {key: sorted(items) for key, items in sorted(omitted_shapes.items())},
        **({"over_budget_shapes": {key: sorted(items) for key, items in oversized.items()}} if oversized else {}),
        "performance_obligations": sorted(obligations),
        "performance_panels": {key: {**row, "covers": sorted(row["covers"])} for key, row in sorted(panels.items())},
        "performance_candidates": {key: {**row, "covers": sorted(row["covers"]), "anchors": sorted(row["anchors"])}
                                   for key, row in sorted(candidates.items())},
    }


def configure(parser):
    parser.add_argument("spec", type=Path)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--commands", type=Path)
    parser.add_argument("--rtl-config", type=Path, help="explicit JSON override for the CIRCT declaration in config.py")
    parser.add_argument("--bundle", type=Path, action="append", default=[], help="add workload shapes to synthetic probes")
    parser.add_argument("--element", action="append", default=[], help="additional admitted authored MLIR element type")
    parser.add_argument("--out", type=Path, required=True, help="JSON output for the derived case roster")
    parser.add_argument("--emit-kernels", type=Path, help="fresh output directory for runnable selected dense witnesses")
    parser.add_argument("--emit-performance", type=Path, help="fresh output for qualification timing probes")
    parser.add_argument("--emit-timing-witnesses", type=Path, help="fresh output for small public timing replays")
    parser.add_argument("--image-runner", type=Path, help="pin each checked timing bundle for grade-images")
    parser.add_argument("--check-panel", type=Path, action="append", default=[],
                        help="require these prepared image cases in development without scoring their cycles")
    parser.add_argument("--qualification-check-panel", type=Path, action="append", default=[],
                        help="require these separate, unscored image cases during qualification")
    parser.add_argument("--emit-biased-windows", type=Path, help="fresh output for checked biased convolution probes")
    parser.add_argument("--biased-window-seed", type=int, default=1, help="input seed for biased convolution probes")
    parser.add_argument("--emit-dense-holdout", type=Path, help="fresh directory for dense shapes outside the development roster")
    parser.add_argument("--emit-dense-sweep", type=Path, help="one-axis curves for a frozen compiler, separate from selection")
    parser.add_argument("--emit-operators", type=Path, help="fresh output directory for captured operator option witnesses")
    parser.add_argument("--emit-attention", type=Path, help="fresh output directory for coupled attention shape witnesses")
    parser.add_argument("--emit-quantization", type=Path, help="fresh directory for checked numerical policy probes")
    parser.add_argument("--mxq", type=Path, help="pinned MXQuant source for declared packed numerical mappings")
    parser.add_argument("--calibration-count", type=int, default=4, help="samples per synthetic TorchAO probe")
    parser.add_argument("--oot", type=Path, help="generated target compiler for dispatch catalog publication")
    parser.add_argument("--emit-fusion", type=Path, help="fresh directory for dispatch replay and measurement receipts")
    parser.add_argument("--replay-budget", type=int, default=0, help="candidate dispatch choices to CPU-replay per program")
    parser.add_argument("--discovery-only", action="store_true", help="verify catalog interfaces without CPU replay")
    parser.add_argument("--dispatch-limit", type=int, default=64, help="enumeration limit per dispatch component")
    parser.add_argument("--timing-engine", help="declared RV64 engine for paired dispatch tuning")
    parser.add_argument("--timing-invocation", choices=("first", "warm"),
                        help="measure the first call or the call after one complete warmup")
    parser.add_argument("--timing-runner", type=Path, help="target-provided dispatch measurement executable")
    parser.add_argument("--timing-budget", type=int, default=0, help="paired timing trials per program")
    parser.add_argument("--schedule-results", type=Path, help="checked schedule arms to summarize on the selected engine")
    parser.add_argument("--baseline-schedule", help="compiler schedule against which to report regret")
    parser.add_argument("--report-dir", type=Path, help="export tables of selected shapes, signatures, section edges and PyTorch schemas")
    parser.add_argument("--aten-support", type=Path, help="join an existing operator witness report to the registry table")


def _selected(report):
    return {key: report["performance_candidates"][key] for key in report["performance_cover"]["selected_cases"]}


def _emit_selected(design, report, destination, seed, rows):
    """Export the selected dense probes and cache their checked interfaces."""
    cases = {key: (row["mapping"], tuple(row["shape_mkn"])) for key, row in rows.items()}
    if report["design_sha256"] != design.sha256:
        raise ValueError("dense probes require the study panel's exact design")
    tiled = [key for key, row in rows.items() if "grid_mkn" in row]
    if tiled and len(tiled) != len(rows):
        raise ValueError("signed and seeded tile cases require separate bundles")
    if tiled:
        from merlin.testgen.workload.study_tiles import emit_tiles

        consumers = {key: row["consumer"] for key, row in rows.items() if "consumer" in row}
        receipt = emit_tiles(design, cases, destination, seed=seed, consumers=consumers)
    else:
        receipt = emit_dense_cases(design, cases, destination, seed=seed)
    receipt["study_panel_sha256"] = canonical_sha256(report)
    write_pretty_json(destination / "package.json", receipt)
    return receipt


def emit_kernels(design, report, destination, *, seed=None):
    receipt = _emit_selected(design, report, destination, seed, _selected(report))
    write_dense_panel(design, report, destination)
    return receipt


def write_dense_panel(design, report, destination):
    """Bind the exact selection, application frequency and checked replay bundle."""
    path = destination / "package.json"
    receipt = json.loads(path.read_text())
    selected = report["performance_cover"]["selected_cases"]
    expected = {"perf_" + key.replace(":", "_") for key in selected}
    if (report["design_sha256"] != design.sha256 or receipt["study_panel_sha256"] != canonical_sha256(report)
            or len(receipt["programs"]) != len(expected)
            or {row["name"] for row in receipt["programs"] if row["final_check"]} != expected
            or sha256_file(destination / "bundle/bundle.json") != receipt["bundle_sha256"]):
        raise ValueError("dense receipt does not cover this selection")
    rows = {}
    for key in selected:
        row = report["performance_candidates"][key]
        rows[key] = {"mapping": row["mapping"], "shape_mkn": row["shape_mkn"],
                     "application_sites": row.get("application_sites", []),
                     "application_occurrences": row.get("application_occurrences", 0)}
    write_pretty_json(destination / "panel.json", {
        "schema": "merlin.dense_panel.v1", "target": design.name,
        "design_sha256": design.sha256, "package_sha256": sha256_file(path),
        "selected_cases": selected, "cases": rows,
    })


def validate_dense_cases(design, cases):
    """Check the same arithmetic contract before preview and PyTorch capture."""
    mappings = design.software["mappings"]
    if not cases:
        raise ValueError("no dense probes were selected")
    for key, (mapping, (m, k, n)) in cases.items():
        spec = mappings.get(mapping)
        if spec is None:
            raise ValueError(f"{key}: unknown mapping {mapping!r}")
        if min(m, k, n) < 1 or spec["operation"] != "matmul" or not bounded_signed_dot(design, mapping, k):
            raise ValueError(f"{key}: expected a positive shape and a bounded signed matmul")


def emit_dense_cases(design, cases, destination, *, seed=None):
    """Capture explicit or derived signed integer matmuls through the same frontend."""
    validate_dense_cases(design, cases)

    import numpy as np
    import torch

    from merlin.testgen.support.registry import Witness
    from merlin.testgen.workload.pytorch_corpus import package_cases

    mappings = design.software["mappings"]
    reductions = design.numerics["reductions"]
    formats = design.numerics["formats"]
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    model = Witness(torch.ops.aten._int_mm.default, False, "raw", (None, None))
    captures = []
    for key, (mapping, (m, k, n)) in cases.items():
        name = f"perf_{mapping}_{m}x{k}x{n}"
        folder = destination / "sources" / name
        folder.mkdir(parents=True)
        identity = key if seed is None else [seed, key]
        rng = np.random.default_rng(int(canonical_sha256(identity)[:16], 16))
        operand = formats[reductions[mappings[mapping]["reduction"]]["operand"]]
        low, high = signed_bounds(operand["bits"])
        args = tuple(torch.from_numpy(rng.integers(low, high + 1, size=shape, dtype=np.int8))
                     for shape in ((m, k), (k, n)))
        with torch.no_grad():
            golden = model(*args).numpy()
        torch.export.save(torch.export.export(model, args), folder / "program.pt2")
        captures.append((name, folder, args, [golden]))
    receipt = package_cases(design, destination, captures)
    receipt["probe_seed"] = ("first 64 bits of the SHA-256 of the canonical case ID" if seed is None else
                             {"seed": seed, "derivation": "first 64 bits of SHA-256 of [seed, case ID]"})
    return receipt


def run(args):
    from merlin.contracts import load_design

    if args.check_panel and not (args.image_runner and args.emit_timing_witnesses):
        raise ValueError("--check-panel needs --image-runner and --emit-timing-witnesses")
    if args.qualification_check_panel and not (args.image_runner and args.emit_performance):
        raise ValueError("--qualification-check-panel needs --image-runner and --emit-performance")
    if args.image_runner and not (args.emit_kernels or args.emit_timing_witnesses or args.emit_performance
                                  or args.emit_dense_holdout or args.emit_dense_sweep):
        raise ValueError("--image-runner requires a timing or dense panel")
    if args.emit_fusion and not args.oot:
        raise ValueError("--emit-fusion requires --oot")
    if args.discovery_only and (not args.emit_fusion or args.replay_budget or args.timing_budget):
        raise ValueError("--discovery-only requires --emit-fusion without replay or timing")
    if args.timing_budget < 0:
        raise ValueError("timing budget must be nonnegative")
    if args.timing_invocation and (not args.timing_budget or not args.timing_engine or args.timing_runner):
        raise ValueError("--timing-invocation requires --timing-engine and a positive built-in timing budget")
    if args.timing_budget and not (args.emit_fusion and (args.timing_engine or args.timing_runner)):
        raise ValueError("paired timing requires --emit-fusion and a timing engine or runner")
    if args.schedule_results and not (args.timing_engine and args.baseline_schedule and args.report_dir):
        raise ValueError("schedule results require --timing-engine, --baseline-schedule and --report-dir")
    design = load_design(args.spec)
    rtl = args.rtl_config
    if rtl is None and (args.spec / "config.py").is_file():
        from merlin.tools.circt.configuration import rtl_declaration

        _, rtl = rtl_declaration(design.name, args.spec)
    report = plan(design, args.facts, args.bundle, commands=args.commands,
                  rtl_config=rtl, elements=frozenset(args.element))
    write_pretty_json(args.out, report, mkdir=True)
    print(f"{len(report['performance_cover']['selected_cases'])} selected cases in {args.out}")
    if (args.emit_kernels or args.emit_dense_holdout or args.emit_dense_sweep or args.emit_performance
            or args.emit_timing_witnesses or args.emit_biased_windows):
        import torch

        torch.set_num_threads(1)

    def pin_images(folder, *, check_panels=()):
        if args.image_runner:
            from merlin.oot.grading.image_panel import create_panel

            programs = load_bundle(folder / "bundle").programs
            cases = [(p.name, folder / "lowered" / p.name / "interface.mlir", folder / "bundle", p.name)
                     for p in programs]
            timed = design.software.get("timing", {}).get("register_holds")
            create_panel(args.spec, args.image_runner, cases, folder / "image-panel.json",
                         facts_sha256=report["facts_sha256"] if timed else None, check_panels=check_panels)

    if args.emit_kernels:
        receipt = emit_kernels(design, report, args.emit_kernels)
        pin_images(args.emit_kernels)
        print(f"{len(receipt['programs'])} checked PyTorch dense probes in {args.emit_kernels}")
    for destination, development in ((args.emit_performance, False), (args.emit_timing_witnesses, True)):
        if not destination:
            continue
        from merlin.testgen.workload.study_timing import emit_performance

        timing = emit_performance(design, report, destination, development=development)
        pin_images(destination, check_panels=args.check_panel if development else args.qualification_check_panel)
        print(f"{sum(map(len, timing['families'].values()))} checked PyTorch timing probes in {destination}")
    if args.emit_biased_windows:
        from merlin.testgen.workload.study_timing import emit_biased_windows

        windows = emit_biased_windows(design, report, args.emit_biased_windows, seed=args.biased_window_seed)
        print(f"{len(windows['selected'])} checked biased windows in {args.emit_biased_windows}")
    if args.emit_dense_sweep:
        from merlin.oot.grading.probe import eval_seed

        sweep = dense_sweep(design, report)
        sweep["seed"] = ["sweep", eval_seed(None)]
        receipt = emit_kernels(design, sweep, args.emit_dense_sweep, seed=sweep["seed"])
        pin_images(args.emit_dense_sweep)
        write_pretty_json(args.emit_dense_sweep / "sweep.json", sweep)
        print(f"{len(receipt['programs'])} checked PyTorch sweep probes in {args.emit_dense_sweep}")
    if args.emit_dense_holdout:
        from merlin.testgen.workload.study_precision import dense_holdout

        holdout = dense_holdout(design, report)
        receipt = emit_kernels(design, holdout, args.emit_dense_holdout)
        pin_images(args.emit_dense_holdout)
        write_pretty_json(args.emit_dense_holdout / "holdout.json", holdout)
        print(f"{len(receipt['programs'])} checked PyTorch dense holdout probes in {args.emit_dense_holdout}")
    if args.emit_operators:
        from merlin.testgen.workload.study_operators import emit_operators

        receipt = emit_operators(design, report, args.emit_operators)
        print(f"{len(receipt['cases'])} operator option outcomes in {args.emit_operators}")
    if args.emit_attention:
        from merlin.testgen.workload.study_attention import emit_attention

        attention = emit_attention(design, report, args.emit_attention)
        print(f"{len(attention['cases'])} attention shape outcomes in {args.emit_attention}")
    quantization_bundles = []
    if args.emit_quantization:
        from merlin.testgen.workload.study_quantization import emit_quantization

        quantization = emit_quantization(design, report, args.emit_quantization, calibration_count=args.calibration_count,
                                         repository=args.oot, mxq=args.mxq)
        quantization_bundles = [args.emit_quantization / name / arm["bundle"]
                                for name, row in quantization["mappings"].items() for arm in row.get("arms", ())
                                if arm["status"] == "cpu_iface_checked"]
        quantization_bundles.extend(args.emit_quantization / row["bundle"] for row in quantization["mappings"].values()
                                    if "bundle" in row)
        quantization_bundles.extend(args.emit_quantization / row["torchao"]["bundle"]
                                    for row in quantization["mappings"].values() if "torchao" in row)
    if args.emit_fusion:
        from merlin.compiler.placement.experiment import DispatchRunner
        from merlin.testgen.workload.study_fusion import emit_fusion

        runner = None
        if args.timing_budget:
            runner = (DispatchRunner(args.timing_runner, budget=args.timing_budget) if args.timing_runner else
                      DispatchRunner.rv64(repository=args.oot, engine=args.timing_engine, budget=args.timing_budget,
                                          invocation=args.timing_invocation))
        public = [folder / "bundle" for folder in (args.emit_kernels, args.emit_timing_witnesses) if folder]
        emit_fusion(design, report, args.oot, args.emit_fusion, bundles=quantization_bundles + public,
                    elements=frozenset(args.element), limit=args.dispatch_limit, replay_budget=args.replay_budget,
                    runner=runner, verify_cpu=not args.discovery_only)
    if args.report_dir:
        from merlin.testgen.workload.study_report import write_tables

        support = json.loads(args.aten_support.read_text()) if args.aten_support else None
        write_tables(report, args.report_dir, support=support)
    if args.schedule_results:
        from merlin.testgen.workload.study_precision import choose_schedules

        receipts = json.loads(args.schedule_results.read_text())
        if receipts.get("study_panel_sha256") != canonical_sha256(report):
            raise ValueError("schedule results must identify this exact study panel")
        measured = choose_schedules(receipts["results"], engine=args.timing_engine, baseline=args.baseline_schedule)
        write_pretty_json(args.report_dir / "schedule-selection.json", {
            "receipt_sha256": sha256_file(args.schedule_results), "baseline": args.baseline_schedule,
            "engine": args.timing_engine, "cases": measured,
        })
