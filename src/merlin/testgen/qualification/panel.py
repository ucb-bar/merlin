"""Compare stored PyTorch results with source MLIR and check actual pre-OOT placement."""

import json
from collections import Counter, defaultdict
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np

from merlin.common import cache
from merlin.common.digest import (
    canonical_sha256,
    sha256_bytes,
    sha256_file,
    write_pretty_json,
)
from merlin.compiler.frontend import ir, open_bundle, prepare
from merlin.compiler.interface.elementwise import Pointwise, declaration
from merlin.compiler.interface.structured import FloatProduct
from merlin.compiler.interface.tiles import RECIPE, RECIPE_SET, source_tiles
from merlin.compiler.normalize.weights import WeightLayout, bind_layouts
from merlin.compiler.pipeline import lower, write
from merlin.compiler.placement.outlined import dispatches
from merlin.compiler.schedule.program import dispatch_steps
from merlin.contracts.applications import accepted_device_error
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.oot.repository.forms import forms_of
from merlin.oot.repository.hooks import HookRefusal, recipe_of
from merlin.testgen.qualification.admission import Admission, decisions
from merlin.testgen.qualification.covers import enumerate_covers, search_options
from merlin.verification import reference
from merlin.verification.numerical import (
    FloatPolicy,
    compare,
    load_program,
    rewrite_equivalence,
)
from merlin.verification.tile_numerics import evaluate, matrix_product


def _arguments(values):
    """Fingerprint argument tensors independent of the program name and container metadata."""
    return canonical_sha256([[str(v.dtype), list(v.shape), sha256_bytes(v.tobytes())] for v in values])


def _index(bundle):
    index = {}
    for program in bundle.programs:
        if not program.results:
            raise ValueError(f"{program.name} has no observable result")
        values = load_program(bundle.path, program.name, io_only=True).arguments
        index[program.name] = {
            "model_sha256": program.file_sha256("model.mlir"),
            "arguments_sha256": _arguments(values) if values else None,
            "arguments": [{"dtype": str(v.dtype), "shape": list(v.shape)} for v in values],
            "captured_aten": program.record.get("aten_ops", {}),
        }
    return index


def _tile_error(actual, expected, tile):
    """The local error check of ucb-bar/merlin commit 7bd429faba, generalized to rectangular tiles.

    Compare against both local and average energy. Overlap the final tile with its
    predecessor so a short tail cannot dominate the score.
    """
    if not expected.size:
        return 0.0
    columns = (expected.shape or (1,))[-1]
    wanted = expected.astype(np.float64).reshape(-1, columns)
    observed = actual.astype(np.float64).reshape(wanted.shape)
    finite = np.isfinite(wanted) & np.isfinite(observed)
    wanted = np.where(finite, wanted, 0)
    squared = np.square(wanted)
    average = (squared.sum() or 1.0) / squared.size
    height, width = (min(n, limit) for n, limit in zip(wanted.shape, tile, strict=True))

    def energy(values):
        for axis, step in enumerate((height, width)):
            tail = values.shape[axis] % step
            if tail:
                head, _ = np.split(values, [-tail], axis=axis)
                last = np.take(values, range(-step, 0), axis=axis)
                values = np.concatenate((head, last), axis=axis)
        return values.reshape(values.shape[0] // height, height, -1, width).sum(axis=(1, 3))

    delta = np.where(finite, observed, 0) - wanted
    ratio = energy(np.square(delta)) / (energy(squared) + average * height * width)
    return float(np.sqrt(ratio.max()))


def _output(actual, golden, policy, tile=None):
    actual, golden = np.asarray(actual), np.asarray(golden)
    if actual.dtype != golden.dtype or actual.shape != golden.shape:
        return {"words_equal": False, **compare(actual, golden, policy)}
    # The words also show NaN payloads and signed zero.
    words = np.dtype(f"V{golden.itemsize}")
    different = int(np.count_nonzero(actual.view(words) != golden.view(words)))
    distances = compare(actual, golden, policy)
    del distances["ok"]
    if "rel_l2" in distances:
        if tile and different:
            distances["tile"] = list(tile)
            distances["tile_rel_l2"] = _tile_error(actual, golden, tile)
        unusual = ~(np.isfinite(actual) & np.isfinite(golden))
        distances["same_nonfinite"] = bool(np.array_equal(actual[unusual], golden[unusual], equal_nan=True))
    return {**distances, "dtype": str(golden.dtype),
            "different_words": different, "words_equal": different == 0}


def _edges(graph, *, field="unit"):
    """Count direct SSA links in each lexical scope. Adjacent independent steps have no link."""
    steps = graph["steps"]
    for step in steps:
        for child in step.get("branches", ()):
            yield from _edges(child, field=field)
        if "loop" in step:
            yield from _edges(step["loop"], field=field)
        if "loop" in step or "branches" in step:
            continue
        for value in set(step["inputs"]):
            producer = graph["values"][value]["producer"]
            if producer is None:
                continue
            source = steps[producer[0]]
            if "loop" not in source and "branches" not in source:
                yield source.get(field, "host"), step.get(field, "host")


def _chains(graph):
    """Join edges at one middle operation. Exclude conditionals and loop-carried values."""
    steps = graph["steps"]
    for step in steps:
        for child in step.get("branches", ()):
            yield from _chains(child)
        if "loop" in step:
            yield from _chains(step["loop"])
        elif "branches" not in step:
            before = {link[0] for value in step["inputs"] if (link := graph["values"][value]["producer"])}
            after = {index for value in step["outputs"] for index, _ in graph["values"][value]["consumers"]}
            for left in sorted(before):
                for right in sorted(after):
                    path = steps[left], step, steps[right]
                    if all("branches" not in item and "loop" not in item for item in path):
                        yield "->".join(item.get("unit", "host") for item in path)


def _source(single, program, elements, row, design):
    prepared, = prepare(single, elements=elements)
    row["prepared_sha256"] = prepared.prepared_sha256
    data = load_program(single.path, program.name, io_only=True)
    rewrite, outputs = rewrite_equivalence(prepared.received_text, prepared.prepared_text, data.arguments)
    policy = FloatPolicy()
    # Before placement use the smallest declared product extents along each output axis.
    shapes = [sig.mnk[:2] for sig in virtual_tile_signatures(design).values()]
    tile = tuple(map(min, zip(*shapes))) if shapes else None
    checks = [_output(a, b, policy, tile) for a, b in zip(outputs, data.goldens, strict=True)]
    row.update(rewrite=rewrite, outputs=checks, exact=all(c["words_equal"] for c in checks))


def _device_result(design, call, operands):
    """The words that the design computes for a placed float computation, and its tile. None if the body itself has them."""
    name = call.mapping
    if call.is_elementwise:
        computed = call.elementwise(design)
        if not isinstance(computed, Pointwise):
            return None
        declared, arithmetic = declaration(design, name)
        words = [np.uint16(computed.immediate_bits) if index is None else operands[index].view(np.uint16)
                 for index in computed.operands]
        lanes = [np.broadcast_to(value, computed.shape).reshape(-1, 1) for value in words]
        result = evaluate(design.numerics, arithmetic | {"operations": [computed.operation]}, lanes, lanes[0].shape)
        return result, (declared["max_rows"], declared["columns"])
    if call.is_move or call.is_tile or call.is_region or not isinstance(product := call.projections()[0], FloatProduct):
        return None
    left, right = (np.ascontiguousarray(operands[index]).view(np.uint8) for index in product.operands)
    if product.transposed:
        right = right.swapaxes(-1, -2)
    pairs = zip(*(value.reshape(-1, *value.shape[-2:]) for value in (left, right)), strict=True)
    return np.stack([matrix_product(design, name, *pair) for pair in pairs]), design.software["mappings"][name]["tile"][:2]


def device_outputs(design, module, arguments):
    """The outputs of a placed program with the arithmetic of the device, and whether that differs from what a body says."""
    placed, rounded = {call.call: call for call in dispatches(module)}, []

    def compute(op, _index, results, env):
        call = placed.get(op)
        if found := call and _device_result(design, call, [env[id(value)] for value in op.operands]):
            rounded.append(call)
            return [found[0].astype("<u2").view(results[0].dtype).reshape(results[0].shape)]

    return reference.evaluate(module, arguments, substitute=compute), bool(rounded)


def _device_arithmetic(design, result, data, dialects):
    """Compute every placed float computation as the device does it, and compare that with the operations of the program on the
    same operands. The numbers come from the spec, not from a simulator. A mapping without a limit in app.py has to be exact."""
    module = reference.parse(result.text, dialects=dialects)
    placed = {call.call: call for call in dispatches(module)}
    rows = []

    def compute(op, _index, results, env):
        call = placed.get(op)
        found = call and _device_result(design, call, [env[id(value)] for value in op.operands])
        if not found:
            return
        (words, tile), wanted, limit = found, results[0], accepted_device_error(design, call.mapping)
        error = _output(words.astype("<u2").view(wanted.dtype).reshape(wanted.shape), wanted, FloatPolicy(), tile)
        rows.append({"mapping": call.mapping, "sites": list(call.sites), "maximum": limit, **error,
                     "ok": error["same_nonfinite"] and error.get("tile_rel_l2", 0.0) <= limit})

    layouts = map(WeightLayout.from_record, result.record["normalized"]["weight_layouts"])
    reference.evaluate(module, bind_layouts(list(layouts), data.arguments), substitute=compute)
    return rows


def _only(product, design, admits):
    """Admit no product but the ones of this mapping, so placement cannot choose another unit for it."""
    others = design.software["mappings"].keys() - {product}
    return lambda region: region["mapping"] not in others and (
        region.get("kind") != "region" if admits is None else admits(region))


def _check(bundle, program, design, elements, folder, row, recipe, backend, covers, product):
    single = replace(bundle, programs=(program,))
    if recipe is None:
        _source(single, program, elements, row, design)
    # Even a numerical disagreement needs a placement diagnosis. It never earns coverage.
    options = backend.options(row) if backend else {}
    options.update(elements=elements, keep_stages=True, check_level="final",
                   outlined=backend is None or backend.compiler.outlined_dispatches)
    if product is not None:
        options["supports_region"] = _only(product, design, options.get("supports_region"))
    if covers:
        options = search_options(options)
    result, = lower(single, [design], **options)
    forms = forms_of(result.text)
    row["dispatches"] = forms
    row["forms"] = dict(Counter(form["form"] for form in forms))
    if backend:
        backend.check(forms)
    if recipe is not None:
        words = result.record["check"]["final"].get("cpu_golden_bit_exact")
        if not words or len(words) != len(program.results):
            raise ValueError("bound program lacks a reference check for every output")
        row.update(exact=all(words), outputs=[{"words_equal": ok} for ok in words])
    if device_arithmetic := _device_arithmetic(
            design, result, load_program(bundle.path, program.name, io_only=True), bundle.dialects):
        row["device_arithmetic"] = device_arithmetic
    result.record["bundle"] = None  # The report binds the manifest, independent of the local path.
    write([result], folder, options.get("plan"))
    if result.program_schedule is None:
        # Only tile forms carry a verified mapping in the inline interface.
        if any("mapping" not in form for form in forms):
            raise ValueError("inline dispatch lacks an emitted mapping identity")
        placements = Counter(form["mapping"] for form in forms)
        row.update(chains=None, residency_requests=None, dependencies=None)
    else:
        schedule = result.program_schedule.record()
        write_pretty_json(folder / program.name / "schedule.json", schedule)
        placements = Counter(step["mapping"] for step in dispatch_steps(schedule))
        if flow := design.software.get("dataflow"):
            from merlin.contracts.dataflow import handoffs

            row["candidate_handoffs"] = [
                {"mappings": [left, right], "engines": pair}
                for left, right in _edges(schedule, field="mapping")
                for pair in handoffs(flow, {left}, {right})
            ]
        row.update(chains=dict(Counter(_chains(schedule))), residency_requests=schedule["residency_requests"],
                   dependencies=dict(Counter(f"{a}->{b}" for a, b in _edges(schedule))))
    if covers and row["exact"] and row.get("rewrite", {"ok": True})["ok"] and result.record["check"]["final"]["ok"]:
        row["covers"] = enumerate_covers(single, design, options, result, backend, covers, folder)
    sites = result.placement["sites"]
    row.update(
        interface_sha256=result.record["interface"]["sha256"],
        interface_check=result.record["check"]["final"],
        candidates=sorted({alt["mapping"] for site in sites for alt in site["alternatives"]
                           if alt["unit"] == design.name}),
        placements=dict(placements),
        host_reasons=sorted({site["why"] for site in sites if site["placed"] == "host"}),
    )


def _passes(row, tolerance):
    if "refusal" in row or not row["interface_check"]["ok"] or not row.get("rewrite", {"ok": True})["ok"]:
        return False
    if not all(error["ok"] for error in row.get("device_arithmetic", ())):
        return False
    return all(c["words_equal"] or (tolerance > 0 and c.get("rel_l2", 1) <= tolerance
               and c.get("tile_rel_l2", 0) <= tolerance
               and c["cosine"] >= 1 - tolerance**2 / 2 and c["same_nonfinite"]) for c in row["outputs"])


def _build(out, bundle, design, elements, recipe, backend, covers, product):
    rows = _index(bundle)
    for i, program in enumerate(bundle.programs):
        row = rows[program.name]
        row.update(directory=f"cases/{i}")
        try:
            _check(bundle, program, design, elements, out / row["directory"], row, recipe, backend, covers, product)
        except (ValueError, reference.ReferenceError, NotImplementedError) as error:
            row["refusal"] = f"{type(error).__name__}: {error}"
    write_pretty_json(out / "programs.json", rows)


def qualify(design, bundle_path, out, *, against=(), elements=(), tolerance=0.0, repository=None, requests=None,
            required_forms=None, required_schedules=None, covers=0, product=None):
    """Check independent as-authored cases and expose reuse across benchmark splits.

    With ``product``, only this matmul mapping takes the products of the programs.
    """
    if required_schedules and (not requests or not required_schedules.keys() <= requests.keys()):
        raise ValueError("expected a placement request for every required schedule")
    if required_forms and (not requests or not required_forms.keys() <= requests.keys()):
        raise ValueError("expected a placement request for every required dispatch form")
    if covers < 0:
        raise ValueError("expected a nonnegative cover budget")
    if not 0 <= tolerance < 1:
        raise ValueError("expected a relative tolerance in [0, 1)")
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    bundle = open_bundle(bundle_path)
    if bundle.format not in ("as_authored", "fp32") or bundle.bindings or bundle.feedback_bindings:
        raise ValueError("expected independent as_authored or fp32 programs")
    recipe = recipe_of(bundle.path) if bundle.manifest.get("quantization") else None
    if recipe is not None and recipe["recipe"]["schema"] not in (RECIPE, RECIPE_SET):
        raise ValueError("expected a bound tile recipe")
    for program in bundle.programs:
        if not program.name or program.name in (".", "..") or Path(program.name).name != program.name:
            raise ValueError("expected local program names")
    try:
        backend = Admission.read(Path(repository), design, recipe) if repository is not None else None
    except HookRefusal as error:
        out.mkdir(parents=True)
        write_pretty_json(out / "admission-refusal.json", {
            "design_sha256": design.sha256, "bundle_sha256": sha256_file(bundle.path / "bundle.json"),
            "problems": error.problems, "device_execution": "unmeasured",
        })
        raise
    if recipe is not None:
        if requests is not None:
            raise ValueError("bound requests are determined by the source tile contracts")
        requests = {}
        for program in bundle.programs:
            module = ir.parse(program.mlir_path.read_text(), dialects=bundle.dialects)
            requests[program.name] = [attrs["mapping"] for _, _, attrs in
                                      source_tiles(module, [design], recipe["recipe"])]
            if not requests[program.name]:
                raise ValueError(f"{program.name} has no source tiles for the bound recipe")
    elements = frozenset(elements)
    identity = {
        "design": design.name, "design_sha256": design.sha256,
        "bundle_sha256": sha256_file(bundle.path / "bundle.json"),
        "spec_sources": design.source_hashes,
        "merlin": cache.tree_digest(Path(__file__).resolve().parents[2],
                                    ignore=lambda path, names: {"__pycache__"}),
        "packages": {name: version(name) for name in ("numpy", "xdsl", "ml_dtypes")},
        "elements": sorted(elements), "covers": covers, "admission": backend.identity if backend else None,
        **({"product": product} if product is not None else {}),
    }
    entry = cache.memo("tests", "pre-oot", identity,
                       lambda folder: _build(folder, bundle, design, elements, recipe, backend, covers, product))
    cache.materialize(entry, out)
    rows = json.loads((out / "programs.json").read_text())
    previous = defaultdict(list)
    for path in against:
        other = open_bundle(path)
        digest = sha256_file(other.path / "bundle.json")
        for name, item in _index(other).items():
            if item["arguments_sha256"]:
                previous[item["arguments_sha256"]].append({"bundle": digest, "name": name,
                                                          "model_sha256": item["model_sha256"]})
    overlap = {name: previous[r["arguments_sha256"]] for name, r in rows.items()
               if r["arguments_sha256"] in previous}
    checked = {name: r for name, r in rows.items() if _passes(r, tolerance)}
    placements = Counter()
    for row in checked.values():
        placements.update(row["placements"])
    report = {
        "schema": "merlin.pre_oot_tests.v1", "inputs": identity, "cache_key": entry.name,
        "tolerance": tolerance, "checked_programs": sorted(checked),
        "programs": len(rows), "refused": sum("refusal" in r for r in rows.values()),
        "exact_outputs": sum(r.get("exact", False) for r in rows.values()),
        "checked": len(checked), "checked_with_dispatch": sum(bool(r["placements"]) for r in checked.values()),
        "checked_placements": dict(placements),
        "without_checked_dispatch": sorted(name for name, row in rows.items()
                                           if name not in checked or not row["placements"]),
        "repeated_arguments": overlap, "device_execution": "unmeasured",
    }
    if requests is not None:
        outcomes = decisions(rows, checked, requests, design=design, out=out, backend=backend,
                             bound=recipe is not None, required_forms=required_forms, required_schedules=required_schedules)
        report["mapping_decisions"] = outcomes
        report["unplaced_requests"] = [[name, mapping] for name, by_mapping in outcomes.items()
                                       for mapping, decision in by_mapping.items() if not decision["placed"]]
    write_pretty_json(out / "report.json", report)
    return report
