"""Derive executable PyTorch obligations for supported design semantics and search the ATen registry."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import tempfile
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
from xdsl.utils.exceptions import VerifyException

from merlin.common.digest import sha256_file
from merlin.compiler.discovery.space import analyze_dispatch
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import ALLOWED_ELEMENTS, FrontendProgram, tensor_values
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts.numerics.arithmetic import bounded_signed_dot, signed_bounds
from merlin.contracts.numerics.readout import (
    SCALED,
    equivalent_round_clamp_orders,
    evaluate,
)
from merlin.verification import reference
from merlin.verification.design_reference import matmul
from merlin.verification.design_reference import region as region_reference
from merlin.testgen.support.programs import share_programs, write_programs
from merlin.testgen.support.search import (
    DIFFERENT, FLOAT_FORMS, LIMIT_ELEMENTS, classify_region, eager, exact as _exact, fresh_draws, isolated, large_witnesses,
    limit_witnesses, probe_dtypes, probe_types, program, rounded, search,
)

STAGES = [
    "unsupported_tag", "unfillable", "meta_refused", "result_not_dense", "worker_lost", "eager_refused",
    "nonfinite_result", "result_type", "export_refused", "frontend_opaque", "frontend_refused", "discovery_refused", "region_refused",
    "mlir_execution_refused", "mlir_numerical_mismatch", "reference_numerical_mismatch",
]
CHAIN_TRIES = 8
WINDOW_PRODUCTS = 1 << 18  # The design's equations run one product at a time. PyTorch gives a larger window's results.
PORTABLE_MATH = {f"math.{name}" for name in ("absf", "absi", "ceil", "copysign", "ctlz", "floor", "fma", "round", "roundeven",
                                             "sqrt", "trunc")}  # Every correct library returns the same bits.


def _write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def _inputs(shape, batched, form):
    m, k, n = shape
    rng = np.random.default_rng(42)
    prefix = (2,) if batched else ()

    def draw(rows, cols):
        return rng.integers(-9, 10, size=(*prefix, rows, cols), dtype=np.int8)

    lhs, rhs = draw(m, k), draw(k, n)
    # Guarantee half ties of both signs and saturated outputs on the tail witness.
    lhs[..., :2, :] = 0
    lhs[..., 0, 0] = 1
    if m > 1:
        lhs[..., 1, 0] = 4
    values = [1, 3, -1, -3, 100, -100]
    rhs[..., 0, : min(n, len(values))] = values[:n]
    if form == "independent":
        return [lhs, rhs, draw(m, k), draw(k, n)]
    if form == "shared_rhs":
        return [lhs, rhs, draw(m, k)]
    if form == "shared_lhs":
        return [lhs, rhs, draw(k, n)]
    if form in ("bias", "bias_scaled"):
        return [lhs, rhs, np.arange(n, dtype=np.int32)]
    return [lhs, rhs]


def _expected(design, mapping, exit_name, form, args):
    def dot(a, b):
        if a.ndim == 3:
            return np.stack([dot(x, y) for x, y in zip(a, b, strict=True)])
        return np.asarray(
            matmul(design, mapping, a.tolist(), b.tolist()), dtype=np.int32
        )

    lhs, rhs, *extra = args
    raw = dot(lhs, rhs)
    if form == "raw":
        return [raw]
    if form == "bias":
        return [raw + extra[0]]
    if form == "independent":
        return [raw, dot(*extra)]
    if form == "shared_rhs":
        return [raw, dot(extra[0], rhs)]
    if form == "shared_lhs":
        return [raw, dot(lhs, extra[0])]
    if form == "floor":
        return [np.floor(raw.astype(np.float32) * 0.5).clip(-128, 127).astype(np.int8)]
    acc = np.maximum(raw, 0) if form == "relu_scaled" else raw + extra[0] if form == "bias_scaled" else raw
    narrow = [evaluate(design, exit_name, int(x), scale=0.5) for x in acc.flat]
    result = np.array(narrow, dtype=np.int8).reshape(acc.shape)
    return [raw, result] if form == "live_raw" else [result]


def _probe(root, design, mapping, op, widened, shape, batched, form, exit_name, index):
    import torch

    from merlin.testgen.support.registry import Witness

    row = {
        "overload": str(op),
        "widened": widened,
        "shape_mkn": shape,
        "batched": batched,
        "form": form,
        "mapping": mapping,
        "exit": exit_name,
        "device_execution": "unverified",
    }
    arrays = _inputs(shape, batched, form)
    args = tuple(torch.from_numpy(a.copy()) for a in arrays)
    output_format = design.numerics["readouts"][exit_name]["output"]
    output_bits = design.numerics["formats"][output_format]["bits"]
    model = Witness(op, widened, form, signed_bounds(output_bits))
    return capture_operator(root, design, row, model, args, arrays, index,
                    expected=lambda: _expected(design, mapping, exit_name, form, arrays))


def capture_operator(root, design, row, model, args, arrays, index, *, expected=None, float_policy=None, backend=None):
    import torch
    from m2m.api import convert

    from merlin.verification.numerical import compare

    def agrees(actual, wanted):
        if row.get("source") in {"mixed_product", "mixed_window"}:
            return _exact(actual, wanted) and all(
                a.tobytes() == b.tobytes() for a, b in zip(actual, wanted, strict=True)
            )
        if float_policy is None:
            return _exact(actual, wanted)
        return len(actual) == len(wanted) and all(compare(a, b, float_policy)["ok"]
                                                  for a, b in zip(actual, wanted, strict=True))

    mapping = row.get("mapping")
    stage = "eager"
    try:
        outputs, golden_source = eager(model, args)
        wanted = expected() if expected is not None else outputs
        if expected is not None:
            if not agrees(outputs, wanted):
                return dict(row, status="different_numerics")
            row["eager_exact"] = _exact(outputs, wanted)
        row["golden_source"] = "design_reference" if expected is not None else golden_source
        stage = "export"
        exported = torch.export.export(model, args)
        if golden_source == "pytorch_eager":
            with torch.no_grad():
                replayed = exported.module()(*args)
            replayed = replayed if isinstance(replayed, tuple) else (replayed,)
            values = [v.detach().numpy() for v in replayed]
            if not agrees(values, wanted):
                return dict(row, status="export_numerical_mismatch")
            row["export_exact"] = _exact(values, wanted)
        converted = convert(exported, args)
        converted.module.verify()
        row["sites"] = converted.original_aten_sites
        if "window" in row or "patches" in row:
            # Dispatch sites name model2MLIR regions, not the Python or FX operation.
            sources = {s["site"] for s in row["sites"] if s["overload"] == row["overload"]}
            row["source_regions"] = sorted({
                region.data for inst in converted.module.walk()
                if (region := inst.attributes.get("prov.region_id")) is not None
                and any(site.data in sources for site in inst.attributes.get("prov.original_sites", ()))
            })
        if converted.opaque_calls:
            return dict(row, status="opaque", opaque=converted.opaque_calls)
        stage = "mlir_execution"
        observed = reference.evaluate(converted.module, arrays)
        if not agrees(observed, wanted):
            return dict(row, status="mlir_numerical_mismatch")
        row["mlir_exact"] = _exact(observed, wanted)
        if float_policy is not None:
            row["mlir_comparison"] = [compare(a, b, float_policy) for a, b in zip(observed, wanted, strict=True)]
        stage = "discovery"
        space = analyze_dispatch(design, converted.mlir_text, converted.original_aten_sites)
        report = space["candidates"]
        interface = None
        refusal = None
        if row.get("source") == "region":
            stage = "region"
            regions, row["region"] = classify_region(design, converted.module)
            if regions is not None and not _exact(region_reference(design, regions, arrays), wanted):
                return dict(row, status="reference_numerical_mismatch")
        if row.get("source") == "refused" and (unfit := _unfit(design, converted.module, [*arrays, *wanted])):
            return dict(row, status=unfit)
        if row.get("source") == "operator_family":
            from merlin.compiler.frontend import FrontendRefusal

            stage = "interface"
            try:
                interface = _family_interface(root, design, converted, wanted, index, row, backend)
            except FrontendRefusal as error:
                refusal = str(error)
            if interface is not None:
                from merlin.oot.repository.forms import forms_of

                row["dispatches"] = forms_of(interface.text)
                if backend:
                    backend.check(row["dispatches"])
                actual = reference.evaluate(reference.parse(interface.text), arrays)
                if not agrees(actual, wanted):
                    return dict(row, status="interface_numerical_mismatch")
                row["interface_exact"] = _exact(actual, wanted)
                if float_policy is not None:
                    row["interface_comparison"] = [compare(a, b, float_policy) for a, b in zip(actual, wanted, strict=True)]
    except (
        ValueError,
        RuntimeError,
        TypeError,
        IndexError,
        VerifyException,
        NotImplementedError,
    ) as error:
        return dict(row, status=stage + "_refused", reason=str(error)[:600])

    folder = root / "tests" / f"case-{index:03d}"
    folder.mkdir(parents=True)
    torch.export.save(exported, folder / "program.pt2")
    from merlin.testgen.workload.aten_source import write_declaration

    write_declaration(exported, folder / "program.py")
    (folder / "program.mlir").write_text(converted.mlir_text)
    _write(folder / "candidates.json", report)
    _write(folder / "placement.json", space)
    if row.get("source") in {"operator_family", "indexed"}:
        from .matching import analyze

        math = analyze(exported, design, include_graph=True)
        if graph := math.pop("egraph_mlir", None):
            (folder / "egraph.mlir").write_text(graph)
            row["egraph"] = "egraph.mlir"
        _write(folder / "math.json", math)
        if row["source"] == "indexed":
            def matched(result):
                if not result or not result["complete"]:
                    return False
                if "consumer" in row:
                    return any(p["mappings"] == [mapping, row["consumer"]] for p in result["fusion_candidates"])
                return any(m["mapping"] == mapping for m in result["matches"])

            row["export_match"] = matched(math)
            row["mlir_match"] = matched(report.get("indexed_candidates"))
        row["math"] = "math.json"
    if interface is not None:
        (folder / "interface.mlir").write_text(interface.text)
        row["interface"] = interface.record["interface"]
    np.savez(
        folder / "tensors.npz",
        **{f"arg{i}": v for i, v in enumerate(arrays)},
        **{f"out{i}": v for i, v in enumerate(wanted)},
    )
    row.update(
        directory=str(folder.relative_to(root)),
        status="checked",
        arguments=len(args),
        outputs=len(wanted),
        mlir_sha256=hashlib.sha256(converted.mlir_text.encode()).hexdigest(),
        artifacts={path.name: sha256_file(path) for path in sorted(folder.iterdir()) if path.is_file()},
        groups=[{"parameters": g["parameters"], "sites": g["original_sites"], "exit": g["exit"]}
                for g in report.get("grouped_products", ()) if g["mapping"] == mapping],
        regions=[
            {
                "exit": r["exit"],
                "parameters": r["parameters"],
                "sites": r["original_sites"],
            }
            for r in report["regions"]
            if r["mapping"] == mapping
        ],
    )
    if row.get("source") == "indexed" and not (row["export_match"] and row["mlir_match"]):
        row.update(status="indexed_match_unproved")
    if refusal is not None:
        row.update(status="frontend_refused", reason=refusal)
    return row


def _family_interface(root, design, converted, wanted, index, row, backend):
    from m2m.bundle import write_manifest, write_program
    from m2m.inspect import census

    from merlin.compiler.frontend.bundle import open_bundle
    from merlin.compiler.pipeline import lower

    # Use real bundle admission so a witness accepted here can join the OOT corpus.
    with tempfile.TemporaryDirectory(dir=root.parent) as scratch:
        bundle = Path(scratch)
        entry = write_program(bundle / "forward", mlir_text=converted.mlir_text,
                              arguments=converted.arguments, outputs=wanted)
        write_manifest(bundle, {
            "format": "as_authored", "workload": {"name": f"aten_case_{index:03d}"},
            "programs": [{"name": "forward", "dir": "forward", "census": census(converted.module), **entry}],
        })
        options = backend.options(row) if backend else {}
        result, = lower(open_bundle(bundle), [design], check_level="none",
                        outlined=backend is None or backend.compiler.outlined_dispatches, **options)
    return result


def _witness(root, design, item, rounding=None, backend=None):
    """Capture case ``index`` from one witness of the search, given as ``(index, call, compute, record)``."""
    import torch

    from merlin.testgen.support.registry import Program, window_of

    index, call, compute, record = item
    narrow, wide, _ = probe_dtypes(design)
    model, arrays = program(call, narrow, compute, record["form"])
    if rounding:
        model = Program(call, model.narrow, compute, rounding)
    row = {
        "overload": call.overload, "call": str(call), "form": rounding.__name__ if rounding else record["form"],
        "mapping": record["mapping"], "exit": record["exit"],
        "source": "region" if "terms" in record else "operator_family", "widened": compute == wide,
        "quantized": compute.is_floating_point, "batched": any(a.ndim > 2 for a in arrays),
        "input_shapes": [list(a.shape) for a in arrays], "device_execution": "unverified",
        "hidden": record.get("hidden", []), "proves": record.get("proves", []),
        # Each result has every bit of a float, which takes too long on a cycle-accurate simulator.
        "slow": bool(record["past"]) and record["form"] in FLOAT_FORMS,
    }
    if "host_only" in record:
        row["host_only"] = record["host_only"]
    low, high = signed_bounds(probe_types(design)[0])
    numbers = [value for value in (*call.args, *dict(call.kwargs).values()) if isinstance(value, (int, float))]
    if "terms" not in record and compute.is_floating_point and not all(low <= number <= high for number in numbers):
        row["host_only"] = "scale_past_the_input_type"  # Two addends then need scales that no integer weights relate.
    expected, args = None, tuple(torch.from_numpy(a.copy()) for a in arrays)
    if compute == wide and row["form"] == "raw" and row["source"] == "operator_family" and (window := window_of(call)):
        row["window"] = window.derive(design, row["mapping"])
        if row["window"]["signed_dot"] and window.groups * math.prod(window.mkn) <= WINDOW_PRODUCTS:
            expected = partial(window.evaluate, design, row["mapping"], *arrays)
    row = capture_operator(root, design, row, model, args, arrays, index, expected=expected, backend=backend)
    if "window" in row:
        sites = set(row.get("source_regions", ()))
        row["window_dispatches"] = [
            d for d in row.get("dispatches", ())
            if row.get("interface_exact") and row["status"] == "checked"
            and d.get("mapping") == row["mapping"] and d["unit"] == design.name and sites.intersection(d["sites"])
        ]
    return row


def _windows(design, mapping, raw, outcomes, rows):
    """The first case of each window product with this mapping, and why an overload without any mapping has none.

    A call that PyTorch or its export refused is no evidence of a window.
    """
    from merlin.testgen.support.registry import window_of

    cases, unproved = {}, {}
    for index, row in enumerate(rows):
        if "window" in row and row["mapping"] == mapping:
            cases.setdefault(row["overload"], index)
    for overload, outcome in outcomes.items():
        for reason, (call, *_) in outcome["refused"].items() if not outcome["witnesses"] else ():
            ran = STAGES.index(reason.split(":")[0]) > STAGES.index("export_refused")
            if ran and (window := window_of(call)):
                derivation = window.derive(design, mapping)
                unproved.setdefault(overload, {
                    "call": str(call), "window": derivation,
                    "reason": "unproved_bounded_signed_dot" if not derivation["signed_dot"]
                    else "no_raw_readout_binding" if raw is None else reason,
                })
    return {"operator_family_cases": cases, "unproved_windows": unproved}


def _left_to_host(design, module):
    """Whether no part of the program has a mapping, even for a compiler that supports all of them."""
    lowered = lower_prepared(FrontendProgram.from_prepared_ir("forward", ir.print_generic(module)), [design],
                             supports_region=lambda region: True)
    return not lowered.placement["dispatches"]


def _unfit(design, module, tensors):
    """Why the program of a refused call is not kept, or None."""
    if {str(value.type.element_type) for _, value in tensor_values(module)} - ALLOWED_ELEMENTS:
        return "type_not_imported"
    if sum(tensor.size for tensor in tensors) > LIMIT_ELEMENTS:
        return "too_large"
    if any(op.name.startswith("math.") and op.name not in PORTABLE_MATH for op in module.walk()):
        return "depends_on_a_math_library"
    return None if _left_to_host(design, module) else "has_a_mapping"


REFUSED = "region_refused:", "result_type:"


def _refused(root, design, item):
    """Capture case ``index`` from the first fitting call that was refused for ``reason``, and say why others did not fit."""
    import torch

    index, reason, calls = item
    row, unfit = {}, {}
    for call, compute, form in calls:
        model, arrays = program(call, probe_dtypes(design)[0], compute, form)
        row = capture_operator(root, design, {
            "overload": call.overload, "call": str(call), "form": form, "device_execution": "unverified",
            **({"source": "refused", "host_only": reason} if reason.startswith(REFUSED) else {"source": "wide_sum"}),
        }, model, tuple(torch.from_numpy(a.copy()) for a in arrays), arrays, index)
        if "directory" in row:
            break
        unfit[call.overload] = row["status"]
    return row, unfit


def _refused_calls(root, design, outcomes, jobs, start):
    """A case for each reason that leaves a call on the CPU, and ``{reason: {overload: why its call was not kept}}``.

    The limit on host work holds for a core operation that has a mapping, so none of its calls is taken but one. A sum of
    wide inputs can leave the accumulator's type. That call has no mapping, but the limit holds, as sums of its bytes fit.
    """
    import torch

    from merlin.testgen.support.registry import resolve

    calls = {}
    for overload, outcome in outcomes.items():
        limited = outcome["witnesses"] and torch.Tag.core in resolve(overload).tags
        for reason, call in outcome["refused"].items():
            if limited and reason == "region_refused:no_readout" and any(slot.wide for slot in call[0].slots()):
                calls[f"wide_sum:{overload}"] = [call]
            elif not limited and reason.startswith(REFUSED):
                calls.setdefault(reason, []).append(call)
    items = [(index, *item) for index, item in enumerate(sorted(calls.items()), start)]
    found = isolated(partial(_refused, root, design), items, jobs, timeout=300)
    found = [({}, {"every call": result}) if isinstance(result, str) else result for result in found]
    return [row for row, _ in found if "directory" in row], {reason: unfit for (_, reason, _), (_, unfit) in zip(items, found)}


def _telling(design, outcomes):
    """One witness for each thing that a call proves, and the calls near a limit whose worker was lost.

    Calls that prove two new things go first. Then a call that crosses no limit goes if the others prove all that it does.
    """
    found = [witness for outcome in outcomes.values() for witness in outcome["witnesses"]]
    shown, kept = set(), []

    def keep(witness, new=1):
        call, _, record = witness
        proves = _proves(call, record)
        if len(proves - shown) >= new:
            shown.update(proves)
            kept.append(witness)

    for new in (2, 1):
        for witness in found:
            keep(witness, new)
    probed = len(kept)
    # A bool or a sum of one product would stand in for the others.
    numbers = [witness for witness in found if str(witness[1]) != "torch.bool" and "product" not in witness[2]]
    limited, lost = limit_witnesses(design, numbers)
    large, lost_large = large_witnesses(design, numbers)
    for witness in limited + large:
        keep(witness)
    proves = [_proves(call, record) for call, _, record in kept]
    left = Counter(proof for proofs in proves for proof in proofs)
    for i in reversed(range(probed)):
        if all(left[proof] > 1 for proof in proves[i]):
            left.subtract(proves[i])
            kept[i] = None
    for witness, proofs in zip(kept, proves, strict=True):
        if witness:
            witness[2]["proves"] = sorted(map(str, proofs))
    return [witness for witness in kept if witness], lost + lost_large


def _capture(root, design, kept, jobs, *, capture=_witness, start=0):
    items = [(index, *witness) for index, witness in enumerate(kept, start)]
    rows = isolated(partial(capture, root, design), items, jobs, timeout=300)
    if lost := [str(call) for (_, call, *_), row in zip(items, rows, strict=True) if row == "worker_lost"]:
        raise RuntimeError("no worker finished capturing " + ", ".join(lost))
    return rows


def _chains(design, outcomes):
    """For each mapping that rescales a sum and each kind of sum that can read the result, the calls that show them.

    A kind is a mapping, its exit, and whether some results add more elements than others, as overlapping windows do.
    """
    steps = {exit: path["steps"] for exit, path in design.numerics.get("readouts", {}).items()}
    rescaling = {name for name, exits in design.software.get("readout_bindings", {}).items()
                 if any(steps[exit] == SCALED for exit in exits)}
    firsts, seconds = {}, {}
    for outcome in outcomes.values():
        for witness in outcome["witnesses"]:
            call, compute, record = witness
            terms = record.get("terms", (2, 2))
            if record["form"] != "raw" or max(terms) < 2 or record.keys() & {"empty", "extreme"}:
                continue
            if record["mapping"] in rescaling and steps.get(record["exit"]) == []:
                firsts.setdefault(record["mapping"], []).append(witness)
            if 0 not in record.get("hidden", ()):
                seconds.setdefault((record["mapping"], record["exit"], terms[0] < terms[1]), []).append(witness)
    return [(first, second) for first in firsts.values() for second in seconds.values()]


def _chain(root, design, item):
    """Capture case ``index`` from the first two of these calls that fit together, or say why the last try failed."""
    import torch

    from merlin.testgen.support.registry import Chained, fitted

    index, firsts, seconds = item
    narrow, *_ = probe_dtypes(design)
    row = {"status": "no_fitting_call"}
    fits = ((call, compute, shape, second) for second in sorted(seconds, key=lambda witness: witness[2]["small"])
            for shape in [next(slot.shape for slot in second[0].slots() if slot.role == "data")]
            for first, compute, _ in firsts if (call := fitted(first, compute, shape)))
    for first, compute, shape, (second, reads, record) in itertools.islice(fits, CHAIN_TRIES):
        head, given = program(first, narrow, compute)
        tail, (_, *rest) = program(replace(second, seed=first.seed + 1), narrow, reads)
        peak = int(head(*map(torch.from_numpy, given)).abs().max())
        model = Chained(head, tail, shape, 2 * torch.iinfo(narrow).max / max(peak, 1))  # The largest sums saturate.
        arrays = [*given, *rest]
        row = capture_operator(root, design, {
            "overload": second.overload, "call": f"{first} -> {second}", "form": "chain", "source": "chain",
            "mapping": record["mapping"], "exit": record["exit"], "device_execution": "unverified",
        }, model, tuple(torch.from_numpy(a.copy()) for a in arrays), arrays, index)
        if "directory" in row:
            break
    return row


def _proves(call, record):
    """The operator, the kind of computation that the mapping executes, and what a compiler reads it from.

    A sum of one product takes the place of no other call, and neither does a call with an extreme scalar. Its integers
    only saturate or vanish, and so does a boundary's float, but a returned float is exact in every bit.
    """
    overload = call.overload
    mapped = record["mapping"], record["exit"], record.get("direct", False)
    returned = record["written_as"] if record["form"] in FLOAT_FORMS else None
    if "extreme" in record:
        return {"raw": {("extreme", overload, *mapped, *record["extreme"])},
                "returned": {("extreme", *mapped, returned, *record["extreme"])}}.get(record["form"], set())
    if "product" in record:
        return {("product", overload, record["written_as"])}
    scales = record.get("scales", ())
    return {("computes", *mapped, record["inputs"], tuple(record.get("ranks", ())),
             tuple(min(n, 2) for n in record.get("terms", ())),
             tuple(max(-2, min(w, 2)) for w in record.get("weights", ())),
             tuple((scale < 0, abs(scale) > 1) for scale in scales), record.get("relu", False)),
            ("written", *mapped, record["written_as"], rounded(record)), ("overload", overload),
            *(("past", *mapped, record.get("tiled"), returned, limit) for limit in record["past"]),
            *([("empty", overload)] if "empty" in record else ()),
            *(("told", overload, name, mapped[-1]) for name in record.get("told", ())),
            *([("wide", overload, record["written_as"])] if record["form"] == "wide" else ()),
            *([("option", overload, record["option"])] if "option" in record else ()),
            *([("scalar", overload, *record["scalar"], returned)] if "scalar" in record else ()),
            *([("rank", overload, call.rank(), record["form"] == "wide")] if max(record.get("terms", (2,))) > 1 else ()),
            *([("single", overload, record["single"])] if "terms" not in record else ()),
            *([("small", overload, record["form"] == "wide")] if record["small"] else ()),
            *([("large", *mapped, record["form"], record["large"])] if "large" in record else ()),
            *([("long", overload, record["form"])] if record["long"] else ())}


def _obligations(design, mapping, raw, bindings):
    """Each condition has an independent expected region predicate, independent of its observed candidates."""
    obligations = [
        ("raw", raw, True, "tile"),
        ("raw", raw, True, "tail"),
        ("raw", raw, True, "m_tail"),
        ("raw", raw, True, "k_tail"),
        ("raw", raw, True, "n_tail"),
        ("raw", raw, True, "batched_tail"),
        ("independent", raw, True, "tail"),
    ]
    if any("bias_preload" in b for b in bindings.values()):
        obligations.append(("bias", raw, True, "tail"))
    for name, binding in bindings.items():
        if design.numerics["readouts"][name]["steps"] == SCALED:
            obligations.extend(
                (form, name, expected, "tail")
                for form, expected in [
                    ("scaled", True),
                    ("floor", False),
                    ("live_raw", False),
                ]
            )
            bits = design.numerics["formats"][design.numerics["readouts"][name]["output"]]["bits"]
            if bits == 8:
                for order in equivalent_round_clamp_orders(*signed_bounds(bits)):
                    obligations.append(("readout." + ".".join(order), name, True, "tail"))
            if any("bias_preload" in b for b in bindings.values()):
                obligations.append(("bias_scaled", name, True, "tail"))
            if "relu_after_narrow" in binding:
                obligations.append(("relu_scaled", name, True, "tail"))
    retained = design.software["mappings"][mapping].get("retained_inputs", ())
    spec = design.software["mappings"][mapping]
    space = spec["result_storage"]
    memory = design.memory(space)
    m, n, _ = spec["tile"]
    extra = m * n * memory["row_bytes"] // memory["row_elements"]
    can_retain = design.tile_storage(mapping)["bytes"][space] + extra <= memory["bytes"]
    for side in ("lhs", "rhs"):
        obligations.append(
            ("shared_" + side, raw, side in retained and can_retain, "tail")
        )
    return obligations


def _region_matches(row, form, exit_name):
    sites = {
        s["site"] for s in row.get("sites", []) if s["overload"] == row["overload"]
    }
    if form == "independent":
        return any(g["exit"] == exit_name and g["parameters"].get("batch_products") == 2
                   and len(sites.intersection(g["sites"])) == 2 for g in row.get("groups", ()))
    for r in row.get("regions", []):
        if not sites.intersection(r["sites"]):
            continue
        if r["exit"] != exit_name:
            continue
        params = r["parameters"]
        if form in ("bias", "bias_scaled") and "bias_argument" not in params:
            continue
        if form == "relu_scaled" and not params.get("relu"):
            continue
        if form.startswith("shared_") and params.get("retain") != form.split("_")[1]:
            continue
        return True
    return False


def _mixed_product(root, design, outcome, seed, index, form, lanes):
    """Compare a real source operator against the same tile used by the packed oracle."""
    import torch

    from merlin.contracts.dialects.virtual import (
        evaluate_virtual_tile,
        virtual_tile_signatures,
    )
    from merlin.contracts.numerics.identity import product_contract

    from .mixed import product_sample

    class RoundOnce(torch.nn.Module):
        def forward(self, *args):
            result = torch.mm(*args) if len(args) == 2 else torch.addmm(*args)
            return result, result.to(torch.bfloat16).float()

    name = outcome["mapping"]
    sig = virtual_tile_signatures(design)[name]
    row = {
        "mapping": name, "source": "mixed_product", "form": form,
        "overload": "aten.addmm.default" if sig.seeded else "aten.mm.default",
        "semantics_sha256": outcome["semantics_sha256"], "device_executed": False,
    }
    try:
        sample = product_sample(design, sig, product_contract(design, name, sig), seed, form=form)
        source = sample.source()
        if sample.expected.tobytes() != evaluate_virtual_tile(design, name, *sample.packed):
            return dict(row, status="virtual_tile_mismatch")
    except ValueError as error:
        return dict(row, status="source_refused", reason=str(error))
    row["source_dtype"] = str(source.accumulator.dtype)
    args = tuple(map(torch.from_numpy, source.inputs))
    case = capture_operator(root, design, row, RoundOnce(), args, source.inputs, index,
                            expected=lambda: (source.accumulator, source.rounded))
    if case["status"] == "checked":
        folder = root / case["directory"]
        for i, data in enumerate(sample.packed):
            path = folder / f"operand-{i}.bin"
            path.write_bytes(data)
            case["artifacts"][path.name] = sha256_file(path)
        case["tile_comparison"] = source.comparison
        if sig.seeded:
            from merlin.testgen.qualification.application import register_program
            from merlin.verification.command_stream import Abstained, Refuted

            from .lanes import register_handoffs

            lhs, rhs, initial = sample.packed
            try:
                case["register_probe"] = register_program(
                    design, name, [(lhs, rhs)], sample.expected.tobytes(), folder, initial=initial,
                )
            except (ValueError, Abstained, Refuted) as error:
                case["probe_refusal"] = str(error)
            else:
                case["register_handoffs"] = register_handoffs(design, name, sample, folder, lanes)
    return case


def _mixed_window(root, design, rows, product_index):
    """Exercise the same packed tile through a different source layout and operator."""
    import torch

    from .mixed import SourceProduct

    class Window(torch.nn.Module):
        def __init__(self, stride):
            super().__init__()
            self.stride = tuple(stride)

        def forward(self, image, filters, *residual):
            result = torch.nn.functional.conv2d(image, filters, stride=self.stride)
            if residual:
                result = result + residual[0]
            return result, result.to(torch.bfloat16).float()

    product = rows[product_index]
    with np.load(root / product["directory"] / "tensors.npz", allow_pickle=False) as tensors:
        inputs = tuple(tensors[f"arg{i}"] for i in range(product["arguments"]))
        tile = SourceProduct(inputs, tensors["out0"], tensors["out1"], product["tile_comparison"])
    window, layout = tile.windows()
    row = {"source": "mixed_window", "mapping": product["mapping"], "form": "nonoverlapping",
           "product_case": product_index, "patches": layout, "semantics_sha256": product["semantics_sha256"],
           "overload": "aten.conv2d.default", "device_executed": False, "tile_comparison": window.comparison}
    args = tuple(map(torch.from_numpy, window.inputs))
    return capture_operator(root, design, row, Window(layout["stride"]), args, window.inputs, len(rows),
                            expected=lambda: (window.accumulator, window.rounded))


def _signed_planes(root, design, mapping, raw, overloads, rows, backend):
    """Sample each window without a signed dot through the mapping's floating tile."""
    import torch

    from .registry import window_calls
    from .signed_planes import sample_window

    reason = "unproved_bounded_signed_dot"
    for op, window, call in window_calls(overloads):
        derivation = window.derive(design, mapping)
        if derivation["signed_dot"]:
            continue
        shapes = [window.image, window.weights]
        if call.bias:
            shapes.append((window.weights[0],))
        row = {
            "overload": op, "form": "raw", "mapping": mapping, "exit": raw, "source": "operator_family",
            "widened": True, "batched": False, "input_shapes": shapes, "device_execution": "unverified",
            "window": derivation,
        }
        try:
            arrays, expected, row["signed_planes"] = sample_window(design, mapping, window, call.bias)
        except ValueError as error:
            rows.append(dict(row, status="unproved", reason=reason, decomposition_refusal=str(error)))
            continue
        row["direct_refusal"] = reason
        args = tuple(torch.from_numpy(a.copy()) for a in arrays)
        rows.append(capture_operator(root, design, row, call, args, arrays, len(rows), backend=backend,
                                     expected=lambda expected=expected: expected))


def _mapping(root, design, name, outcomes, overloads, rows, backend):
    spec = design.software["mappings"][name]
    bindings = design.software.get("readout_bindings", {}).get(name, {})
    paths = design.numerics.get("readouts", {})
    raw_exits = [key for key in bindings if not paths[key]["steps"]]
    result = {
        "mapping": name,
        "screens": [],
        "obligations": [],
        "unbound_readouts": sorted(set(paths) - set(bindings)),
        "unmodeled_bound_readouts": [
            key for key in bindings if paths[key]["steps"] not in ([], SCALED)
        ],
    }

    _signed_planes(root, design, name, next(iter(raw_exits), None), overloads, rows, backend)

    def finish(status):
        return dict(result, **_windows(design, name, next(iter(raw_exits), None), outcomes, rows), status=status)

    if not raw_exits or not bounded_signed_dot(design, name, spec["tile"][2]):
        return finish("no_generator_for_mapping")
    raw = raw_exits[0]
    import torch

    from merlin.testgen.support.registry import matrix_calls

    m, n, k = spec["tile"]
    tile = (m, k, n)
    tail = (m + 1, k + 2, n + 3)
    geometries = {"tile": tile, "tail": tail, "batched_tail": tail,
                  "m_tail": (m + 1, k, n), "k_tail": (m, k + 2, n), "n_tail": (m, k, n + 3)}
    if max(tail) > 128 or not bounded_signed_dot(design, name, tail[1]):
        return finish("outside_probe_bounds")
    winners = {}
    reached = [overload for overload, outcome in outcomes.items()
               if any(record["mapping"] == name for _, _, record in outcome["witnesses"])]
    for batched in (False, True):
        for widened in (False, True):
            candidates, refusals = matrix_calls(reached, tail, batched, torch.int32 if widened else torch.int8, torch.int32)
            result["screens"].append(
                {
                    "batched": batched,
                    "widened": widened,
                    "refusals": refusals,
                    "candidates": [str(op) for op in candidates],
                }
            )
            for op in candidates:
                index = len(rows)
                row = _probe(
                    root, design, name, op, widened, tail, batched, "raw", raw, index
                )
                row["source"] = "registry"
                rows.append(row)
                if _region_matches(row, "raw", raw):
                    winners.setdefault(batched, (op, widened, index))
    obligations = _obligations(design, name, raw, bindings)
    obligations.extend(("raw", key, True, "tail") for key in raw_exits[1:])
    for form, exit_name, expected, geometry in obligations:
        item = {
            "form": form,
            "mapping": name,
            "exit": exit_name,
            "raw_exit": raw,
            "geometry": geometry,
            "expect_match": expected,
            "sources": [
                f"sw.mappings.{name}",
                f"sw.readout_bindings.{name}",
                f"nums.readouts.{exit_name}",
            ],
        }
        result["obligations"].append(item)
        batch = geometry == "batched_tail"
        if batch not in winners:
            item["status"] = "no_matched_source_witness"
            continue
        op, widened, index = winners[batch]
        if form != "raw" or geometry not in ("tail", "batched_tail"):
            index = len(rows)
            rows.append(
                _probe(
                    root,
                    design,
                    name,
                    op,
                    widened,
                    geometries[geometry],
                    batch,
                    form,
                    exit_name,
                    index,
                )
            )
            rows[-1]["source"] = "obligation"
        row = rows[index]
        ok = satisfies(row, item)
        item.update(case=index, status="satisfied" if ok else "unmet")
    return finish("probed")


def _region(root, design, name, outcomes, rows):
    """Emit the programs at the row's own bounds, and require a refusal when a found call rounds another way."""
    import torch

    from merlin.testgen.support.region_rows import region_obligations

    found = [(call, compute, record) for outcome in outcomes.values() for call, compute, record in outcome["witnesses"]
             if name in record.get("admitted", ())]
    result = {"mapping": name, "witnesses": sorted({call.overload for call, _, _ in found}), "obligations": []}

    def oblige(index, form, exit_name, geometry, expected):
        item = {"form": form, "mapping": name, "exit": exit_name, "geometry": geometry, "expect_match": expected,
                "sources": [f"sw.region_mappings.{name}", f"sw.readout_bindings.{name}"], "case": index}
        result["obligations"].append(dict(item, status="satisfied" if satisfies(rows[index], item) else "unmet"))

    for item in region_obligations(design, name):
        rows.append(_emitted(root, design, name, item, len(rows)))
        oblige(len(rows) - 1, item.form, item.exit, item.geometry, item.expect_match)
    fractional = next(((call, compute, record) for call, compute, record in found
                       if compute.is_floating_point and any(not s.is_integer() for s in record["scales"])), None)
    if fractional:
        call, compute, record = fractional
        rows.append(_witness(root, design, (len(rows), call, compute, record | {"mapping": name}), torch.floor))
        oblige(len(rows) - 1, "floor", record["exit"], "tail", False)
    return dict(result, status="probed")


def _emitted(root, design, name, item, index):
    from xdsl.dialects.builtin import ModuleOp
    from xdsl.dialects.func import FuncOp
    from xdsl.ir import Region

    block = item.block
    signature = [arg.type for arg in block.args], [value.type for value in block.last_op.operands]
    module = ModuleOp([FuncOp("forward", signature, Region(block))])
    module.verify()
    rng = np.random.default_rng(index)
    arrays = []
    for typ in signature[0]:
        bits = typ.element_type.width.data
        low, high = signed_bounds(bits)
        arrays.append(rng.integers(low, high, size=typ.get_shape(), dtype=f"int{bits}", endpoint=True))
    outputs = reference.evaluate(module, arrays)
    row = {"form": item.form, "mapping": name, "exit": item.exit, "source": "emitted",
           "expect_match": item.expect_match, "device_execution": "unverified"}
    regions, row["region"] = classify_region(design, module)
    if regions is not None and not _exact(region_reference(design, regions, arrays), outputs):
        return dict(row, status="reference_numerical_mismatch")
    if not item.expect_match and _left_to_host(design, module):
        row["host_only"] = "region_refused:" + row["region"].get("refusal", "no_row_admits")
    folder = root / "tests" / f"case-{index:03d}"
    folder.mkdir(parents=True)
    (folder / "program.mlir").write_text(ir.print_generic(module))
    np.savez(folder / "tensors.npz", **{f"arg{i}": v for i, v in enumerate(arrays)},
             **{f"out{i}": v for i, v in enumerate(outputs)})
    return dict(row, status="emitted", directory=str(folder.relative_to(root)), arguments=len(arrays),
                outputs=len(outputs))


def satisfies(row, obligation):
    if "region" in row:
        record = row["region"]
        admitted = obligation["mapping"] in record["admitted"] and record["exit"] == obligation["exit"]
        return row["status"] in ("checked", "emitted") and admitted == obligation["expect_match"]
    actual = _region_matches(row, obligation["form"], obligation["exit"])
    raw_count = sum(
        r["exit"] == obligation["raw_exit"] and not r["parameters"].get("retain")
        for r in row.get("regions", [])
    )
    required_raw = 2 if obligation["form"].startswith("shared_") or obligation["form"] == "independent" else 1
    return (
        row["status"] == "checked"
        and actual == obligation["expect_match"]
        and raw_count >= required_raw
    )


def _observations(design, bundles, root):
    from merlin.testgen.support.coverage import coverage

    results = coverage(design, root / "workload-inventory.json", bundles)
    _write(root / "workload-coverage.json", results)
    return {
        "bundles": {sha256_file(Path(bundle) / "bundle.json"): Path(bundle).name for bundle in bundles},
        "deployed_sites": len(results["deployed_sites"]),
        "matched_deployed_sites": sum(
            bool(s["regions"]) for s in results["deployed_sites"]
        ),
        "report": "workload-coverage.json",
    }


def _index(report):
    status = Counter(row["status"] for row in report["overloads"].values())
    lines = [
        "# Design-derived PyTorch support",
        "",
        (
            f"PyTorch {report['torch']} exposed {report['registry_overloads']} ATen overloads. "
            f"{len(report['functional_schemas'])} only return tensors. "
            f"The search matched {status['matched']} of the {sum(status.values())} it covered."
        ),
        "",
        report["domain"] + ".",
        "",
        (
            "[Registry](registry.json) · [Every overload with its calls or its reasons, cases and obligations]"
            "(support.json) · [Generated pytest suite](tests/test_support.py) · "
            "[Programs for a compiler grader](programs/)"
        ),
        "",
        (
            "A match means that the imported call decodes to a declared region or matrix mapping. "
            "PyTorch on the CPU, the interpreted MLIR and the design reference return equal results for it. "
            "Cases that import to the same program with the same values share a directory. "
            "In `A -> B`, B reads the result of A, rescaled and saturated to narrow integers. "
            "Device execution is unverified."
        ),
        "",
        ("Run `python -m pytest tests/test_support.py` here to check saved file hashes and exported outputs. "
        "Set `MERLIN_DESIGN_SPEC` to the original spec directory to replay the MLIR, placement interfaces, "
        "indexed equations and matching checks with Merlin installed."),
        "",
    ]
    if "register_chains" in report:
        lines.extend([
            ("[Register handoffs](register_chains.json) compare decoded CPU updates with indexed equations. "
            "A scalable register group needs a selected instance. Run `merlin design system SPEC --qualify` "
            "on a system that selects its register geometry."), "",
        ])
    lines.extend([
        "| Mapping | Exit | Call | Evidence |",
        "| --- | --- | --- | --- |",
    ])
    for row in report["cases"]:
        if row["source"] not in {"registry", "operator_family", "region", "chain"}:
            continue
        evidence = f"[{row['status']}]({row['directory']}/)" if "directory" in row else row["status"]
        lines.append(f"| {row['mapping']} | {row['exit']} | `{row.get('call', row['overload'])}` | {evidence} |")
    lines += ["", "| Reason an overload has no match | Overloads |", "| --- | --- |"]
    reasons = Counter(row["reason"].split(":")[0] for row in report["overloads"].values() if "reason" in row)
    lines += [f"| {reason} | {count} |" for reason, count in reasons.most_common()]
    windows = [r for r in report["cases"] if "window" in r]
    if windows:
        lines += ["", "## Window contractions", "",
                  ("Each row concerns one input shape. M, K and N are per group. A schedule describes the "
                  "checked compiler input. Hardware loop use needs emitted command evidence."), "",
                  "| Mapping | Source | M × K × N | Signed dot | Eager exact | Interface | Selected schedule |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for row in windows:
            geometry = " × ".join(map(str, row["window"]["per_group_mkn"]))
            proof = "proved" if row["window"]["signed_dot"] else "unproved"
            if witness := row.get("signed_planes"):
                proof = f"{witness['tiles']} sampled digit tiles, host recombination"
            schedules = [d.get("schedule", "product") for d in row.get("window_dispatches", ())]
            outcome = row["status"] if row["status"] != "unproved" else row["reason"]
            if row.get("interface_exact") and not row["dispatches"]:
                outcome = "host only"
            lines.append(f"| {row['mapping']} | `{row['overload']}` | {geometry} | {proof} | "
                         f"{row.get('eager_exact', '—')} | {outcome} | {', '.join(schedules) or '—'} |")
    for mapping in report["mappings"]:
        lines += [
            "",
            f"## {mapping['mapping']} obligations",
            "",
            f"Mapping status: {mapping['status']}.",
            "",
            "| Geometry | Test | Exit | Expect match | Outcome |",
            "| --- | --- | --- | --- | --- |",
        ]
        for item in mapping["obligations"]:
            outcome = item["status"]
            if "case" in item and (folder := report["cases"][item["case"]].get("directory")):
                outcome = f"[{outcome}]({folder}/)"
            lines.append(
                f"| {item['geometry']} | {item['form']} | {item['exit']} | {item['expect_match']} | {outcome} |"
            )
        for overload, row in mapping.get("unproved_windows", {}).items():
            lines += ["", f"No case for the window product `{overload}`: {row['reason']}"]
        for title, key in (("Numerical exits without a hardware binding", "unbound_readouts"),
                           ("Bound exits requiring a witness generator", "unmodeled_bound_readouts")):
            if mapping.get(key):
                lines += ["", f"{title}: {', '.join(mapping[key])}"]
    if marked := {row["directory"]: row["host_only"] for row in report["cases"] if "host_only" in row}:
        lines += ["", "## Programs for the CPU", "", "The hardware cannot compute these programs alone. The limits on host work do "
                  "not apply to them, and every other rule does. The limits hold for all other programs.", "",
                  "| Program | Why |", "| --- | --- |",
                  *(f"| [{directory}]({directory}/) | {reason} |" for directory, reason in marked.items())]
    if report["undeclared"]:
        lines += ["", f"No case crosses a limit that the design does not declare: {', '.join(report['undeclared'])}"]
    indexed = [r for r in report["cases"] if r.get("source") == "indexed"]
    if indexed:
        lines += ["", "## Indexed equations", "",
                  "Checked cases agree with the CPU equation and match both the export and MLIR.", ""]
        for row in indexed:
            link = f" [Evidence]({row['directory']}/math.json)" if "directory" in row else ""
            lines.append(f"- {row['mapping']} · {row['overload']} · {row['status']}{link}")
    if "fused_equations" in report:
        lines += ["", "## Single-rounding equations", "",
                  "These CPU checks use explicit MLIR or selected runtime rounding states. FX lowering is unverified.", ""]
        for row in report["fused_equations"]:
            lines.append(f"- {row['mapping']} · {row['policy']} · {row['status']}")
    if "mixed_equivalence" in report:
        lines += ["", "## Mixed precision", "",
                  ("[Sampled product comparisons](mixed.json) include independent CPU arithmetic and "
                  "a rounding control. The samples do not qualify device execution."), "",
                  ("The source test rounds the exact product to BF16 once. Differences rule out that "
                  "substitution for these inputs. Agreement on one sample cannot establish legality."), "",
                  ("The disjoint convolution windows reuse the same operands. They test indexing "
                   "and layout and count as the same arithmetic sample."), "",
                  "| Mapping | Form | Source | Different BF16 words | Outcome |",
                  "| --- | --- | --- | --- | --- |"]
        for case in report["cases"]:
            if case.get("source") not in ("mixed_product", "mixed_window"):
                continue
            comparison = case.get("tile_comparison")
            result = comparison["verdict"] if comparison else case["status"]
            count = f"{comparison['mismatches']}/{comparison['words']}" if comparison else "—"
            op = case["overload"]
            if "directory" in case:
                op = f"[{op}]({case['directory']}/program.py)"
            lines.append(f"| {case['mapping']} | {case['form']} | {op} | {count} | {result} |")
    transfers = [(c, h) for c in report["cases"] for h in c.get("register_handoffs", [])]
    if transfers:
        lines += ["", "## Register handoffs", "",
                  ("Each control omits the consumer and retains the physical product. "
                   "Predictions require separate device execution."), ""]
        for case, item in transfers:
            label = f"{case['mapping']} → {item['consumer']} ({case['form']})"
            if "directory" in item:
                label = f"[{label}]({case['directory']}/{item['directory']}/commands.json)"
            lines.append(f"- {label} · {item['status']} · {item['changed_words']} changed words")
    if "lane_equivalence" in report:
        lines += ["", "## BF16 arithmetic", "",
                  ("[Lane evidence](lanes.json) includes exhaustive unary comparisons and sampled pair and row probes. "
                  "Device placement requires separate verification.")]
    if "observations" in report:
        lines += [
            "",
            "[Coverage of supplied workload captures](workload-coverage.json)",
        ]
    native = report.get("fused_equations", []) + report.get("stateful_equations", [])
    if native:
        lines += ["", "## Direct equation probes", "",
                  "These probes bypass FX capture and do not establish device placement.", "",
                  "| Mapping | Instruction | Evidence | Files |", "| --- | --- | --- | --- |"]
        for probe in native:
            files = " · ".join(f"[{name}]({probe['directory']}/{name})" for name in probe.get("artifacts", {}))
            lines.append(f"| {probe['mapping']} | {probe['instruction']} | {probe['status']} | {files} |")
    return "\n".join(lines) + "\n"


def _outcome(outcome):
    """One overload's matches, or the reason from the furthest stage that any of its calls reached."""
    reasons = dict(sorted(outcome["reasons"].items()))
    if outcome["witnesses"]:
        return {"status": "matched", "matches": [
            {"call": str(call), "found_from": call.source, "computed_in": str(compute), **record}
            for call, compute, record in outcome["witnesses"]], "reasons": reasons}
    furthest = max(reasons, key=lambda reason: STAGES.index(reason.split(":")[0]))
    tried = STAGES.index(furthest.split(":")[0]) >= STAGES.index("eager_refused")
    return {"status": "unmatched" if tried else "untried", "reason": furthest, "reasons": reasons}


def generate_support(design, out, bundles=(), *, repository=None, overloads=None, jobs=None, seed=None):
    """Search the installed registry, or only ``overloads``, and derive every mapping's obligations.

    The calls that the workloads in ``bundles`` make are probed too. With a ``seed``, the cases are random calls of the
    overloads that match, and no obligation is derived. A grader can then use calls that no compiler author has seen.
    A compiler ``repository`` limits the matrix products and windows to the dispatch forms that its manifest accepts.
    """
    import torch
    from m2m import coverage as m2m_coverage

    from merlin.contracts.numerics.identity import contracts
    from merlin.testgen.qualification.admission import Admission
    from merlin.testgen.support.registry import functional_schemas, workload_calls

    backend = Admission.read(Path(repository), design, None) if repository is not None else None
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError("support discovery needs a fresh output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        root = Path(scratch) / "report"
        (root / "tests").mkdir(parents=True)
        inventory, functional, excluded = functional_schemas()
        _write(root / "registry.json", inventory)
        sites = ()
        if bundles:
            workloads = m2m_coverage.report(bundles)
            _write(root / "workload-inventory.json", workloads)
            sites = workloads["sites"]
        DIFFERENT.clear()
        outcomes = search(design, functional if overloads is None else overloads, jobs=jobs, sites=sites)
        if seed is None:
            (kept, lost), refused = _telling(design, outcomes), {}
        else:
            (kept, refused), lost = fresh_draws(design, outcomes, seed, jobs), []
        rows = _capture(root, design, kept, jobs, capture=partial(_witness, backend=backend))
        mappings, chains, unfit = [], [], {}
        if seed is None:
            mappings += [_mapping(root, design, name, outcomes, functional if overloads is None else overloads, rows, backend)
                         for name in design.software["mappings"]]
            mappings += [_region(root, design, name, outcomes, rows)
                         for name in design.software.get("region_mappings", ())]
            if design.software.get("indexed"):
                from .indexed import generate_indexed

                generate_indexed(root, design, rows)
            chains = _capture(root, design, _chains(design, outcomes), jobs, capture=_chain, start=len(rows))
            refused_rows, unfit = _refused_calls(root, design, outcomes, jobs, len(rows) + len(chains))
            rows += [row for row in chains if "directory" in row] + refused_rows
        found = {overload: _outcome(outcome) for overload, outcome in outcomes.items()}
        if overloads is None:
            found |= {overload: {"status": "untried", "reason": reason} for overload, reason in excluded.items()}
        report = {
            "schema": "merlin.design_support",
            "seed": seed,
            "numerical_contracts": contracts(design),
            "design_sha256": design.sha256,
            "torch": str(torch.__version__),
            "family_admission": backend.identity if backend else None,
            "registry_overloads": len(inventory),
            "functional_schemas": functional,
            "matched_overloads": sorted(o for o, row in found.items() if row["status"] == "matched"),
            "domain": "Inputs use the narrowest signed integer that a local memory holds. Each call runs on them "
            "directly, widened to the accumulator format, and in binary32 with a rounded and saturated result. "
            "It also runs with all inputs in the accumulator format, and a call with two inputs with only one of them. "
            "A call that returns one float for each integer also runs unrounded, and between two float tensors. "
            "A sum also reads the rescaled and saturated result of another one. Indexed probes use declared tensor ports",
            "overloads": dict(sorted(found.items())),
            "mappings": mappings,
            "refused_draws": refused,
            "different_results": [dict(zip(("kind", "call", "computed_in", "form"), row)) for row in sorted(set(DIFFERENT))],
            "lost_limit_calls": lost,
            "unfit_refused_calls": unfit,
            "refused_chains": [row for row in chains if "directory" not in row],
            "untried_workload_calls": workload_calls(sites)[1],
            "undeclared": [] if design.software["transfers"] else ["sw.transfers"],
            "cases": rows,
        }
        from ..qualification.masks import qualify_masks
        from ..qualification.register_chains import qualify_chains
        from ..qualification.registers import qualify_registers
        from ..qualification.vectors import qualify_vectors
        from ..qualification.warp_fences import qualify_fences
        from ..qualification.warp_memory import qualify_accesses
        from ..qualification.warp_visibility import qualify_visibility
        from .fused import generate_fused
        from .lanes import qualify_lanes
        from .mixed import qualify_mixed
        from .writeback import generate_updates

        if masks := qualify_masks(design):
            _write(root / "warp_control.json", masks)
            report["warp_control"] = "warp_control.json"
        if accesses := qualify_accesses(design):
            _write(root / "warp_memory.json", accesses)
            report["warp_memory"] = "warp_memory.json"
        if fences := qualify_fences(design):
            _write(root / "warp_fences.json", fences)
            report["warp_fences"] = "warp_fences.json"
            if visibility := qualify_visibility(design, fences):
                _write(root / "warp_visibility.json", visibility)
                report["warp_visibility"] = "warp_visibility.json"
        if chains := qualify_chains(design, {}):
            _write(root / "register_chains.json", chains)
            report["register_chains"] = "register_chains.json"
        if registers := qualify_registers(design):
            _write(root / "lane_registers.json", registers)
            report["lane_registers"] = "lane_registers.json"
        if vectors := qualify_vectors(design):
            _write(root / "vector_registers.json", vectors)
            report["vector_registers"] = "vector_registers.json"
        if updates := generate_updates(root, design):
            report["stateful_equations"] = updates
        if fused := generate_fused(root, design):
            report["fused_equations"] = fused
        for group in ("fused_equations", "stateful_equations"):
            for row in report.get(group, ()):
                if "directory" in row:
                    folder = root / row["directory"]
                    row["artifacts"] = {p.name: sha256_file(p) for p in sorted(folder.iterdir()) if p.is_file()}
        lanes = qualify_lanes(design)
        mixed = qualify_mixed(design)
        if mixed["rows"]:
            _write(root / "mixed.json", mixed)
            report["mixed_equivalence"] = "mixed.json"
            tiles = {row["mapping"]: row for row in mixed["rows"]}
            for mapping in mappings:
                if tile := tiles.get(mapping["mapping"]):
                    mapping["virtual_tile"] = tile["status"]
                    if tile["status"] == "sampled":
                        forms = ["round_once"]
                        if tile["seeded"] and min(tile["logical_shapes"][0]) >= 3:
                            forms.append("cancellation")
                        mapping["status"] = "source_only"
                        mapping["source_cases"] = {}
                        for form in forms:
                            case = _mixed_product(root, design, tile, mixed["seed"], len(rows), form, lanes)
                            mapping["source_cases"][form] = len(rows)
                            if case["status"] != "checked":
                                mapping["status"] = "source_unchecked"
                            rows.append(case)
            for mapping in mappings:
                index = mapping.get("source_cases", {}).get("round_once")
                if index is not None and rows[index]["status"] == "checked":
                    mapping["mixed_window_case"] = len(rows)
                    rows.append(_mixed_window(root, design, rows, index))
        if lanes["rows"]:
            _write(root / "lanes.json", lanes)
            report["lane_equivalence"] = "lanes.json"
        if bundles:
            report["observations"] = _observations(design, bundles, root)
        share_programs(root, rows)
        report["mlir_verified"] = write_programs(root, rows)
        for item in (item for mapping in mappings for item in mapping["obligations"] if "case" in item):
            if rows[item["case"]].get("frontend_refusal"):
                item["status"] = "refused"  # No compiler gets the program.
        _write(root / "support.json", report)
        (root / "README.md").write_text(_index(report))
        replay = Path(__file__).with_name("support_replay.py").read_text()
        (root / "tests/test_support.py").write_text(replay + "\nCASES, DIRECT = collect()\n")
        root.rename(out)
    return report
