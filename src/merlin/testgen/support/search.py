"""Run the registry search: screen every overload, import the legal calls and keep those a mapping admits."""

from __future__ import annotations

import math
import multiprocessing
import os
import random
import resource
import time
import traceback
import warnings
from collections import Counter
from dataclasses import replace
from functools import partial
from multiprocessing import connection

import numpy as np

from merlin.common import cpu_pool
from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import ALLOWED_ELEMENTS, tensor_values
from merlin.compiler.interface.regions import RegionRefused, decode, matches
from merlin.verification import reference
from merlin.verification.design_reference import region as region_reference
from merlin.verification.tile import exact_words

REFUSED_IMPORTS = 4
WITNESSES = 2
PROBED = 8
MEMORY_BYTES = 8 << 30  # Of one worker. Some PyTorch kernels fill any size that an integer argument asks for.
LIMIT_ELEMENTS = 1 << 21  # Of all the inputs and results of a call that crosses a hardware limit.
LARGEST = 1 << 22  # Of all the inputs and results of any drawn call. The suite holds programs of more than half of it.
LARGEST_FLOAT = 1 << 17  # The same for the suite's calls in one of ``FLOAT_FORMS``. A drawn one has at most half of it.
OPTION_CALLS = 4
DRAWN = 3
DRAWN_FORMS = "raw", "wide", "clamped"
FLOAT_FORMS = "returned", "boundary"
DRAWN_TRIES = 24
TIMEOUT_S = 60


def probe_types(design):
    """The narrowest and widest signed integers that a local memory holds, or None without any."""
    formats = design.numerics["formats"]
    held = [formats[m["format"]] for m in design.software["memories"].values()]
    bits = {f["bits"] for f in held if f["kind"] == "signed_integer"}
    return (min(bits), max(bits)) if bits else None


def tile_edge(design):
    return max(m["row_elements"] for m in design.software["memories"].values())


def longest_transfer(design):
    """The most narrow elements in one row of a move between host and local memory, or None without a data mover."""
    rows = [mover[way]["max_row_bytes"] for mover in design.software["transfers"].values() for way in ("load", "store")]
    return max(rows) * 8 // probe_types(design)[0] if rows else None


def inputs(call, bits, wide=None):
    """Full-range values that differ between slots, or the smallest value everywhere. A wide slot has ``wide`` bits.

    An input with room for every value of its type holds each one. Any other with some room holds both ends of the range,
    the values around zero, and as many values of ``bits`` bits as a quarter of its elements.
    """
    rng = np.random.default_rng(call.seed)
    slots = [(s.shape, wide if s.wide else bits) for s in call.slots() if s.role == "data"]
    if call.lowest:
        return [np.full(shape, -1 << (width - 1), f"int{width}") for shape, width in slots]

    def drawn(shape, width):
        low, high, size = -1 << (width - 1), 1 << (width - 1), math.prod(shape)
        if size < high - low:
            values, places = rng.integers(low, high, size=shape, dtype=f"int{width}"), rng.permutation(size)
            ends = low, high - 1, -1, 0, 1
            if size >= 4 * len(ends):
                values.flat[places[:len(ends)]] = ends
                near = places[len(ends):len(ends) + size // 4]
                values.flat[near] = rng.integers(-1 << (bits - 1), 1 << (bits - 1), size=near.size)
            return values
        return rng.permutation(np.resize(np.arange(low, high, dtype=f"int{width}"), size)).reshape(shape)

    return [drawn(*slot) for slot in slots]


def float_inputs(call, step):
    """Multiples of a quarter of ``step``, from beyond one end of the range [-1, 1) to beyond the other."""
    rng, limit = np.random.default_rng(call.seed), round(5 / step)
    return [np.asarray(rng.integers(-limit, limit, size=s.shape) / 4 * step, np.float32)
            for s in call.slots() if s.role == "data"]


def exact(actual, expected):
    return len(actual) == len(expected) and all(map(exact_words, actual, expected))


def classify_region(design, module, *, products=True):
    """Decode a whole program and name the region rows that admit it, or say why the decoder refused."""
    block = ir.entry_function(module).body.block
    try:
        regions = decode(design, block, products=products)
    except RegionRefused as error:
        return None, {"admitted": [], "refusal": error.code}
    counts = np.concatenate([np.bincount(r.linear.row, minlength=r.linear.rows) for r in regions])
    weights = np.concatenate([r.linear.weight for r in regions])
    scales = [r.scale for r in regions if r.scale is not None]
    return regions, {
        "admitted": matches(design, regions, [arg.type for arg in block.args]),
        "exit": "+".join(sorted({r.exit for r in regions})),
        "terms": [int(counts.min()), int(counts.max())],
        "weights": [int(weights.min()), int(weights.max())] if weights.size else [],
        "scales": sorted({float(s) for scale in scales for s in (scale.min(), scale.max())}),
        "offset": sorted({s for r in regions for s in _slopes_with_constant(r)}),
        "relu": any(r.relu for r in regions),
        "inputs": len(block.args),
        "plain": not counts.any() or all(map(_identity, regions)),
        "hidden": sorted(set(range(len(block.args))) - {i for r in regions for i in r.linear.inputs(len(block.args))}),
    }


def _slopes_with_constant(region):
    """The size of each factor that scales an input element in a row that also adds a constant."""
    linear = region.linear
    scale = np.broadcast_to(1.0 if region.scale is None else region.scale, linear.constant.shape)
    return np.abs(linear.weight * scale[linear.row])[linear.constant[linear.row] != 0].astype(float).tolist()


def _identity(region):
    """Whether the result holds the elements of one input unchanged and in order."""
    linear, order = region.linear, np.arange(region.linear.rows)
    return bool(np.array_equal(linear.row, order) and np.array_equal(linear.column, order) and not region.relu
                and (linear.operand == linear.operand[:1]).all() and (linear.weight == 1).all()
                and not linear.constant.any() and (region.scale is None or (region.scale == 1).all()))


def _stores(design):
    """Each local memory with its rows, the elements in one, and whether it holds sums."""
    formats = design.numerics["formats"]
    _, wide = probe_types(design)
    for name, memory in design.software["memories"].items():
        bits = formats[memory["format"]]["bits"]
        yield name, memory["bytes"] * 8 // (bits * memory["row_elements"]), memory["row_elements"], bits == wide


def _partial_bits(design):
    """The widths of the running sums that a multiply-accumulate array keeps."""
    formats = design.numerics["formats"]
    return {formats[r["partial_sum"]]["bits"] for r in design.numerics["reductions"].values()}


def _past(design, arrays, results):
    """The hardware limits that this program crosses: a store that one argument or result overfills, and a sum's width."""
    crossed = []
    for name, rows, width, sums in _stores(design):
        for role, held in [("result", results)] if sums else [("input", arrays)]:
            crossed += [f"{name}:{role}{i}" for i, a in enumerate(held)
                        if a.ndim and math.prod(a.shape[:-1]) * math.ceil(a.shape[-1] / width) > rows]
    peak = max((abs(int(e)) for a in results if a.dtype.kind == "i" and a.size for e in (a.min(), a.max())), default=0)
    return crossed + [f"partial_sum:{bits}" for bits in sorted(_partial_bits(design)) if peak >= 1 << (bits - 1)]


def _limit_calls(design, call):
    """Small versions of a probed call that may cross one hardware limit each, by one long axis.

    An operator that needs its other axes, like a convolution, gets only a longer first axis of its first input, and so
    does one whose other input would grow with that axis.
    """
    from merlin.testgen.support.registry import lengthened, resized, tile_axes

    narrow, _ = probe_types(design)
    axes = tile_axes(tile_edge(design))
    for bits in _partial_bits(design):
        for axis in axes:
            yield replace(resized(call, {axis: 1 << (bits - 1) - 2 * (narrow - 1)}), lowest=True)
    for _, rows, _, _ in _stores(design):
        for axis in axes:
            yield resized(call, dict.fromkeys(axes, 1) | {axis: rows + 1})
    for _, rows, width, sums in _stores(design):
        first = next((s.shape for s in call.slots() if s.role == "data" and len(s.shape) > 1), None)
        if first and not sums:
            yield lengthened(call, rows // (math.prod(first[1:-1]) * math.ceil(first[-1] / width)) + 1)


def _classify(design, module, sites, overload, form):
    """(regions, record) for the mapping that executes this call, else the reason that none does.

    Outside the ``wide`` form, a product of inputs is left to the matrix mapping.
    """
    regions, record = classify_region(design, module, products=form == "wide")
    if record["admitted"]:
        return regions, {"mapping": record["admitted"][0], **record}
    called = {s["site"] for s in sites if s["overload"] == overload}
    for found in discover(design, module)["regions"]:
        if called.intersection(found["original_sites"]):
            shapes = [arg.type.get_shape() for arg in ir.entry_function(module).body.block.args]
            return None, {"mapping": found["mapping"], "exit": found["exit"], "ranks": [len(s) for s in shapes],
                          "inputs": len(shapes), "direct": "direct_convolution" in found["parameters"]}
    return None, "region_refused:" + record.get("refusal", "no_row_admits")


def program(call, narrow, compute, form="raw"):
    """The program that makes this call in one of five forms, and its inputs.

    ``raw`` reads narrow integers and returns integers, ``returned`` reads ``compute`` integers and returns what
    PyTorch does, and ``boundary`` reads and returns floats that stand for narrow integers. ``wide`` reads ``compute``
    integers in the wide slots and narrow ones in the others, and returns what PyTorch does. ``clamped`` reads the same
    and returns narrow integers. Its narrow inputs are small enough that a tenth of the results are not clamped.
    """
    import torch

    from merlin.testgen.support.registry import Clamped, FloatBoundary, Program, Typed

    if form == "clamped":
        model, limits = Clamped(call, narrow, compute), torch.iinfo(narrow)
        arrays = inputs(call, limits.bits, torch.iinfo(compute).bits)
        for shift in range(limits.bits):
            smaller = [a >> shift if a.dtype.itemsize * 8 == limits.bits else a for a in arrays]
            results = torch.cat([r.flatten() for r in model.results(*map(torch.from_numpy, smaller))])
            if ((results > limits.min) & (results < limits.max)).float().mean() >= 0.1:
                return model, smaller
        return model, arrays
    if compute == torch.bool:
        return Typed(call), [a < 0 for a in inputs(call, *[torch.iinfo(narrow).bits] * 2)]
    if form == "wide":
        return Typed(call), inputs(call, torch.iinfo(narrow).bits, torch.iinfo(compute).bits)
    if form == "boundary":
        model = FloatBoundary(call, narrow)
        return model, float_inputs(call, model.step)
    if form == "returned":
        return Typed(call), inputs(call, torch.iinfo(compute).bits)
    return Program(call, narrow, compute), inputs(call, torch.iinfo(narrow).bits)


def eager(model, args):
    """What PyTorch returns, and how it was computed.

    A call without an integer kernel runs in binary64, which adds and multiplies integers below 2**53 exactly.
    """
    import torch

    from merlin.testgen.support.registry import Program, accept

    with torch.no_grad():
        try:
            result = model(*args)
            return [v.numpy() for v in (result if isinstance(result, tuple) else (result,))], "pytorch_eager"
        except RuntimeError:
            if not isinstance(model, Program) or model.compute.is_floating_point:
                raise
            wide = [v.numpy() for v in Program(model.call, model.narrow, torch.float64).results(*args)]
            types = [str(dtype).removeprefix("torch.") for _, dtype in
                     accept(model.call, (model.compute,), Counter())[model.compute]]
            results = [v.astype(dtype) for v, dtype in zip(wide, types, strict=True)]
            if not all(np.abs(v).max(initial=0) < 2.0**53 and np.array_equal(v, r) for v, r in zip(wide, results, strict=True)):
                raise
            return results, "pytorch_eager_binary64"


def attempt(design, call, narrow, compute, held, *, form="raw", record=None):
    """Import one call and classify it. Returns a record, or the reason for the first stage that refused it.

    With a ``record`` of the same computation, only the values are checked.
    """
    import torch
    from m2m.api import convert

    stage = "eager"
    try:
        model, arrays = program(call, narrow, compute, form)
        args = tuple(torch.from_numpy(a.copy()) for a in arrays)
        results, source = eager(model, args)
        if form == "raw" and compute.is_floating_point and not all(torch.isfinite(v).all() for v in model.results(*args)):
            return "nonfinite_result"
        if form == "raw" and (foreign := {str(v.dtype) for v in results} - _result_types(held)):
            return "result_type:" + "+".join(sorted(foreign))
        stage = "export"
        exported = torch.export.export(model, args)
        if source == "pytorch_eager":
            exported.module()(*args)
        converted = convert(exported, args)
        if converted.opaque_calls:
            return "frontend_opaque:" + "+".join(sorted(converted.opaque_calls))
        converted.module.verify()
        if foreign := {str(v.type.element_type) for _, v in tensor_values(converted.module)} - ALLOWED_ELEMENTS:
            return "frontend_refused:" + "+".join(sorted(foreign))
        regions = None
        if record is None:
            stage = "discovery"
            regions, record = _classify(design, converted.module, converted.original_aten_sites, call.overload, form)
            if isinstance(record, str):
                return record
        stage = "mlir_execution"
        if not exact(observed := reference.evaluate(converted.module, arrays), results):
            return "mlir_numerical_mismatch" + ":zero_sign" * all(map(np.array_equal, observed, results))
        if regions is not None and not exact(region_reference(design, regions, arrays), results):
            return "reference_numerical_mismatch"
        written = [*sorted({op.name for op in converted.module.walk()}), *(str(a.dtype) for a in arrays), "->",
                   *(str(r.dtype) for r in results)]
        rows = [a.shape[-1] for a in (*arrays, *results) if a.size and a.ndim]
        return record | {"form": form, "past": _past(design, arrays, results),
                         "long": max(rows, default=0) > (longest_transfer(design) or math.inf), "written_as": " ".join(written),
                         "single": tuple(slot.shape[-1] == 1 for slot in call.slots() if slot.shape),
                         "small": 0 < max((n for a in (*arrays, *results) for n in a.shape), default=0) <= tile_edge(design)}
    except Exception as error:
        return f"{stage}_refused:{type(error).__name__}"


def _result_types(held):
    """The types a program may return. PyTorch adds narrow integers in int64 unless the call names a type."""
    return {str(t).removeprefix("torch.") for t in held} | {"int64"}


def rounded(record):
    """Whether a scale of this computation is no power of two."""
    return any(abs(math.frexp(scale)[0]) != 0.5 for scale in record.get("scales", ()))


def _rounds_twice(record):
    """Whether a wide element's product is rounded before a number is added. No row and no known lowering computes that."""
    return bool(set(record["offset"]) - {1})


def _float_forms(design, narrow, wide, found):
    """The float forms of the calls that compute one float from one input element.

    The rounded form shows which mapping scales the element. PyTorch itself returns the unrounded float. The sum of a wide
    element and a number has other steps for each size of the number, so a fraction above one, a huge one, and one just past
    and one far past the element's type are tried too, and so is a factor on the element.
    """
    import torch

    from merlin.testgen.support.registry import CLASSES, FACTORS, accept, elements, extremes, rescaled

    number, huge = CLASSES[-1], extremes(torch.iinfo(wide).bits)[-1] + 0.5
    sizes = (number + 0.1, huge, -4 * huge, 1000 * huge)
    for call, compute, record in found:
        if compute != torch.float32 or max(record.get("terms", (2,))) != 1:
            continue
        typed = [t for t, signature in accept(call, (narrow, wide), Counter()).items()
                 if [dtype for _, dtype in signature] == [torch.float32]]
        trials = [(call, form, dtype, record) for form, dtype in [("returned", t) for t in typed] + [("boundary", compute)] * bool(typed)]
        if record["offset"] and wide in typed and record.get("scalar", ())[1:] == (number,):
            trials += [(other, "returned", wide, record | {"scalar": (name, scalar)})
                       for name, scalar, other in rescaled(call, sizes) if name == record["scalar"][0]]
            for name, scalar, other in rescaled(call, FACTORS[1:2]):
                factored = attempt(design, other, narrow, compute, (narrow, wide))
                if not isinstance(factored, str) and _rounds_twice(factored):
                    trials.append((other, "returned", wide, factored | {"scalar": (name, scalar)}))
        for trial, form, dtype, known in trials:
            if elements(trial, dtype) > LARGEST_FLOAT // 2:
                continue
            for seed in range(trial.seed, trial.seed + 3):
                trial = replace(trial, seed=seed)
                result = attempt(design, trial, narrow, dtype, (narrow, wide), form=form, record=known)
                if result != "mlir_numerical_mismatch:zero_sign":
                    break
            if not isinstance(result, str):
                yield trial, dtype, result | {"host_only": "rounds_twice"} if dtype == wide and _rounds_twice(known) else result


def _screen(config, overload):
    from merlin.testgen.support.registry import probe_shapes, screen

    tile, types, results = config
    return screen(overload, probe_shapes(tile), types, results)


def _probe(design, types, item):
    """Try the calls of one overload every way until enough have a mapping or their kind keeps being refused.

    A plain call returns its input unchanged or reads none. Enough means two calls that are not plain, that read every
    input, and that together show two kinds of computation. From then on, only calls of another rank are tried. The most
    telling call is tried again with arguments that a lowering cannot ignore or swap, with each option on its own, with a
    row longer than one transfer, with fewer elements than a local row, with wide inputs, with sums of one product, and with
    each class of scalar.
    """
    import torch

    from merlin.testgen.support.registry import CLASSES, accept, extremes, rescaled, resized, tile_axes, widened

    _, calls = item
    narrow, wide, _ = types
    found, reasons, refused, tried, left = [], Counter(), Counter(), 0, {}

    def tried_as(call, compute, form, why):
        result = attempt(design, call, narrow, compute, (narrow, wide), form=form)
        if isinstance(result, str):
            if compute != torch.bool:
                left.setdefault(result, (call, compute, form))
            reasons[f"{result}:{why}"] += 1
            return []
        return [(call, compute, result)]

    for call in sorted(calls, key=lambda call: any(slot.role != "data" for slot in call.slots())):
        told = [(c, _kind(record)) for c, _, record in found if not (record.get("plain") or record.get("hidden"))]
        if tried == PROBED:
            break
        if (told and all(len(set(column)) >= WITNESSES for column in zip(*told, strict=True))
                and call.rank() in {c.rank() for c, _ in told}):
            continue
        tried += bool(found)
        roles = tuple(slot.role for slot in call.slots())
        for compute in accept(call, types, Counter()):
            if refused[compute, roles] >= REFUSED_IMPORTS:
                continue
            result = attempt(design, call, narrow, compute, (narrow, wide))
            if isinstance(result, str):
                left.setdefault(result, (call, compute, "raw"))
                reasons[result] += 1
                refused[compute, roles] += not (call.source.startswith("aten.")
                                                or result.startswith(("eager", "nonfinite", "result_type")))
            else:
                found.append((call, compute, result))
    found.sort(key=lambda witness: (witness[2].get("plain", False), bool(witness[2].get("hidden")), witness[2]["small"],
                                    sum(1 in slot.shape for slot in witness[0].slots()), -_kind(witness[2])[-1]))
    told = _tell_apart(design, types, found[0][0], reasons) if found else []
    if told and told[0][2].get("plain"):  # A first power returns its input, and a third one does not.
        told += _tell_apart(design, types, told[0][0], reasons)
    first = found[0][0] if found else None
    for scalars in (CLASSES, *zip(extremes(probe_types(design)[1]))) if found else ():
        for name, scalar, call in rescaled(first, scalars):
            for compute in accept(call, types, Counter()):
                found += [(call, compute, record | {"scalar" if scalars is CLASSES else "extreme": (name, scalar)})
                          for _, _, record in tried_as(call, compute, "raw", f"{name}={scalar}")]
    typed = []
    for call in widened(first, (wide, narrow)) if found else ():
        typed += tried_as(call, wide, "wide", "wide") + tried_as(call, torch.bool, "wide", "bool")
    if found and (first, narrow) not in [witness[:2] for witness in found]:
        typed += tried_as(first, narrow, "wide", "narrow")
    edge, products = tile_edge(design), []
    if any(max(record.get("terms", (0,))) > 2 for _, _, record in typed):  # One product is no sum: a lowering may differ.
        telling = told[0][0] if told else first
        for call, compute in [(telling, narrow), *((call, wide) for call in widened(telling, (wide, narrow)))]:
            for axis in tile_axes(edge):
                products += [(*witness, record | {"product": True}) for *witness, record in
                             tried_as(resized(call, {axis: 1}), compute, "wide", "product")
                             if max(record.get("terms", (3,))) <= 2]
    clamped = []
    for call in (first, *widened(first)) if found else ():
        clamped += tried_as(call, wide, "clamped", "clamped")
    small = []
    for witnesses in (typed, found):
        if small and not _kind(small[0][2])[-1]:
            break
        for call, compute, record in witnesses:
            call = resized(call, dict(zip(tile_axes(edge), (edge // 3, edge // 5, edge // 4), strict=True)))
            if tiny := [w for w in tried_as(call, compute, record["form"], "small") if w[2]["small"]]:
                small += tiny
                break
    options = _options(design, types, [call for call, _, _ in [*told, *found]], reasons)
    found = [*told, *found, *options, *typed, *products, *clamped, *small, *_lengthened(design, types, [*told, *found], reasons),
             *_lengthened(design, types, typed, reasons)]
    return [*found, *_float_forms(design, narrow, wide, found)], reasons, left


def _tell_apart(design, types, call, reasons):
    """The first way of running this call with telling integers in every argument, or else in one argument at a time.

    One argument can rule out a direct window, as groups do. Then the others are also told apart without it.
    """
    from merlin.testgen.support.registry import accept, changed, resolve, runs, told_apart

    narrow, wide, _ = types
    found, shown = [], set()
    for only in (None, *(argument.name for argument in resolve(call.overload)._schema.arguments), "shape"):
        apart = told_apart(call, lambda c: runs(c, types), only=only) if only not in shown else call
        names = changed(call, apart)
        for compute in accept(apart, types, Counter()) if names else ():
            result = attempt(design, apart, narrow, compute, (narrow, wide))
            if not isinstance(result, str):
                found.append((apart, compute, result | {"told": names}))
                shown.update(names)
                break
            reasons[f"{result}:{only or 'every argument'}"] += 1
    if found and found[0][2].get("direct") is False:
        _, compute, record = found[0]
        for name in record["told"]:
            apart = told_apart(call, lambda c: runs(c, types) and name not in changed(call, c))
            result = (attempt(design, apart, narrow, compute, (narrow, wide)) if (names := changed(call, apart))
                      else "nothing_told")
            if not isinstance(result, str) and result.get("direct"):
                found.append((apart, compute, result | {"told": names}))
                break
    return found


def _options(design, types, calls, reasons):
    """For each option the first of these calls that has a mapping and another result once the option has its other value.

    One argument can switch another one off, as a given divisor does with a flag that says how to count. So the calls
    found here are tried too, and calls with an axis one longer.
    """
    from merlin.testgen.support.registry import accept, longer, optioned

    narrow, wide, _ = types
    found, names, pending = {}, {name for call in calls[:1] for name, _ in optioned(call, narrow)}, calls[:OPTION_CALLS]
    pending += [other for call in pending for other in (*longer(call), *(trial for _, trial in optioned(call, narrow)))]
    while pending and names - found.keys():
        call = pending.pop(0)
        for name, trial in optioned(call, narrow):
            for compute in accept(trial, types, Counter()) if name not in found else ():
                if not _differ(call, trial, narrow, compute):
                    reasons[f"same_result:{name}"] += 1
                    continue
                result = attempt(design, trial, narrow, compute, (narrow, wide))
                if not isinstance(result, str):
                    found[name] = trial, compute, result | {"option": name}
                    pending.insert(0, trial)
                    break
                reasons[f"{result}:{name}"] += 1
    return list(found.values())


def _differ(call, other, narrow, compute):
    """Whether PyTorch gives the two calls different results on the same inputs."""
    import torch

    if [slot.shape for slot in call.slots()] != [slot.shape for slot in other.slots()]:
        return True
    try:
        one, two = (eager(model, tuple(map(torch.from_numpy, arrays)))[0]
                    for model, arrays in (program(c, narrow, compute) for c in (call, other)))
    except Exception:
        return False
    return not exact(one, two)


def _lengthened(design, types, witnesses, reasons):
    """The first witness that still has a mapping with an axis so long that one transfer cannot move a row."""
    from merlin.testgen.support.registry import WORKLOAD_ELEMENTS, resized

    narrow, wide, _ = types
    longest = longest_transfer(design)
    for call, compute, record in witnesses[:WITNESSES] if longest else ():
        for size in sorted({slot.shape[-1] for slot in call.slots() if slot.shape}):
            longer = resized(call, {size: longest + size})
            if sum(math.prod(slot.shape) for slot in longer.slots()) > WORKLOAD_ELEMENTS:
                continue
            result = attempt(design, longer, narrow, compute, (narrow, wide), form=record["form"])
            if isinstance(result, str):
                reasons[f"{result}:long"] += 1
            elif result["long"]:
                return [(longer, compute, result | {k: record[k] for k in ("told",) if k in record})]
    return []


def _probe_empty(design, types, call):
    """The witnesses of this call with an empty input. PyTorch crashes on some, so they run apart from other calls."""
    from merlin.testgen.support.registry import accept, emptied

    narrow, wide, _ = types
    found = []
    for empty in emptied(call):
        for compute in accept(empty, types, Counter()):
            result = attempt(design, empty, narrow, compute, (narrow, wide))
            if not isinstance(result, str):
                found.append((empty, compute, result | {"empty": True}))
                break
    return found


def _kind(record):
    """The mapping, its exit, and whether one result element combines several input elements."""
    return record["mapping"], record["exit"], max(record.get("terms", (2,))) > 1


def isolated(function, items, jobs, timeout=TIMEOUT_S):
    """Map in worker processes.

    An item that kills or stalls its worker, or needs too much memory, yields ``"worker_lost"`` instead of a result.
    """
    context = multiprocessing.get_context("spawn")
    results, pending, live = [None] * len(items), list(enumerate(items))[::-1], {}

    def feed(worker=None):
        if not pending:
            if worker:
                worker[1].send(None)
                worker[0].join()
            return
        if worker is None:
            ours, theirs = context.Pipe()
            process = context.Process(target=_serve, args=(function, theirs), daemon=True)
            process.start()
            theirs.close()
            worker = process, ours
        index, item = pending.pop()
        worker[1].send((item,))
        live[worker[1]] = worker[0], index, None

    for _ in range(jobs):
        feed()
    while live:
        for pipe in connection.wait(live, timeout=1):
            process, index, _ = live.pop(pipe)
            try:
                state, value = pipe.recv()
            except EOFError:
                process.join()
                results[index] = "worker_lost"
                feed()
            else:
                if state == "started":
                    live[pipe] = process, index, time.monotonic()
                    continue
                if state == "raised":
                    raise RuntimeError(f"{items[index]}: {value}")
                results[index] = value
                feed((process, pipe))
        for pipe, (process, index, since) in list(live.items()):
            if since is not None and time.monotonic() - since > timeout:
                process.kill()
                process.join()
                del live[pipe]
                results[index] = "worker_lost"
                feed()
    return results


def _serve(function, pipe):
    import torch

    resource.setrlimit(resource.RLIMIT_DATA, (MEMORY_BYTES, MEMORY_BYTES))
    os.dup2(os.open(os.devnull, os.O_WRONLY), 2)  # PyTorch prints a native warning for most probed calls.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)  # Fills uninitialized results with NaN.
    warnings.simplefilter("ignore")
    for item, in iter(pipe.recv, None):
        with cpu_pool.slot(label="operator search"):
            pipe.send(("started", None))
            try:
                reply = "done", function(item)
            except MemoryError:
                reply = "done", "worker_lost"
            except Exception:
                reply = "raised", traceback.format_exc()
        pipe.send(reply)


def search(design, overloads=None, *, jobs=None, sites=()):
    """Find witnesses for each overload, by default for the whole registry, and for the calls at workload ``sites``.

    Returns ``{overload: {"witnesses": [(call, compute, record)], "reasons": {reason: count}, "refused": {reason: (call,
    compute, form)}}}``. The last has the first plain, rescaled, wide or small call refused for each reason.
    A search of some overloads can miss arguments that only the gradient of an omitted one supplies.
    """
    import torch

    from merlin.testgen.support.registry import functional_schemas, join_traced, workload_calls

    if overloads is None:
        _, overloads, _ = functional_schemas()
    jobs = jobs or cpu_pool.capacity()
    bits = probe_types(design)
    if bits is None or not (design.software["mappings"] or design.software.get("region_mappings")):
        return {}
    narrow, wide = (getattr(torch, f"int{b}") for b in bits)
    types = (narrow, wide, torch.float32)
    screened = isolated(partial(_screen, (tile_edge(design), types, (wide,))), overloads, jobs)
    outcomes = {o: {"witnesses": [], "reasons": Counter({s: 1} if isinstance(s, str) else s.refusals), "refused": {}}
                for o, s in zip(overloads, screened, strict=True)}
    calls = join_traced({o: s for o, s in zip(overloads, screened, strict=True) if not isinstance(s, str)})
    probe = partial(_probe, design, types)
    items = [(o, c) for o, c in calls.items() if c]
    items += [(call.overload, [call]) for call in workload_calls(sites)[0] if call.overload in outcomes]
    retry = []
    for (overload, tried), result in zip(items, isolated(probe, items, jobs), strict=True):
        if isinstance(result, str):
            retry += [(overload, [call]) for call in tried]
        else:
            _merge(outcomes[overload], result)
    for (overload, _), result in zip(retry, isolated(probe, retry, jobs), strict=True):
        _merge(outcomes[overload], ([], Counter({result: 1}), {}) if isinstance(result, str) else result)
    matched = [(o, next(call for call, _, record in found["witnesses"] if "told" not in record))
               for o, found in outcomes.items() if found["witnesses"]]
    emptied = isolated(partial(_probe_empty, design, types), [call for _, call in matched], jobs)
    for (overload, _), result in zip(matched, emptied, strict=True):
        if isinstance(result, str):
            outcomes[overload]["reasons"][f"{result}:empty"] += 1
        else:
            outcomes[overload]["witnesses"] += result
    return outcomes


def limit_witnesses(design, found):
    """For each mapping and exit, the ways that the first probed call able to crosses a hardware limit.

    A call that returns a float it had to round is a group of its own for each input type.

    An operator with a tile mapping holds an operand in local memory, so each one of these crosses the limits itself, and
    so does each direct window.
    PyTorch crashes on some longer calls, so they run apart, and a group that lost its worker is tried again call by call.
    Returns the witnesses, and the calls whose worker was lost then too.
    """
    groups = {}
    for call, compute, record in found:
        tiled = (call.overload, record.get("direct", False)) if record["mapping"] in design.software["mappings"] else None
        whole = record if (record.get("form") in ("returned", "boundary") and rounded(record)
                           and "extreme" not in record) else None
        if call.source != "workload" and "empty" not in record:
            groups.setdefault((record["mapping"], record["exit"], tiled, whole and (record["form"], str(compute))), []).append((call, compute, whole))
    run = partial(isolated, partial(_crossings, design), jobs=cpu_pool.capacity(), timeout=300)
    witnesses, lost = [], []
    for (key, calls), result in zip(groups.items(), run(list(groups.items())), strict=True):
        for call, one in zip(calls, run([(key, [call]) for call in calls])) if isinstance(result, str) else [(None, result)]:
            if isinstance(one, str):
                lost.append(str(call[0]))
                continue
            crossed, found = one
            witnesses += found
            if crossed:
                break
    return witnesses, lost


def large_witnesses(design, found):
    """The calls with the most scales and weights, grown to over half of the largest drawn call of their form.

    A compiler may treat a program of that size in another way than a small one. There is one for each region mapping,
    exit and form that a draw uses, and one more if the form also computes in floats. A float form has one for each type.
    Returns the witnesses, and the first call of each group whose worker was lost.
    """
    groups = {}
    for call, compute, record in found:
        if ("terms" in record and call.source != "workload" and record["form"] in DRAWN_FORMS + FLOAT_FORMS
                and not record.keys() & {"empty", "extreme", "host_only"}):
            kind = str(compute) if record["form"] in FLOAT_FORMS else compute.is_floating_point
            group = record["mapping"], record["exit"], record["form"], kind
            groups.setdefault(group, []).append((call, compute, record | {"large": kind}))
    for calls in groups.values():
        calls.sort(key=lambda witness: -len(witness[2]["scales"]) - len(set(witness[2]["weights"])))
    results = isolated(partial(_grown, design), list(groups.values()), cpu_pool.capacity(), timeout=300)
    lost = [str(calls[0][0]) for calls, result in zip(groups.values(), results, strict=True) if result == "worker_lost"]
    return [result for result in results if isinstance(result, tuple)], lost


def _grown(design, calls):
    """The first of these calls that computes the same way with one axis grown to over half of its form's largest call."""
    import torch

    from merlin.testgen.support.registry import elements, resized, tile_axes

    narrow, wide = (getattr(torch, f"int{b}") for b in probe_types(design))
    for call, compute, record in calls[:PROBED]:
        in_floats = record["form"] in FLOAT_FORMS
        largest = LARGEST_FLOAT if in_floats else LARGEST
        for axis in tile_axes(tile_edge(design)):
            factor, large = 1, call
            while 0 < elements(large, compute) <= largest // 2 and factor < largest:
                factor += max(1, factor // 8)
                large = resized(call, {axis: axis * factor})
            if not largest // 2 < elements(large, compute) <= largest:
                continue
            known = attempt(design, large, narrow, torch.float32, (narrow, wide)) if in_floats else None
            result = known if isinstance(known, str) else attempt(
                design, large, narrow, compute, (narrow, wide), form=record["form"], record=known)
            if not isinstance(result, str) and (result["mapping"], result["exit"]) == (record["mapping"], record["exit"]):
                return large, compute, result | {"large": record["large"]}
    return "no_large_call"


def _crossings(design, group):
    """Whether a call of this group crosses its own limit, and the longer versions of the calls up to the first that does,
    each past a hardware limit."""
    import torch

    from merlin.testgen.support.registry import elements

    (*mapped, tiled, _), calls = group
    narrow, wide = (getattr(torch, f"int{b}") for b in probe_types(design))
    found, crossed = [], False
    for call, compute, whole in calls:
        for limited in _limit_calls(design, call):
            if not 0 < elements(limited, compute) <= LIMIT_ELEMENTS:
                continue
            result = attempt(design, limited, narrow, compute, (narrow, wide), form=whole["form"] if whole else "raw",
                             record=whole)
            if not isinstance(result, str) and result["past"] and [result["mapping"], result["exit"]] == mapped:
                crossed |= not tiled or any(":input" in limit for limit in result["past"])
                found.append((limited, compute, result | {"tiled": tiled}))
        if crossed:
            break
    return crossed, found


def fresh_draws(design, outcomes, seed, jobs):
    """Random calls of every matched overload, and why others were not kept, as ``{reason: {overload: count}}``.

    The same seed gives the same calls.
    """
    items = [(overload, outcome["witnesses"]) for overload, outcome in outcomes.items() if outcome["witnesses"]]
    results = isolated(partial(_draw, design, seed), items, jobs or cpu_pool.capacity(), timeout=300)
    if lost := [overload for (overload, _), result in zip(items, results, strict=True) if isinstance(result, str)]:
        raise RuntimeError("the draw lost its worker on " + ", ".join(lost))
    refused = {}
    for (overload, _), (_, reasons) in zip(items, results, strict=True):
        for reason, count in reasons.items():
            refused.setdefault(reason, {})[overload] = count
    return [witness for found, _ in results for witness in found], refused


def _draw(design, seed, item):
    import torch

    from merlin.testgen.support.registry import drawn, elements, runs, told_apart

    overload, witnesses = item
    empty = [witness for witness in witnesses if "empty" in witness[2]]
    full = [witness for witness in witnesses
            if witness[2]["form"] in DRAWN_FORMS and not witness[2].keys() & {"empty", "extreme"}]
    full = [witness for witness in full if not witness[2]["small"]] or full
    rng, found, reasons = random.Random(f"{seed}/{overload}"), [], Counter()
    narrow, wide = (getattr(torch, f"int{b}") for b in probe_types(design))
    for pool, wanted in ((full, DRAWN), (empty, 1)):
        made = []
        for _ in range(DRAWN_TRIES if pool else 0):
            call, compute, record = rng.choice(pool)
            call = drawn(call, rng, tile_edge(design), longest_transfer(design))
            if rng.random() < 0.5:
                call = replace(told_apart(call, lambda c: runs(c, (narrow, wide, torch.float32)), rng), source="draw")
            result = (attempt(design, call, narrow, compute, (narrow, wide), form=record["form"])
                      if elements(call, compute) <= LARGEST else "too_large")
            if not isinstance(result, str) and result.get("hidden") and not record.get("hidden"):
                result = "input_not_read"
            if isinstance(result, str):
                reasons[result] += 1
            else:
                made.append((call, compute, result))
            if len(made) == wanted:
                break
        reasons["too_few_calls"] += bool(pool) and wanted - len(made)
        found += made
    return [*found, *_float_forms(design, narrow, wide, found)], +reasons


def _merge(outcome, result):
    found, reasons, refused = result
    outcome["witnesses"] += found
    outcome["reasons"] += reasons
    outcome["refused"] = refused | outcome["refused"]
