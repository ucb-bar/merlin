"""Which modules test the operations that a design declares.

The operations come from ``merlin.testgen.qualification.operations.catalog``: the mappings that the compiler can place, with
their instructions, and the forms of the ISA with what they compute. The calls of a module come from running it once. ``CALLS``
joins the two: it has the PyTorch calls that each operation of a contract or an effect computes by itself. So a new operation in
a specification selects its modules. ``SAME`` has other names for the same operations. ``SUPPORT`` has the effects that only move
numbers, or start or finish another operation; no call stands for them.

An instruction that computes something, and that no mapping offers to the compiler, shows up in ``unmapped``. A form whose effect
the specification leaves open shows up in ``undescribed``.

Adapted from Graham Anderson, feat/compiler-from-spec at 14cb00f0ff.
"""

from __future__ import annotations

import inspect
from collections import Counter

import torch
from torch.overrides import TorchFunctionMode

from merlin.contracts.applications import accepted_device_error
from merlin.contracts.numerics.elementwise import MAX_POOL, SUM

from .formats import POOLED, PRODUCTS, TURNED
from .sizes import AXES, usual

CALLS = {
    "matmul": PRODUCTS,
    "add": {"add"}, "subtract": {"sub"}, "multiply": {"mul", "square"},
    "maximum": {"maximum", "relu", "clamp_min"}, "minimum": {"minimum"},
    "relu": {"relu"}, "exp": {"exp"}, "exp2": {"exp2"}, "log2": {"log2"}, "reciprocal": {"reciprocal"}, "square": {"square"},
    "cube": {"cube"}, "sqrt": {"sqrt"}, "rsqrt": {"rsqrt"}, "tanh": {"tanh"}, "sin": {"sin"}, "cos": {"cos"},
    "row_max_total_broadcast": {"amax"}, "row_sum_f32_tree_broadcast": {"sum"}, "transpose_e4m3": TURNED,
    MAX_POOL: POOLED, SUM: {SUM},
}
SAME = {"sub": "subtract", "mul": "multiply", "adds": "add", "muls": "multiply", "clear_negative_bf16": "relu", "pool": MAX_POOL,
        "block_scaled_matmul": "matmul", "transpose": "transpose_e4m3", "row_max": "row_max_total_broadcast",
        "row_sum": "row_sum_f32_tree_broadcast"}
REFLECTED = {"radd": "add", "iadd": "add", "rsub": "sub", "isub": "sub", "rmul": "mul", "imul": "mul"}
SUPPORT = {"move", "config", "rescale", "seed_fp8", "narrow_fp8", "fill_all", "fill_row", "fill_col", "fill_one"}


def _operation(name):
    return SAME.get(name, name)


class _Calls(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.names = set()

    def __torch_function__(self, call, types, args=(), kwargs=None):
        name = getattr(call, "__name__", "").partition(".")[0].strip("_")
        if name == "pow" and len(args) > 1 and args[1] in (2, 3):
            name = {2: "square", 3: "cube"}[int(args[1])]
        self.names.add(REFLECTED.get(name, name))
        return call(*args, **(kwargs or {}))


def calls(example, mkn):
    """The PyTorch functions that a module calls, or the operations that it says it computes with several of them."""
    from .library import instantiate

    if example.computes:
        return set(example.computes)

    sizes = dict(zip(AXES, mkn, strict=True)) if example.sweep else usual(max(mkn))
    module, inputs = instantiate(example, sizes, seed=0)
    with torch.no_grad(), _Calls() as seen:
        module(*inputs)
    return seen.names


def lanes(example, row, mkn):
    """The sizes at which every tensor of a module lies in one tile of a vector operation. None if the usual ones do."""
    if example.sweep or row["family"] != "elementwise" or len(row["geometry"] or ()) != 2:
        return None
    rows, columns = row["geometry"]
    tile, now = {"tokens": min(rows, max(mkn)), "width": columns, "hidden": columns}, usual(max(mkn))
    used = {"tokens", "width"} | tile.keys() & inspect.signature(example.module).parameters
    return tile if any(now[name] > tile[name] for name in used) else None


def scope(design, table, examples, mkn, excluded):
    """Every mapping with the modules that call for it, and every module with the mappings that it calls for. ``sizes`` has the
    further sizes of a module, one tile of each vector operation that it calls for."""
    called = {name: calls(example, mkn) for name, example in examples.items()}
    operations, modules, sizes = {}, {name: [] for name in examples}, {}
    for mapping, row in table["mappings"].items():
        wanted = set().union(*(CALLS.get(_operation(name), ()) for name in row["operations"]))
        users = sorted(name for name, found in called.items() if wanted & found)
        entry = operations[mapping] = {"family": row["family"], "operations": list(row["operations"]),
                                       "instructions": sorted(set(row["instructions"])), "modules": users}
        if mapping in excluded:
            entry["excluded"] = excluded[mapping]
            continue
        if row["family"] == "product" and row["formats"]["operand"]["kind"] == "floating" and (
                accepted_device_error(design, mapping) is None):
            entry["excluded"] = "app.py declares no error limit for a floating product"
            continue
        for name in users:
            modules[name].append(mapping)
            if (tile := lanes(examples[name], row, mkn)) and tile not in sizes.setdefault(name, []):
                sizes[name].append(tile)
    covered = {_operation(name) for row in table["mappings"].values() for name in row["operations"]}
    unmapped, undescribed = {}, []
    for key, form in table["forms"].items():
        if form["availability"] != "available" or form.get("scalar"):
            continue
        effects = {_operation(name) for name in form["effects"]} - SUPPORT
        if "unknown" in effects or not form["effects"]:
            undescribed.append(key)
        if (not form["mappings"] or len(effects) > 1) and (missing := sorted(effects - covered - {"unknown"})):
            unmapped[key] = missing
    return {"mappings": operations, "modules": modules, "sizes": sizes, "unmapped": unmapped, "undescribed": undescribed}


def coverage(found, results):
    """What the checked programs did with every mapping. ``results`` has the program rows and the checked names of each run."""
    placed, offered, failed, runs = Counter(), Counter(), Counter(), {}
    for run, (rows, checked) in results.items():
        for name, row in rows.items():
            for mapping in row.get("candidates", ()):
                (offered if name in checked else failed)[mapping] += 1
            if name in checked:
                placed.update(row.get("placements", {}))
                for mapping in row.get("placements", {}):
                    runs.setdefault(mapping, []).append(run)
    report = {}
    for mapping, row in found["mappings"].items():
        if "excluded" in row:
            status = {"status": "excluded", "reason": row["excluded"]}
        elif placed[mapping]:
            status = {"status": "placed", "dispatches": placed[mapping], "placed_in": runs[mapping]}
        elif offered[mapping]:
            status = {"status": "offered", "reason": "a legal region, but placement chose another mapping"}
        elif failed[mapping]:
            status = {"status": "failed", "reason": "only programs that did not pass have a region for it"}
        elif row["modules"]:
            status = {"status": "unmatched",
                      "reason": "modules call for it, but no program has a region with its arithmetic and shape"}
        else:
            status = {"status": "untested", "reason": "no module calls for it"}
        report[mapping] = {**row, **status}
    return report
