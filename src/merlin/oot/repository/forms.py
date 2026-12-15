"""Dispatch forms: which ``merlin_iface`` dispatches a target compiler says it lowers.

A repository whose input is ``merlin_iface`` lists its forms under ``accepts`` in
``merlin-oot.json``. Merlin refuses to hand it a dispatch of any other form
(:func:`merlin.oot.repository.hooks.admit_forms`), and the probe and ``merlin oot run`` draw
programs of every listed form. A form is ``dispatch`` followed by the features it
uses, in this order:

=========  ===================================================================
batched    the products are rank 3, with equal batch dimensions
shared     multiple products in one dispatch sharing an operand, with independent commits
bias       the product preloads an ``i32`` bias, one per column
relu       the commit applies ``relu`` in ``i32``
scale      the commit scales in ``f32``, rounds half to even, clamps, narrows to ``i8``
=========  ===================================================================

``dispatch`` is a bare 2-D product committed in ``i32``; ``dispatch_bias_relu_scale``
absorbs a whole quantized epilogue. Which form a model's dispatches take is decided
when Merlin lowers it: legality from the design description, the choice among legal
alternatives from the repository's plan (``global-opt/plan.json``). The semantics are
``merlin.compiler.interface`` and ``merlin.verification.interface``.
"""

from __future__ import annotations

import random
from typing import Any

FEATURES = ("batched", "shared", "bias", "relu", "scale")
PREFIX = "dispatch"
DIALECT = "merlin_iface"


class FormError(ValueError):
    pass


def parse_form(name: str) -> frozenset[str]:
    """The features of a form name; raises :class:`FormError` for a name outside the grammar."""
    if name == "dispatch_tile":
        return frozenset({"tile"})
    head, *features = name.split("_")
    if head != PREFIX or any(f not in FEATURES for f in features) or len(set(features)) != len(features):
        raise FormError(f"{name!r} is not a dispatch form: dispatch[_feature...] with features from {FEATURES}")
    if features != sorted(features, key=FEATURES.index):
        raise FormError(f"{name!r}: list features in the order {FEATURES}")
    if "shared" in features and "bias" in features:
        raise FormError(f"{name!r}: shared bias is not a supported dispatch form")
    return frozenset(features)


def form_name(features: set[str] | frozenset[str]) -> str:
    return "_".join([PREFIX, *(f for f in FEATURES if f in features)])


def region_form(region: dict[str, Any]) -> str:
    """The form that materializing a discovered region will produce."""
    params = region["parameters"]
    if "chain" in params:
        return "dispatch_tile"
    features = params.keys() & {"relu", "scale"}
    if params.keys() & {"batch", "batch_products", "row_batches"}:
        features.add("batched")
    if "retain" in params:
        features.add("shared")
    if "bias_argument" in params:
        features.add("bias")
    return form_name(features)


def supports_region(manifest, region, *, tile_operations=None):
    params = region["parameters"]
    if "chain" in params:
        mappings = manifest.tile_mappings if tile_operations is None else tile_operations
        return ("chain" in manifest.dispatch_schedules and "dispatch_tile" in manifest.accepts
                and set(params["chain"]).issubset(mappings))
    return region_form(region) in manifest.accepts and (
        "direct_convolution" not in params or "direct_convolution" in manifest.dispatch_schedules
    )


def is_form(name: str) -> bool:
    return name.split("_", 1)[0] == PREFIX


def _name(op: Any) -> str:
    return op.op_name.data if op.name == "builtin.unregistered" else op.name


def form_of(dispatch: Any) -> str:
    """The form of one parsed ``merlin_iface.dispatch`` operation."""
    if getattr(dispatch.attributes.get("schedule"), "data", None) == "chain":
        return "dispatch_tile"
    body = list(dispatch.regions[0].blocks[0].ops)
    matmuls = [op for op in body if _name(op) == f"{DIALECT}.matmul"]
    commits = [op for op in body if _name(op) == f"{DIALECT}.commit"]
    features = set()
    if any(len(op.results[0].type.get_shape()) == 3 for op in matmuls):
        features.add("batched")
    if len(matmuls) > 1:
        features.add("shared")
    if any(len(op.operands) == 3 for op in matmuls):
        features.add("bias")
    for commit in commits:
        features.update(a.data for a in commit.attributes["epilogue"].data)
    return form_name(features)


def forms_of(text: str, *, dialects=()) -> list[dict[str, Any]]:
    """``{form, sites, unit}`` for every dispatch of a ``merlin_iface`` module, in program order."""
    from merlin.compiler.frontend import ir

    rows = []
    for op in ir.entry_function(ir.parse(text, dialects=dialects)).body.block.ops:
        if _name(op) in (f"{DIALECT}.tile", f"{DIALECT}.reduction"):
            rows.append({"form": "dispatch_tile", "sites": [], "unit": op.attributes["unit"].data,
                         "mapping": op.attributes["mapping"].data})
        elif _name(op) == f"{DIALECT}.dispatch":
            rows.append({"form": form_of(op), "sites": [s.data for s in op.attributes["sites"].data],
                         "unit": op.attributes["unit"].data,
                         **({"mapping": op.attributes["mapping"].data,
                             "mappings": [tile.attributes["mapping"].data
                                          for tile in op.regions[0].block.ops if _name(tile) == f"{DIALECT}.tile"]}
                            if form_of(op) == "dispatch_tile" else {}),
                         **({"schedule": op.attributes["schedule"].data} if "schedule" in op.attributes else {})})
    return rows


def _tensor(shape: tuple[int, ...], element: str) -> str:
    return f"tensor<{'x'.join(str(d) for d in shape)}x{element}>"


def program(form: str, m: int, k: int, n: int, *, unit: str, batch: int = 1, scale: float = 1.0) -> str:
    """One program in ``merlin_iface`` whose only work is one dispatch of ``form``.

    Arguments are the left operand(s), the right operand and the bias, in that order;
    the results are the committed values. ``unit`` names the dispatch's unit.
    """
    if form == "dispatch_tile":
        raise FormError("generate typed tile programs from a bound design and mapping")
    features = parse_form(form)
    lead = (batch,) if "batched" in features else ()
    lhs, rhs = _tensor((*lead, m, k), "i8"), _tensor((*lead, k, n), "i8")
    acc = _tensor((*lead, m, n), "i32")
    out = _tensor((*lead, m, n), "i8" if "scale" in features else "i32")
    arguments = [("lhs", lhs)] + ([("lhs2", lhs)] if "shared" in features else []) + [("rhs", rhs)]
    if "bias" in features:
        arguments.append(("bias", _tensor((n,), "i32")))
    results = [out, out] if "shared" in features else [out]
    epilogue = [f for f in ("relu", "scale") if f in features]
    attributes = "{epilogue = [" + ", ".join(f'"{e}"' for e in epilogue) + "]"
    attributes += f", scale = {float(scale)!r} : f32}}" if "scale" in features else "}"
    inner = {name: f"%{name}_in" for name, _ in arguments}
    lines = []
    products = [("lhs", "acc", "committed")] + ([("lhs2", "acc2", "committed2")] if "shared" in features else [])
    for left, accumulator, committed in products:
        operands = [inner[left], inner["rhs"]] + ([inner["bias"]] if "bias" in features else [])
        types = [lhs, rhs] + ([_tensor((n,), "i32")] if "bias" in features else [])
        lines.append(f'      %{accumulator} = "{DIALECT}.matmul"({", ".join(operands)}) : '
                     f'({", ".join(types)}) -> {acc}')
        lines.append(f'      %{committed} = "{DIALECT}.commit"(%{accumulator}) {attributes} : ({acc}) -> {out}')
    yielded = [c for _, _, c in products]
    lines.append(f'      "{DIALECT}.yield"({", ".join("%" + c for c in yielded)}) : ({", ".join(results)}) -> ()')
    names = ", ".join(f"%{name}: {t}" for name, t in arguments)
    inner_names = ", ".join(f"{inner[name]}: {t}" for name, t in arguments)
    types = ", ".join(t for _, t in arguments)
    resident = list(range(len(arguments)))[-2 if "bias" in features else -1:]  # the weights (and bias) are stored
    result_types = ", ".join(results)
    results_list = ", ".join(f"%result#{i}" for i in range(len(results))) if len(results) > 1 else "%result"
    count = f":{len(results)}" if len(results) > 1 else ""
    body = "\n".join(lines)
    return f'''"builtin.module"() ({{
  "func.func"() <{{function_type = ({types}) -> ({result_types}), sym_name = "forward"}}> ({{
  ^bb0({names}):
    %result{count} = "{DIALECT}.dispatch"({", ".join("%" + name for name, _ in arguments)}) ({{
    ^bb0({inner_names}):
{body}
    }}) {{unit = "{unit}", mapping = "matmul", sites = ["{form}_0"],
        resident = array<i64: {", ".join(map(str, resident))}>, resident_results = array<i64>}}
        : ({types}) -> ({result_types})
    "func.return"({results_list}) : ({result_types}) -> ()
  }}) : () -> ()
}}) {{merlin_iface.program = "forward",
     merlin_iface.units = {{{unit} = "probe"}}}} : () -> ()
'''


def draw_shape(rng: random.Random, form: str, max_dim: int) -> tuple[dict[str, int], dict[str, Any]]:
    """A random shape for ``form`` and the keyword arguments :func:`program` needs beyond it."""
    features = parse_form(form)
    m, k, n = (rng.randint(1, max_dim) for _ in range(3))
    shape = {"m": m, "k": k, "n": n}
    extra: dict[str, Any] = {}
    if "batched" in features:
        shape["batch"] = extra["batch"] = rng.randint(2, 4)
    if "scale" in features:
        # A scale exactly representable in f32, small enough that results use the whole int8 range.
        extra["scale"] = (1 + rng.randint(0, 7) / 8) * 2.0 ** -rng.randint(8, 14)
    return shape, extra


def evaluate(text: str, arguments: list[Any]) -> list[Any]:
    """Outputs of a program under the reference interpreter, which runs a dispatch by its definition
    (``merlin.verification.interface``)."""
    from merlin.verification import reference

    return reference.evaluate(reference.parse(text), arguments)


__all__ = ["FEATURES", "FormError", "draw_shape", "evaluate", "form_name", "form_of", "forms_of", "is_form",
           "parse_form", "program"]
