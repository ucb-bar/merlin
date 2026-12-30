"""Dispatch forms: which placed dispatches a target compiler says it lowers.

A repository whose input is ``merlin.placed`` lists its forms under ``accepts`` in
``merlin-oot.json``. Merlin refuses to hand it a dispatch of any other form
(:func:`merlin.oot.repository.hooks.admit_forms`), and the probe and ``merlin oot run`` draw
programs of the listed forms except ``dispatch_move``, which only a backend's own capture
marks. A form is ``dispatch`` followed by the features it uses, in this order:

=========  ===================================================================
batched    the products are rank 3, with equal batch dimensions
shared     multiple products in one dispatch sharing an operand, with independent commits
bias       the product preloads an ``i32`` bias, one per column
relu       the commit applies ``relu`` in ``i32``
scale      the commit scales in ``f32``, rounds half to even, clamps, narrows to ``i8``
scales     as ``scale``, with one factor per group of output columns; a direct
           convolution has this form unless it narrows at a factor of one, without ReLU
=========  ===================================================================

``dispatch`` is a bare 2-D product committed in ``i32``; ``dispatch_bias_relu_scale``
absorbs a whole quantized epilogue. Which form a model's dispatches take is decided
when Merlin lowers it: legality from the design description, the choice among legal
alternatives from the repository's plan (``global-opt/plan.json``). A compiler that lists
``scales`` also receives the ``scale`` form, whose columns all share one factor. A
dispatch means what its standard MLIR body computes (``merlin.compiler.placement.outlined``).

``dispatch_elementwise`` identifies tensor work that is not a product: a
strict BF16 lane body, a saturating sum of two byte tensors or a byte maximum pool. It must match
a declared elementwise mapping.
``dispatch_move`` identifies static moves of one element type into tiles of a declared
move mapping.
``dispatch_region`` identifies a body whose every output is a weighted sum of inputs plus
a constant, optionally read out through a declared exit. The body must match a declared
region mapping the manifest lists.
"""

from __future__ import annotations

import random
from math import prod
from typing import Any

FEATURES = ("batched", "shared", "bias", "relu", "scale", "scales")
PREFIX = "dispatch"
DIRECT_CONVOLUTION = "direct_convolution"


class FormError(ValueError):
    pass


def parse_form(name: str) -> frozenset[str]:
    """The features of a form name; raises :class:`FormError` for a name outside the grammar."""
    if name == "dispatch_tile":
        return frozenset({"tile"})
    if name == "dispatch_elementwise":
        return frozenset({"elementwise"})
    if name == "dispatch_region":
        return frozenset({"region"})
    if name == "dispatch_move":
        return frozenset({"move"})
    head, *features = name.split("_")
    if head != PREFIX or any(f not in FEATURES for f in features) or len(set(features)) != len(features):
        raise FormError(f"{name!r} is not a dispatch form: dispatch[_feature...] with features from {FEATURES}")
    if features != sorted(features, key=FEATURES.index):
        raise FormError(f"{name!r}: list features in the order {FEATURES}")
    if "scale" in features and "scales" in features:
        raise FormError(f"{name!r}: a commit has one factor or one per group")
    if "shared" in features and "bias" in features:
        raise FormError(f"{name!r}: shared bias is not a supported dispatch form")
    return frozenset(features)


def form_name(features: set[str] | frozenset[str]) -> str:
    return "_".join([PREFIX, *(f for f in FEATURES if f in features)])


def accepts_form(accepts, form: str) -> bool:
    """Whether a compiler takes ``form``: listed, or listed with one factor per group instead of one."""
    if form in accepts:
        return True
    if not is_form(form) or form in {"dispatch_tile", "dispatch_elementwise"}:
        return False
    features = parse_form(form)
    return "scale" in features and form_name((features - {"scale"}) | {"scales"}) in accepts


def _readout_feature(scale, *, window=False, relu=False):
    """The feature that names how a commit narrows its accumulator."""
    uniform = isinstance(scale, float) and not (window and (relu or scale != 1.0))
    return "scale" if uniform else "scales"


def region_form(region: dict[str, Any]) -> str:
    """The form that materializing a discovered region will produce."""
    if region.get("kind") == "region":
        return "dispatch_region"
    params = region["parameters"]
    if "elementwise" in params:
        return "dispatch_elementwise"
    if "moves" in params:
        return "dispatch_move"
    features = params.keys() & {"relu"}
    if "scale" in params:
        features.add(_readout_feature(params["scale"], window=DIRECT_CONVOLUTION in params, relu="relu" in params))
    if params.keys() & {"batch", "batch_products", "row_batches"}:
        features.add("batched")
    if "retain" in params:
        features.add("shared")
    if "bias_argument" in params:
        features.add("bias")
    return form_name(features)


def legal_regions(design) -> list[str]:
    """Declared region mappings whose instructions a compiler may use."""
    from merlin.contracts.isa.policy import forbidden, instruction_uses

    prohibited = forbidden(design)
    return [name for name in design.software.get("region_mappings", {})
            if not prohibited.keys() & instruction_uses(design, name).keys()]


def required_form(region):
    """Name the backend capability needed by a discovered mapping."""
    return "dispatch_tile" if region.get("kind") == "bound_tile" else region_form(region)


def host_gaps(search, *, cover):
    """Group host sites that lack an admitted device route for this cover."""
    rows = search["alternatives"]
    selected = set(search[cover])
    blocked = [row for row in search["refusals"] if row["code"] == "backend_capability"]
    host = {site for row in rows if row["unit"] == "host" and row["id"] in selected for site in row["sites"]}
    admitted = {site for row in rows if row["unit"] != "host" for site in row["sites"]}
    groups = {}
    for row in blocked:
        params = row["parameters"]
        form = required_form(row)
        pointwise = params.get("elementwise", {})
        operation = pointwise.get("operation")
        shape = pointwise.get("shape")
        schedule = DIRECT_CONVOLUTION if DIRECT_CONVOLUTION in params else None
        key = row["unit"], row["mapping"], form, operation, schedule, pointwise.get("relu", False)
        for site in row["sites"]:
            if site in host and site not in admitted:
                # Rejected variants can overlap. Only report static work when
                # every site has one unambiguous output domain.
                groups.setdefault(key, {}).setdefault(site, set()).add(tuple(shape) if shape else ())
    gaps = []
    for (unit, mapping, form, operation, schedule, relu), sites in groups.items():
        gap = dict(unit=unit, mapping=mapping, form=form, sites=len(sites), example=min(sites))
        if all(len(shapes) == 1 for shapes in sites.values()):
            domains = {site: next(iter(shapes)) for site, shapes in sites.items()}
            if all(s and all(type(n) is int and n > 0 for n in s) for s in domains.values()):
                gap["static_output_elements"] = sum(prod(s) for s in domains.values())
                gap["example"] = min(domains, key=lambda site: (-prod(domains[site]), site))
                gap["example_shape"] = list(domains[gap["example"]])
        if operation:
            gap["operation"] = operation
        if schedule:
            gap["schedule"] = schedule
        if relu:
            gap["relu"] = True
        gaps.append(gap)
    return sorted(gaps, key=lambda gap: -gap["sites"])


def accepts_mapping(manifest, form, mapping):
    """Use the same mapping contract for discovery and the materialized call."""
    if form == "dispatch_tile":
        return mapping in manifest.tile_mappings
    if form == "dispatch_region":
        return mapping in manifest.region_mappings
    if form == "dispatch_elementwise":
        mappings = getattr(manifest, "elementwise_mappings", ())
        return not mappings or mapping in mappings
    return True


def supports_region(manifest, region):
    form = required_form(region)
    if not accepts_form(manifest.accepts, form) or not accepts_mapping(manifest, form, region.get("mapping")):
        return False
    if form in ("dispatch_tile", "dispatch_region"):
        return True
    params = region["parameters"]
    return DIRECT_CONVOLUTION not in params or DIRECT_CONVOLUTION in manifest.dispatch_schedules


def is_form(name: str) -> bool:
    return name.split("_", 1)[0] == PREFIX


def forms_of(text: str, *, dialects=()) -> list[dict[str, Any]]:
    """Forms and admission attributes for every dispatch, in program order."""
    from merlin.compiler.frontend import ir
    from merlin.compiler.placement import outlined

    module = ir.parse(text, dialects=dialects)
    outlined.verify(module)
    rows = []
    for dispatch in outlined.dispatches(module):
        attrs = dispatch.attributes
        if dispatch.is_tile:
            rows.append({"form": "dispatch_tile", "unit": attrs["unit"].data, "sites": [],
                         "mapping": attrs["mapping"].data})
            continue
        if dispatch.is_elementwise or dispatch.is_move or dispatch.is_region:
            rows.append({"form": f"dispatch_{attrs['kind'].data}", "unit": dispatch.unit,
                         "sites": list(dispatch.sites), "mapping": dispatch.mapping})
            continue
        schedule = attrs.get("schedule")
        features = set()
        if schedule is None:
            products = dispatch.projections()
            if len(products) > 1:
                features.add("shared")
            if any(product.bias is not None for product in products):
                features.add("bias")
            scaled = {_readout_feature(product.scale) for product in products if product.scale is not None}
            if scaled:
                features.add("scales" if "scales" in scaled else "scale")
            if any(product.relu for product in products):
                features.add("relu")
            if any(len(result.type.get_shape()) == 3 for result in dispatch.call.results):
                features.add("batched")
        else:
            readout = dispatch.window_readout()
            if len(dispatch.call.operands) == 3:
                features.add("bias")
            if readout.scale is not None:
                features.add(_readout_feature(readout.scale, window=True, relu=readout.relu))
            if readout.relu:
                features.add("relu")
        rows.append({"form": form_name(features), "unit": dispatch.unit, "mapping": dispatch.mapping,
                     "sites": [site.data for site in attrs["sites"]],
                     **({"schedule": schedule.data} if schedule is not None else {})})
    return rows


def placed_program(form, m, k, n, *, design, batch=1, scale=1.0):
    """Draw a standard MLIR witness for an accepted signed INT8 form."""
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block

    from merlin.compiler.interface import structured
    from merlin.contracts.numerics.readout import column_scale

    if form in {"dispatch_elementwise", "dispatch_move", "dispatch_region", "dispatch_tile"}:
        raise FormError("generate this dispatch from its design mapping, not signed contraction geometry")
    features = parse_form(form)
    lead = (batch,) if "batched" in features else ()
    lhs = builtin.TensorType(builtin.i8, (*lead, m, k))
    rhs = builtin.TensorType(builtin.i8, (*lead, k, n))
    bias_type = builtin.TensorType(builtin.i32, (n,))
    inputs = [lhs] * (2 if "shared" in features else 1) + [rhs]
    resident = [len(inputs) - 1]
    if "bias" in features:
        resident.append(len(inputs))
        inputs.append(bias_type)
    inner = Block(arg_types=inputs)
    weight = inner.args[resident[0]]
    outputs = []
    for activation in inner.args[:resident[0]]:
        result = structured.signed_dot(inner, activation, weight)
        if "bias" in features:
            result = structured.bias_add(inner, result, inner.args[-1])
        if "relu" in features:
            result = structured.relu(inner, result)
        if "scale" in features:
            result = structured.scaled_readout(inner, result, scale)
        elif "scales" in features:
            columns = next(row["scale_columns"] for row in design.software["readout_bindings"]["matmul"].values()
                           if "scale_columns" in row)
            result = structured.scaled_readout(inner, result, column_scale(
                scale * (1 + column // columns / 8) for column in range(n)))
        outputs.append(result)
    inner.add_op(func.ReturnOp(*outputs))
    retain = {"retain": builtin.StringAttr("rhs")} if "shared" in features else {}
    return _placed(design, "matmul", form, inner, resident, **retain)


def region_program(design, mapping: str, body) -> str:
    """The program whose only work is one ``dispatch_region`` holding ``body``."""
    from xdsl.dialects import builtin

    return _placed(design, mapping, "dispatch_region", body, [], kind=builtin.StringAttr("region"))


def _placed(design, mapping, form, body, resident, **extra):
    from xdsl.dialects import builtin, func
    from xdsl.ir import Region

    from merlin.compiler.frontend import ir
    from merlin.compiler.placement import outlined

    result_types = body.last_op.operand_types
    host = func.FuncOp("forward", (body.arg_types, result_types))
    module = builtin.ModuleOp([host], {outlined.UNITS: builtin.DictionaryAttr({
        design.name: builtin.StringAttr(design.sha256),
    })})
    attrs = {"unit": builtin.StringAttr(design.name), "mapping": builtin.StringAttr(mapping),
             "sites": builtin.ArrayAttr([builtin.StringAttr(form)]),
             "resident": builtin.DenseArrayBase.from_list(builtin.i64, resident),
             "resident_results": builtin.DenseArrayBase.from_list(builtin.i64, []), **extra}
    call = outlined.insert(module, host.args, result_types, Region(body), attrs)
    host.body.block.add_ops([call, func.ReturnOp(*call.results)])
    module.verify()
    outlined.verify(module, [design])
    return ir.print_generic(module)


def draw_shape(rng: random.Random, form: str, max_dim: int) -> tuple[dict[str, int], dict[str, Any]]:
    """A random shape for ``form`` and the keyword arguments :func:`placed_program` needs beyond it."""
    features = parse_form(form)
    m, k, n = (rng.randint(1, max_dim) for _ in range(3))
    shape = {"m": m, "k": k, "n": n}
    extra: dict[str, Any] = {}
    if "batched" in features:
        shape["batch"] = extra["batch"] = rng.randint(2, 4)
    if features & {"scale", "scales"}:
        # A scale exactly representable in f32, small enough that results use the whole int8 range.
        extra["scale"] = (1 + rng.randint(0, 7) / 8) * 2.0 ** -rng.randint(8, 14)
    return shape, extra


def evaluate(text: str, arguments: list[Any]) -> list[Any]:
    """Outputs of a placed program under the reference interpreter."""
    from merlin.verification import reference

    return reference.evaluate(reference.parse(text), arguments)


__all__ = ["FEATURES", "FormError", "accepts_form", "draw_shape", "evaluate", "form_name", "forms_of", "is_form",
           "legal_regions", "parse_form", "placed_program", "region_program"]
