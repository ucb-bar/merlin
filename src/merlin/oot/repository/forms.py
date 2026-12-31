"""Dispatch forms: which ``merlin_iface`` dispatches a target compiler says it lowers.

A repository whose input is ``merlin_iface`` lists its forms under ``accepts`` in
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

``dispatch`` is a bare 2-D product committed in ``i32``, or one of short floats whose sums are
rounded to the format of the result (the mapping names both formats); ``dispatch_bias_relu_scale``
absorbs a whole quantized epilogue. Which form a model's dispatches take is decided
when Merlin lowers it: legality from the design description, the choice among legal
alternatives from the repository's plan (``global-opt/plan.json``). A compiler that lists
``scales`` also receives the ``scale`` form, whose columns all share one factor. The semantics are
``merlin.compiler.interface`` and ``merlin.verification.interface``.

``dispatch_elementwise`` identifies tensor work that is not a product on the outlined boundary: an
operation on each element of tensors of any size, a strict BF16 lane body, a saturating sum of two
byte tensors or a byte maximum pool. It must match a declared elementwise mapping.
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
DIALECT = "merlin_iface"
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


def _name(op: Any) -> str:
    return op.op_name.data if op.name == "builtin.unregistered" else op.name


def form_of(dispatch: Any) -> str:
    """The form of one parsed ``merlin_iface.dispatch`` operation."""
    if "body" in dispatch.attributes:
        from merlin.compiler.interface.structured import projections

        if "schedule" in dispatch.attributes:
            return PREFIX
        products = projections(dispatch)
        features = {"scale"}
        if len(products) > 1:
            features.add("shared")
        if any(product.relu for product in products):
            features.add("relu")
        if any(len(result.type.get_shape()) == 3 for result in dispatch.results):
            features.add("batched")
        return form_name(features)
    body = list(dispatch.regions[0].blocks[0].ops)
    products = [op for op in body if _name(op) in (f"{DIALECT}.matmul", f"{DIALECT}.conv2d")]
    commits = [op for op in body if _name(op) == f"{DIALECT}.commit"]
    features = set()
    if any(len(op.results[0].type.get_shape()) == 3 for op in products):
        features.add("batched")
    if len(products) > 1:
        features.add("shared")
    if any(len(op.operands) == 3 for op in products):
        features.add("bias")
    for commit in commits:
        features.update(a.data for a in commit.attributes["epilogue"].data)
    return form_name(features)


def forms_of(text: str, *, dialects=()) -> list[dict[str, Any]]:
    """Forms and admission attributes for every dispatch, in program order."""
    from merlin.compiler.frontend import ir
    from merlin.compiler.placement import outlined

    module = ir.parse(text, dialects=dialects)
    if outlined.UNITS in module.attributes:
        outlined.verify(module)
        rows = []
        for dispatch in outlined.dispatches(module):
            attrs = dispatch.attributes
            if dispatch.is_tile:
                rows.append({"form": "dispatch_tile", "unit": attrs["unit"].data, "sites": [],
                             "mapping": attrs["mapping"].data, "body": "outlined"})
                continue
            if dispatch.is_elementwise or dispatch.is_move or dispatch.is_region:
                rows.append({"form": f"dispatch_{attrs['kind'].data}", "unit": dispatch.unit,
                             "sites": list(dispatch.sites), "mapping": dispatch.mapping, "body": "outlined"})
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
                         "sites": [site.data for site in attrs["sites"]], "body": "outlined",
                         **({"schedule": schedule.data} if schedule is not None else {})})
        return rows
    rows = []
    for op in ir.entry_function(module).body.block.ops:
        if _name(op) == f"{DIALECT}.tile":
            rows.append({"form": "dispatch_tile", "sites": [], "unit": op.attributes["unit"].data,
                         "mapping": op.attributes["mapping"].data})
        elif _name(op) == f"{DIALECT}.dispatch":
            rows.append({"form": form_of(op), "sites": [s.data for s in op.attributes["sites"].data],
                         "unit": op.attributes["unit"].data,
                         **({"mapping": op.attributes["mapping"].data} if "mapping" in op.attributes else {}),
                         **({"body": op.attributes["body"].data} if "body" in op.attributes else {}),
                         **({"schedule": op.attributes["schedule"].data} if "schedule" in op.attributes else {})})
    return rows


def _tensor(shape: tuple[int, ...], element: str) -> str:
    return f"tensor<{'x'.join(str(d) for d in shape)}x{element}>"


def program(form: str, m: int, k: int, n: int, *, unit: str, batch: int = 1, scale: float = 1.0) -> str:
    """One program in ``merlin_iface`` whose only work is one dispatch of ``form``.

    Arguments are the left operand(s), the right operand and the bias, in that order;
    the results are the committed values. ``unit`` names the dispatch's unit.
    """
    if form in {"dispatch_tile", "dispatch_elementwise", "dispatch_move", "dispatch_region"}:
        raise FormError("this dispatch form requires an outlined program and an explicit design mapping")
    features = parse_form(form)
    if "scales" in features:
        raise FormError("one factor per output group requires an outlined program")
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


def _float_product(design):
    """The mapping and the formats of a drawn matmul if they are short floats, and None if it is signed INT8."""
    from merlin.compiler.interface.tiles import product_formats

    floats = product_formats(design)
    if "matmul" in design.software["mappings"].keys() - floats.keys():
        return None
    if not floats:
        raise FormError(f"{design.name} declares no matmul mapping that a program can be drawn for")
    return next(iter(floats.items()))


def placed_program(form, m, k, n, *, design, batch=1, scale=1.0, transposed=None, same=False):
    """Draw a standard MLIR witness for an accepted form: signed INT8, or FP8 if that is what the design multiplies.

    An FP8 product reads its second factor by its other axis if the mapping loads it so, or as ``transposed`` says. With
    ``same`` it reads one tensor twice.
    """
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block

    from merlin.compiler.interface import structured
    from merlin.contracts.numerics.readout import column_scale

    if form in {"dispatch_elementwise", "dispatch_move", "dispatch_region", "dispatch_tile"}:
        raise FormError("generate this dispatch from its design mapping, not signed contraction geometry")
    features = parse_form(form)
    lead = (batch,) if "batched" in features else ()
    mapping, (operand, rounded) = "matmul", (builtin.i8, None)
    if found := _float_product(design):
        mapping, (operand, rounded) = found
        if features - {"batched"}:
            raise FormError(f"placement sends no {form} for the matmul mapping {mapping!r} of {design.name}")
    if transposed is None:
        transposed = rounded is not None and design.software["mappings"][mapping]["transpose_weights"]
    lhs = builtin.TensorType(operand, (*lead, m, k))
    rhs = builtin.TensorType(operand, (*lead, n, k) if transposed else (*lead, k, n))
    bias_type = builtin.TensorType(builtin.i32, (n,))
    inputs = [lhs] if same else [lhs] * (2 if "shared" in features else 1) + [rhs]
    resident = [] if same else [len(inputs) - 1]
    if "bias" in features:
        resident.append(len(inputs))
        inputs.append(bias_type)
    inner = Block(arg_types=inputs)
    weight = inner.args[resident[0] if resident else 0]
    outputs = []
    for activation in inner.args[:resident[0] if resident else 1]:
        result = (structured.signed_dot(inner, activation, weight) if rounded is None else
                  structured.float_dot(inner, activation, weight, rounded, transposed=transposed))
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
    return _placed(design, mapping, form, inner, resident, **retain)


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


def draw_shape(rng: random.Random, form: str, max_dim: int, design=None) -> tuple[dict[str, int], dict[str, Any]]:
    """A random shape for ``form`` and the keyword arguments :func:`program` needs beyond it, or with a ``design``
    :func:`placed_program`."""
    features = parse_form(form)
    m, k, n = (rng.randint(1, max_dim) for _ in range(3))
    shape = {"m": m, "k": k, "n": n}
    extra: dict[str, Any] = {}
    if "batched" in features:
        shape["batch"] = extra["batch"] = rng.randint(2, 4)
    if features & {"scale", "scales"}:
        # A scale exactly representable in f32, small enough that results use the whole int8 range.
        extra["scale"] = (1 + rng.randint(0, 7) / 8) * 2.0 ** -rng.randint(8, 14)
    if design is not None and (found := _float_product(design)):
        extra["transposed"] = design.software["mappings"][found[0]]["transpose_weights"] and rng.random() < 0.75
        if rng.random() < 0.125:
            extra["same"], shape["n"] = True, m
            if not extra["transposed"]:
                shape["k"] = m
    return shape, extra


def evaluate(text: str, arguments: list[Any]) -> list[Any]:
    """Outputs of a program under the reference interpreter, which runs a dispatch by its definition
    (``merlin.verification.interface``)."""
    from merlin.verification import reference

    return reference.evaluate(reference.parse(text), arguments)


__all__ = ["FEATURES", "FormError", "accepts_form", "draw_shape", "evaluate", "form_name", "form_of", "forms_of", "is_form",
           "legal_regions", "parse_form", "program", "region_program"]
