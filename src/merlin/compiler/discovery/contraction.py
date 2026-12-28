"""Structural matching of a bounded reduction with an optional uniform scaled exit."""

import math
from dataclasses import asdict
from itertools import product
from math import prod

from xdsl.dialects import arith
from xdsl.dialects.linalg.ops import FillOp
from xdsl.ir.affine import AffineExpr

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.device_float import mapping as require_float, product_formats, swaps
from merlin.compiler.interface.moves import SETUP, casts
from merlin.contracts.numerics.arithmetic import signed_bounds, signed_dot_derivation
from merlin.contracts.numerics.readout import SCALED, GroupedScale, column_scale, scale_values


def _const(value):
    owner = value.owner
    if getattr(owner, "name", "") == "arith.constant":
        attr = owner.properties["value"]
        if hasattr(attr, "value"):
            return attr.value.data
    return None


def _literal_columns(value):
    """The elements of a rank-one literal: a dense constant, a splat, or splats joined end to end."""
    owner = value.owner
    name = getattr(owner, "name", None)
    if len(value.type.get_shape()) != 1:
        return None
    if name == "arith.constant" and hasattr(owner.value, "get_values"):
        elements = tuple(owner.value.get_values())
        return elements * value.type.get_shape()[0] if len(elements) == 1 else elements
    if name == "tensor.splat" and (element := _const(owner.operands[0])) is not None:
        return (element,) * value.type.get_shape()[0]
    if name == "tensor.concat":
        parts = [_literal_columns(part) for part in owner.operands]
        return None if None in parts else tuple(element for part in parts for element in part)
    return None


def _channel_axis(mapping):
    """A channel is the last axis, except in the NCHW result of a whole convolution."""
    return (len(mapping.results) == 1 and mapping.num_symbols == 0
            and mapping.results[0] == AffineExpr.dimension(1 if mapping.num_dims == 4 else mapping.num_dims - 1))


def _elementwise_term(op, value, term):
    """Compose a pure identity-indexed tensor map with its producer expression."""
    if (
        op.name != "linalg.generic"
        or len(op.outputs) != 1
        or len(op.results) != 1
        or op.results[0].type != op.outputs[0].type
        or len(op.body.block.args) != len(op.inputs) + 1
        or any(i.data.value != "parallel" for i in op.iterator_types)
        or not _identity(op.indexing_maps.data[-1].data)
    ):
        return None
    body = op.body.block
    env = {}
    for arg, v, indexing in zip(body.args, op.inputs, op.indexing_maps):
        if v is value and _identity(indexing.data):
            env[arg] = term
        elif (
            getattr(v.owner, "name", None) == "tensor.splat"
            and (c := _const(v.owner.operands[0])) is not None
        ):
            env[arg] = ("const", str(arg.type), c)
        elif _channel_axis(indexing.data) and (columns := _literal_columns(v)) is not None:
            scale = column_scale(columns)
            env[arg] = ("columns" if isinstance(scale, GroupedScale) else "const", str(arg.type), scale)
        else:
            return None
    unary = {"arith.sitofp", "math.roundeven", "arith.fptosi", "arith.trunci"}
    binary = {"arith.mulf", "arith.maximumf", "arith.minimumf", "arith.maxsi", "arith.minsi"}
    for inst in body.ops:
        if inst.name == "arith.constant":
            env[inst.results[0]] = (
                "const",
                str(inst.results[0].type),
                _const(inst.results[0]),
            )
            continue
        # Cleanup hoists a constant out of the body it belongs to.
        args = [env.get(v, ("const", str(v.type), c) if (c := _const(v)) is not None else None) for v in inst.operands]
        if None in args:
            return None
        if inst.name == "linalg.yield":
            return args[0] if len(args) == 1 else None
        if any("roundingmode" in table for table in (inst.properties, inst.attributes)):
            return None
        if (flags := inst.properties.get("fastmath")) and flags.data:
            return None
        if (flags := inst.properties.get("overflowFlags")) and flags.data:
            return None
        name = inst.name
        if name in {"arith.cmpi", "arith.cmpf"}:
            name = (name, inst.predicate.value.data)
        elif name == "arith.select":
            cond, true, false = args
            if len(cond) != 4 or cond[2] != false or cond[3] != true:
                return None
            # Ordered comparisons on this finite domain. Integer comparisons
            # are signed. These forms are exactly max(x,b) and min(x,b).
            name = {
                ("arith.cmpi", 2): "arith.maxsi",
                ("arith.cmpi", 4): "arith.minsi",
                ("arith.cmpf", 4): "arith.maximumf",
                ("arith.cmpf", 2): "arith.minimumf",
            }.get(cond[0])
            if name is None:
                return None
            args = [false, true]
        elif name not in unary | binary:
            return None
        if name in binary and args[0][0] in ("const", "columns"):
            args.reverse()
        env[inst.results[0]] = (name, str(inst.results[0].type), *args)
    return None


class _CutRefused(Exception):
    """An observable consumer prevents this particular scaled exit."""


def _saturating_integer_exit(term, start, bits):
    """Recognize a signed integer clamp followed by narrowing."""
    if term[:2] != ("arith.trunci", f"i{bits}"):
        return False
    lower, upper = signed_bounds(bits)
    # The two clamps commute because their bounds are ordered.
    clamps = (("arith.maxsi", lower), ("arith.minsi", upper))
    for (other, other_bound), (kind, bound) in (clamps, clamps[::-1]):
        if term[2] == (kind, "i32", (other, "i32", start, ("const", "i32", other_bound)),
                       ("const", "i32", bound)):
            return [[other, other_bound], [kind, bound]]
    return None


def _scaled_exit(producer, output_bits):
    # Match the scalar equation across materialization boundaries. All partial
    # results must have a single use before we can eliminate their tensors.
    value = producer.results[0]
    start = ("arg", "i32")
    term = start
    members = []
    while True:
        uses = list(value.uses)
        if len(uses) != 1:
            raise _CutRefused("observable_fanout" if uses else "no_consumer", value.owner)
        consumer = uses[0].operation
        term = _elementwise_term(consumer, value, term)
        if term is None:
            raise _CutRefused("unsupported_consumer", consumer)
        value = consumer.results[0]
        members.append(consumer)
        if term[:2] == ("arith.trunci", f"i{output_bits}"):
            stages = _saturating_integer_exit(term, start, output_bits)
            if stages is None:
                raise _CutRefused("saturation_mismatch", consumer)
            # Binary32 RNE fixes every integer in the signed-byte interval.
            # Monotonicity keeps values outside the interval on the same side.
            return members, 1.0, {
                "source_stages": stages,
                "rounded_interval": list(signed_bounds(output_bits)),
                "identity": "binary32_rne_fixes_signed_byte_interval",
            }
        if term[:2] == ("arith.fptosi", f"i{output_bits}"):
            break
    # Over finite f32, RNE is monotone: round(clamp(x,l,h)) =
    # clamp(round(x),round(l),round(h)). Collect the actual interval in execution
    # order, even when the source clamps on both sides of rounding.
    mul = term[2]
    stages = []
    while mul[:2] != ("arith.mulf", "f32"):
        if mul[:2] == ("math.roundeven", "f32"):
            stages.append(("round_even", None))
        elif mul[0] in {"arith.minimumf", "arith.maximumf"} and mul[1] == "f32" and mul[3][:2] == ("const", "f32"):
            bound = mul[3][2]
            if not math.isfinite(bound):
                raise _CutRefused("nonfinite_readout", members[-1])
            stages.append((mul[0], bound))
        else:
            raise _CutRefused("rounding_mismatch", members[-1])
        mul = mul[2]
    lo, hi = -math.inf, math.inf
    rounded = False
    for kind, bound in reversed(stages):
        if kind == "round_even":
            lo, hi = (round(x) if math.isfinite(x) else x for x in (lo, hi))
            rounded = True
        elif kind == "arith.minimumf":
            lo, hi = min(lo, bound), min(hi, bound)
        else:
            lo, hi = max(lo, bound), max(hi, bound)
    if not rounded:
        raise _CutRefused("rounding_mismatch", members[-1])
    if (lo, hi) != signed_bounds(output_bits):
        raise _CutRefused("saturation_mismatch", members[-1])
    if (
        mul[2] != ("arith.sitofp", "f32", start)
        or mul[3][:2] not in (("const", "f32"), ("columns", "f32"))
    ):
        raise _CutRefused("scale_mismatch", members[-1])
    scale = mul[3][2]
    if any(not math.isfinite(x) or abs(x) * 2**31 > float.fromhex("0x1.fffffep127") for x in scale_values(scale)):
        raise _CutRefused("nonfinite_readout", members[-1])
    execution = list(reversed(stages))
    lower, upper = signed_bounds(output_bits)
    names = {("round_even", None): "round_even", ("arith.maximumf", lower): "lower",
             ("arith.minimumf", upper): "upper"}
    if len(execution) == len(names) and set(execution) == names.keys():
        from .readout_eqsat import reachable_orders
        if tuple(names[s] for s in execution) not in reachable_orders(lower, upper):
            raise _CutRefused("readout_order_unproved", members[-1])
    return members, scale, {
        "source_stages": [list(stage) for stage in execution],
        "rounded_interval": [lo, hi],
        "identity": "monotone_round_preserves_min_max",
    }


def _identity(mapping):
    return mapping.is_minor_identity() and len(mapping.results) == mapping.num_dims and mapping.num_dims in (2, 3, 4)


def _accumulator_consumer(producer, block, *, bias):
    uses = list(producer.results[0].uses)
    if len(uses) != 1:
        return None
    op = uses[0].operation
    if (
        op.parent is not block
        or op.name != "linalg.generic"
        or len(op.inputs) != (2 if bias else 1)
        or len(op.results) != 1
        or len(op.outputs) != 1
    ):
        return None
    value = producer.results[0]
    if (
        op.inputs[0] is not value
        or op.results[0].type != value.type
        or not all(i.data.value == "parallel" for i in op.iterator_types)
        or not all(_identity(op.indexing_maps.data[i].data) for i in (0, -1))
    ):
        return None
    if bias and (
        ir.element_type(op.inputs[1].type) != "i32"
        or not _channel_axis(op.indexing_maps.data[1].data)
        or op.inputs[1].type.get_shape() != (value.type.get_shape()[1 if len(value.type.get_shape()) == 4 else -1],)
    ):
        return None
    if not bias:
        root = ("arg", "i32")
        expected = ("arith.maxsi", "i32", root, ("const", "i32", 0))
        return op if _elementwise_term(op, value, root) == expected else None
    body = op.body.block
    ops = [o for o in body.ops if o.name != "arith.constant"]
    if (
        len(ops) != 2
        or ops[1].name != "linalg.yield"
        or len(ops[1].operands) != 1
        or len(ops[0].results) != 1
        or ops[1].operands[0] is not ops[0].results[0]
    ):
        return None
    if (
        ops[0].name != "arith.addi"
        or set(ops[0].operands) != set(body.args[:2])
        or ops[0].overflow_flags.data
    ):
        return None
    return op


def _unserved_contraction(op):
    """The refusal code for a contraction-like op without a signed-dot derivation, else None."""
    if not op.results:  # buffer-form ops are not sites
        return None
    if ir.float_contraction(op):
        return "unsupported_float_contraction"
    if ir.integer_reduction(op) or op.name in ("linalg.matmul", "linalg.batch_matmul"):
        return "noncanonical_integer_contraction"
    return None


def float_product_body(members, *, transposed):
    """The narrow factors of a float product and a clone of it, with the casts that widen them. With ``transposed``, the
    transpose of the second factor belongs to the clone."""
    from .elementwise import clone

    root = members[0]
    around = dict.fromkeys(value.owner for value in root.inputs)
    sources = [value.owner.inputs[0] for value in root.inputs]
    if transposed:
        around[sources[1].owner] = None
        sources[1] = sources[1].owner.inputs[0]
    if sources[0] is sources[1]:
        raise InterfaceError("a float product has two different factors")
    pending = [value for op in (*around, *members) for value in op.operands]
    for value in pending:
        if isinstance(value.owner, (*SETUP, FillOp)):
            around[value.owner] = None
            pending.extend(value.owner.operands)
    ops = [op for op in root.parent_block().ops if op in around or op in members]
    return sources, clone(sources, ops, members[-1], shared=around)


def float_products(design, ops):
    """The products of widened narrow numbers that a mapping takes within the error limit that the design declares."""
    declared, positions, matches = product_formats(design), {op: i for i, op in enumerate(ops)}, []
    for root in ops if declared else ():
        if not ir.float_product(root) or not all(casts(value.owner, arith.ExtFOp) for value in root.inputs):
            continue
        members, uses = [root], [use.operation for use in root.results[0].uses]
        if len(uses) == 1 and uses[0] in positions and casts(uses[0], arith.TruncFOp):
            members += uses
        turned = swaps(root.inputs[1].owner.inputs[0].owner)
        for name in declared:
            try:
                _, body = float_product_body(
                    members, transposed=turned and design.software["mappings"][name]["transpose_weights"])
                found = require_float(design, name, body.block)
            except InterfaceError:
                continue
            matches.append({"ops": [positions[op] for op in members], "mapping": name, "exit": found.result,
                            "parameters": {"device_float": asdict(found)},
                            "original_sites": list(dict.fromkeys(attr.data for op in members
                                if (attr := op.attributes.get("prov.region_id")) is not None))})
    return matches


def dispatch_candidates(design, ops, *, limit, regions_only):
    from .convolution_window import channels_last, whole_window

    positions = {op: i for i, op in enumerate(ops)}
    choices, regions, refusals = [], [], []
    guards = {}
    # Every contraction site ends with a region or a refusal rooted at it.
    sites = []
    for index, op in enumerate(ops):
        source_dot = ir.integer_contraction_derivation(op)
        if source_dot is None:
            if (code := _unserved_contraction(op)) is not None:
                sites.append(index)
                refusals.append({"root": index, "code": code, "operation": op.name})
            continue
        sites.append(index)
        alternatives = [None]
        shape = op.inputs[0].type.get_shape()
        rhs = op.inputs[1].type.get_shape()
        out = op.outputs[0].type.get_shape()
        conv = whole_window(op)
        depth = shape[-1] if conv is None else prod(rhs[1:])
        if conv is not None or (
            len(shape) in (2, 3)
            and len(rhs) == len(shape)
            and shape[:-2] == rhs[:-2]
            and shape[-1] == rhs[-2]
            and out == (*shape[:-1], rhs[-1])
        ) and all(d > 0 for v in op.inputs for d in v.type.get_shape()):
            bound = design.software.get("readout_bindings", {})
            unbound = [mapping for mapping in design.software.get("mappings", {}) if mapping not in bound]
            if unbound or not bound:
                refusals.append({"root": index, "mappings": unbound, "code": "no_readout_binding"})
            for mapping, bindings in bound.items():
                guard = (mapping, depth)
                if guard not in guards:
                    guards[guard] = signed_dot_derivation(design, *guard)
                if not guards[guard]:
                    refusals.append({"root": index, "mapping": mapping, "code": "unproved_bounded_signed_dot",
                                     "reduction_length": depth})
                    continue
                recorded = len(regions) + len(refusals)
                views = channels_last(op.results[0]) if conv is not None else []
                root = views[-1] if len(views) == 3 else op
                inner = [index, *map(positions.get, views)] if root is not op else [index]
                starts = [(root, inner, {})]
                preload = next(
                    (
                        b["bias_preload"]
                        for b in bindings.values()
                        if "bias_preload" in b
                    ),
                    None,
                )
                if preload:
                    bias = _accumulator_consumer(root, op.parent_block(), bias=True)
                    if bias is not None:
                        # The exit may read the biased sums through the convolution's own views.
                        flat = channels_last(bias.results[0]) if conv is not None and root is op else []
                        tail = [bias, *(flat if len(flat) == 3 else ())]
                        starts.append(
                            (
                                tail[-1],
                                [*inner, *map(positions.get, tail)],
                                {
                                    "bias_argument": getattr(bias.inputs[1], "index", None),  # None: computed
                                    "preload": preload,
                                },
                            )
                        )
                for start, members, params in starts:
                    for exit_name, binding in bindings.items():
                        steps = design.numerics["readouts"][exit_name]["steps"]
                        output_format = design.numerics["readouts"][exit_name]["output"]
                        bits = design.numerics["formats"][output_format]["bits"]
                        if steps not in ([], SCALED) or bits != (8 if steps else 32):
                            continue
                        covered, parameters = list(members), dict(params)
                        proof = {"dot": guards[guard], "source": source_dot}
                        if len(shape) == 3:
                            parameters["batch"] = shape[0]
                        if conv is not None:
                            parameters["direct_convolution"] = {**asdict(conv.window), "filters": conv.filters}
                        if steps == SCALED:
                            relu = _accumulator_consumer(
                                start, op.parent_block(), bias=False
                            )
                            if relu is not None and "relu_after_narrow" not in binding:
                                refusals.append({"root": index, "mapping": mapping, "exit": exit_name,
                                                 "code": "undeclared_relu", "at": positions[relu]})
                                continue
                            try:
                                consumers, scale, proof["readout"] = _scaled_exit(relu if relu is not None else start, bits)
                            except _CutRefused as refusal:
                                code, at = refusal.args
                                refusals.append({"root": index, "start": positions[start], "exit": exit_name,
                                                 "mapping": mapping, "code": code, "at": positions.get(at),
                                                 "operation": at.name,
                                                 "body": [o.name for o in at.body.block.ops] if at.name == "linalg.generic" else []})
                                continue
                            if any(consumer not in positions for consumer in consumers):
                                continue
                            if isinstance(scale, GroupedScale) and not scale.fits(binding["scale_columns"]):
                                refusals.append({"root": index, "mapping": mapping, "exit": exit_name,
                                                 "code": "scale_varies_within_a_store", "at": positions[consumers[-1]]})
                                continue
                            if relu is not None:
                                if min(scale_values(scale)) < 0:
                                    refusals.append({"root": index, "mapping": mapping, "exit": exit_name,
                                                     "code": "negative_scale_crosses_relu", "at": positions[relu]})
                                    continue
                                covered.append(positions[relu])
                                parameters["relu"] = True
                                proof["relu"] = "nondecreasing_readout_fixes_zero"
                            covered.extend(
                                positions[consumer] for consumer in consumers
                            )
                            parameters["scale"] = asdict(scale) if isinstance(scale, GroupedScale) else scale
                        if conv is not None and root is op:
                            covered.extend(map(positions.get, channels_last(ops[covered[-1]].results[0])))
                        region = {
                            "mapping": mapping,
                            "derivation": proof,
                            "ops": covered,
                            "exit": exit_name,
                            "fields": binding,
                            "parameters": parameters,
                            "original_sites": sorted(
                                {
                                    a.data
                                    for i in covered
                                    for a in ops[i].attributes.get(
                                        "prov.original_sites", ()
                                    )
                                }
                            ),
                            "tile_storage": design.tile_storage(mapping),
                        }
                        alternatives.append(len(regions))
                        regions.append(region)
                if len(regions) + len(refusals) == recorded:
                    # Every exit bound for this mapping has a readout these rules do not match.
                    refusals.append({"root": index, "mapping": mapping, "code": "no_supported_readout"})
        else:
            refusals.append({"root": index, "code": "unsupported_shape", "operation": op.name,
                             "shapes": [list(v.type.get_shape()) for v in (*op.inputs, op.outputs[0])]})
        choices.append(alternatives)
    from .residency import shared_operand_regions

    pairs = shared_operand_regions(design, ops, regions)
    base_count = len(regions)
    regions.extend(pairs)
    if regions_only:
        return {"regions": regions, "refusals": refusals}
    plans = []
    for assignment in product(*choices):
        if len(plans) == limit:
            return _report(design, regions, plans, False, limit, refusals)
        selected = [r for r in assignment if r is not None]
        plans.append(selected)
        # Replace a raw run by a shared-operand dispatch. Recurse to
        # cover multiple disjoint groups; keep the ordinary partition as well.
        alternatives = [selected]
        for pair_index, pair in enumerate(pairs, start=base_count):
            additions = []
            for plan in alternatives:
                members = [
                    i
                    for i in plan
                    if i < base_count
                    and len(regions[i]["ops"]) == 1
                    and regions[i]["mapping"] == pair["mapping"]
                    and regions[i]["exit"] == pair["exit"]
                    and regions[i]["ops"][0] in pair["ops"]
                ]
                if len(members) != len(pair["ops"]):
                    continue
                if len(plans) >= limit:
                    return _report(design, regions, plans, False, limit, refusals)
                updated = [i for i in plan if i not in members] + [pair_index]
                additions.append(updated)
                plans.append(updated)
            alternatives.extend(additions)
    accounted = {r["ops"][0] for r in regions} | {r["root"] for r in refusals}
    return _report(design, regions, plans, accounted.issuperset(sites), limit, refusals)


def _report(design, regions, plans, complete, limit, refusals):
    return {
        "schema": "merlin.dispatch_candidates",
        "design_sha256": design.sha256,
        "rules": [
            "bounded_signed_contraction_and_batch_slices",
            "broadcast_i32_preload",
            "positive_scale_relu",
            "single_use_uniform_scaled_exit",
            "shared_operand_tiles",
        ],
        "regions": regions,
        "partitions": plans,
        "refusals": refusals,
        "complete_for_rules": complete,
        "partition_limit": limit,
        "device_execution": "unverified",
    }
