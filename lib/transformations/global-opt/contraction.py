"""Structural matching of a bounded reduction with an optional uniform scaled exit."""

import math
from itertools import product

from merlin.compiler.frontend import ir
from merlin.contracts import scalar
from merlin.contracts.readout import SCALED


def _bounded_dot(design, mapping, k):
    row = design.software["mappings"][mapping]
    rule = design.numerics["reductions"][row["reduction"]]
    if rule["unsupported"] or not design.tile_storage(mapping)["fits"]:
        return False
    formats = design.numerics["formats"]
    if [formats[rule[key]]["bits"] for key in ("operand", "accumulator", "result")] != [
        8,
        32,
        32,
    ]:
        return False
    functions = design.numerics["functions"]
    partial = formats[rule["partial_sum"]]["bits"]
    if min(k, row["tile"][2]) * 128**2 >= 2 ** (partial - 1) or k * 128**2 >= 2**31:
        return False
    # Recognize addition and MAC modulo the declared return width. Compare
    # expression trees with the actual port names and constants of this design.
    for role, equations in {
        "mac": ["{C} + {A} * {B}", "(({C} + {A} * {B} + sign) & mask) - sign"],
        "add": ["{A} + {B}"],
        "readout": ["{A}"],
    }.items():
        fn = functions[rule[role]]
        names = dict(zip(("A", "B", "C"), (arg[0] for arg in fn["arguments"])))
        if not any(
            scalar(
                fn["name"],
                fn["arguments"],
                fn["result"],
                eq.format(**names),
                constants={"sign": 1 << (partial - 1), "mask": (1 << partial) - 1},
            )["expression"]
            == fn["expression"]
            for eq in equations
        ):
            return False
    return True


def _const(value):
    owner = value.owner
    if getattr(owner, "name", "") == "arith.constant":
        attr = owner.properties["value"]
        if hasattr(attr, "value"):
            return attr.value.data
    return None


def _elementwise_term(op, value, term):
    """Compose a pure identity-indexed tensor map with its producer expression."""
    if (
        op.name != "linalg.generic"
        or len(op.outputs) != 1
        or len(op.results) != 1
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
        else:
            return None
    unary = {"arith.sitofp", "math.roundeven", "arith.fptosi"}
    binary = {"arith.mulf", "arith.maximumf", "arith.minimumf", "arith.maxsi"}
    for inst in body.ops:
        if inst.name == "arith.constant":
            env[inst.results[0]] = (
                "const",
                str(inst.results[0].type),
                _const(inst.results[0]),
            )
            continue
        args = [env.get(v) for v in inst.operands]
        if None in args:
            return None
        if inst.name == "linalg.yield":
            return args[0]
        if flags := inst.properties.get("fastmath"):
            if flags.data:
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
                ("arith.cmpf", 4): "arith.maximumf",
                ("arith.cmpf", 2): "arith.minimumf",
            }.get(cond[0])
            if name is None:
                return None
            args = [false, true]
        elif name not in unary | binary:
            return None
        if name in binary and args[0][0] == "const":
            args.reverse()
        env[inst.results[0]] = (name, str(inst.results[0].type), *args)
    return None


def _scaled_exit(producer):
    # Match the scalar equation across materialization boundaries. All partial
    # results must have a single use before we can eliminate their tensors.
    value = producer.results[0]
    start = ("arg", "i32")
    term = start
    members = []
    while len(members) < 6:
        uses = list(value.uses)
        if len(uses) != 1:
            return None
        consumer = uses[0].operation
        term = _elementwise_term(consumer, value, term)
        if term is None:
            return None
        value = consumer.results[0]
        members.append(consumer)
        if term[:2] == ("arith.fptosi", "i8"):
            break
    else:
        return None
    clamp = term[2]
    for name, bound in [("arith.minimumf", 127), ("arith.maximumf", -128)]:
        if clamp[:2] != (name, "f32") or clamp[3] != ("const", "f32", bound):
            return None
        clamp = clamp[2]
    if clamp[:2] != ("math.roundeven", "f32"):
        return None
    mul = clamp[2]
    if (
        mul[:2] != ("arith.mulf", "f32")
        or mul[2] != ("arith.sitofp", "f32", start)
        or mul[3][:2] != ("const", "f32")
    ):
        return None
    scale = mul[3][2]
    return (
        (members, scale)
        if math.isfinite(scale)
        and abs(scale) * 2**31 <= float.fromhex("0x1.fffffep127")
        else None
    )


def _identity(mapping):
    return mapping.is_minor_identity() and len(mapping.results) == mapping.num_dims == 2


def _accumulator_consumer(producer, block, *, bias):
    uses = list(producer.results[0].uses)
    if len(uses) != 1:
        return None
    op = uses[0].operation
    if (
        op.name != "linalg.generic"
        or len(op.inputs) != (2 if bias else 1)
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
        op.inputs[1] not in block.args
        or ir.element_type(op.inputs[1].type) != "i32"
        or op.inputs[1].type.get_shape() != (value.type.get_shape()[1],)
        or str(op.indexing_maps.data[1].data) != "(d0, d1) -> (d1)"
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


def discover(design, text, *, limit=256):
    if type(limit) != int or limit < 1:
        raise ValueError("positive enumeration limit required")
    module = ir.parse(text)
    module.verify()
    ops = list(ir.entry_function(module).body.block.ops)
    choices, regions = [], []
    guards = {}
    for index, op in enumerate(ops):
        if not ir.integer_contraction(op):
            continue
        alternatives = [None]
        shape = op.inputs[0].type.get_shape()
        rhs = op.inputs[1].type.get_shape()
        out = op.outputs[0].type.get_shape()
        if (
            len(shape) in (2, 3)
            and len(rhs) == len(shape)
            and shape[:-2] == rhs[:-2]
            and shape[-1] == rhs[-2]
            and out == (*shape[:-1], rhs[-1])
        ) and all(d > 0 for v in op.inputs for d in v.type.get_shape()):
            for mapping, bindings in design.software.get(
                "readout_bindings", {}
            ).items():
                guard = (mapping, shape[-1])
                if guard not in guards:
                    guards[guard] = _bounded_dot(design, *guard)
                if not guards[guard]:
                    continue
                starts = [(op, [index], {})]
                preload = next(
                    (
                        b["bias_preload"]
                        for b in bindings.values()
                        if "bias_preload" in b
                    ),
                    None,
                )
                if preload:
                    bias = _accumulator_consumer(op, op.parent_block(), bias=True)
                    if bias is not None:
                        starts.append(
                            (
                                bias,
                                [index, ops.index(bias)],
                                {
                                    "bias_argument": bias.inputs[1].index,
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
                        if len(shape) == 3:
                            parameters["batch"] = shape[0]
                        if steps == SCALED:
                            relu = _accumulator_consumer(
                                start, op.parent_block(), bias=False
                            )
                            if relu is not None and "relu_after_narrow" not in binding:
                                continue
                            match = _scaled_exit(relu if relu is not None else start)
                            if match is None:
                                continue
                            consumers, scale = match
                            if relu is not None:
                                if scale < 0:
                                    continue
                                covered.append(ops.index(relu))
                                parameters["relu"] = True
                            covered.extend(
                                ops.index(consumer) for consumer in consumers
                            )
                            parameters["scale"] = scale
                        region = {
                            "mapping": mapping,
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
        choices.append(alternatives)
    from .residency import shared_operand_regions

    pairs, pairs_complete = shared_operand_regions(design, ops, regions, limit=limit)
    base_count = len(regions)
    regions.extend(pairs)
    plans = []
    for assignment in product(*choices):
        if len(plans) == limit:
            return _report(design, regions, plans, False, limit)
        selected = [r for r in assignment if r is not None]
        plans.append(selected)
        # Replace two raw dispatches by a shared-operand dispatch. Recurse to
        # cover multiple disjoint pairs; keep the ordinary partition as well.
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
                if len(members) != 2:
                    continue
                if len(plans) >= limit:
                    return _report(design, regions, plans, False, limit)
                updated = [i for i in plan if i not in members] + [pair_index]
                additions.append(updated)
                plans.append(updated)
            alternatives.extend(additions)
    return _report(design, regions, plans, pairs_complete, limit)


def _report(design, regions, plans, complete, limit):
    return {
        "schema": "merlin.dispatch_candidates.v1",
        "design_sha256": design.sha256,
        "rules": [
            "bounded_signed_contraction_and_batch_slices",
            "broadcast_i32_preload",
            "positive_scale_relu",
            "single_use_uniform_scaled_exit",
            "two_products_shared_tile",
        ],
        "regions": regions,
        "partitions": plans,
        "complete_for_rules": complete,
        "partition_limit": limit,
        "device_execution": "unverified",
    }
