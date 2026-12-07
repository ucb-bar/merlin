"""Share exact immutable tensor views, integer-to-float casts and pure elementwise computations.

Only provenance differs in a match. Complete source metadata is retained on
each surviving operation; no target placement, floating reassociation, opaque
call purity or memory alias premise is inferred here.

``PURE_ELEMENTWISE_FEATURE`` additionally shares identical ``linalg.generic``
and ``linalg.reduce`` computations whose scalar body is made only of ``Pure``
``arith``/``math`` operations and ``linalg.index``. An all-parallel generic
overwrites its unread ``tensor.empty`` seed, so only the seed's type must match;
a reduction reads its seeds, so each must hold the same value: the same SSA
value, or one scalar filled or splatted into a static tensor. A value another
operation writes into is never shared. Two such operations over the same SSA operands compute the same
tensor under the default floating-point environment, so the selection refuses
``strictfp`` and never reassociates, approximates or reads through memory.

The optional pass ``pure-tensor-cse`` selects that rule by default for
whole-model preparation and ordinary serial host lowering. Opt out with
``--no-pass pure-tensor-cse``, ``MERLIN_PASSES=-pure-tensor-cse`` or
``MERLIN_PURE_TENSOR_CSE=0``; an explicit feature selection still applies.
"""

from __future__ import annotations

import io

FEATURE = "share_exact_tensor_preparations"
PURE_ELEMENTWISE_FEATURE = "share_pure_elementwise_tensor_computations"
#: The optional pass (:mod:`.optional_passes`) that selects the elementwise rule by default.
PASS_NAME = "pure-tensor-cse"

#: Registered side-effect-free scalar operations that the pinned xDSL does not mark ``Pure``.
_PURE_WITHOUT_TRAIT = frozenset({"arith.extsi", "linalg.index"})


def _strict(op):
    return any("strictfp" in k or "strictfp" in str(v) for p in op.walk()
               for k, v in (*p.attributes.items(), *p.properties.items()))


def _supported(op):
    from xdsl.dialects.builtin import Float32Type, IntegerType, NoneAttr, TensorType

    if _strict(op):
        return False
    for value in (*op.operands, *op.results):
        if isinstance(value.type, TensorType) and (
            not isinstance(value.type.encoding, NoneAttr) or any(d < 0 for d in value.type.get_shape())
        ):
            return False
    if op.name == "arith.constant":
        return not op.operands and not op.regions and len(op.results) == 1
    if op.name in {"tensor.extract_slice", "tensor.collapse_shape", "tensor.expand_shape", "tensor.cast",
                   "tensor.splat"}:
        return not op.regions and len(op.results) == 1 and isinstance(op.results[0].type, TensorType)
    if (op.name not in {"linalg.generic", "linalg.transpose"} or len(op.operands) != 2
            or len(op.results) != 1 or len(op.regions) != 1 or len(op.regions[0].blocks) != 1
            or any(not isinstance(v.type, TensorType) for v in (*op.operands, *op.results))
            or op.results[0].type != op.operands[1].type):
        return False
    allowed = {"indexing_maps", "iterator_types", "operandSegmentSizes", "permutation"}
    if any(k not in allowed and not k.startswith("prov.") for k in (*op.attributes, *op.properties)):
        return False
    block = op.regions[0].block
    if len(block.args) != 2 or block.args[1].uses:
        return False
    body = list(block.ops)
    copy = len(body) == 1 and body[0].name == "linalg.yield" and tuple(body[0].operands) == (block.args[0],)
    if op.name == "linalg.transpose":
        return copy
    if copy:
        return _parallel_output(op)
    if not (len(body) == 2 and body[0].name == "arith.sitofp" and body[1].name == "linalg.yield"
            and tuple(body[0].operands) == (block.args[0],)
            and tuple(body[1].operands) == (body[0].results[0],) and not body[0].regions
            and all(k.startswith("prov.") for k in (*body[0].attributes, *body[0].properties))):
        return False
    integer = block.args[0].type
    # These casts are exact under every rounding mode and raise no FP flags.
    if not isinstance(integer, IntegerType) or integer.width.data not in (8, 16):
        return False
    if not isinstance(body[0].results[0].type, Float32Type):
        return False
    return _parallel_output(op)


def _pure_scalar_body(op):
    from xdsl.traits import Pure

    block = op.regions[0].block
    return all(
        inner.name == "linalg.yield" or (
            not inner.regions and inner.name.startswith(("arith.", "math.", "linalg.index"))
            and (inner.has_trait(Pure) or inner.name in _PURE_WITHOUT_TRAIT)
        )
        for inner in block.ops
    )


def _static_tensor(value):
    from xdsl.dialects.builtin import NoneAttr, TensorType

    return (isinstance(value.type, TensorType) and isinstance(value.type.encoding, NoneAttr)
            and all(d > 0 for d in value.type.get_shape()))


def _structural_attributes_only(op, allowed):
    return all(k in allowed or k.startswith("prov.") for k in (*op.attributes, *op.properties))


def _closed_generic(op):
    """A single-result generic over static tensors with only structural attributes and a pure body."""
    if (op.name != "linalg.generic" or _strict(op) or len(op.results) != 1 or len(op.outputs) != 1
            or len(op.regions) != 1 or len(op.regions[0].blocks) != 1):
        return False
    if not _structural_attributes_only(op, {"indexing_maps", "iterator_types", "operandSegmentSizes"}):
        return False
    if not all(_static_tensor(v) for v in (*op.operands, *op.results)):
        return False
    return (op.results[0].type == op.outputs[0].type and len(op.regions[0].block.args) == len(op.operands)
            and len(op.indexing_maps) == len(op.operands) and _pure_scalar_body(op))


def _pure_elementwise(op):
    """An all-parallel generic that writes every output element and never reads its seed."""
    return _closed_generic(op) and not op.regions[0].block.args[-1].uses and _parallel_output(op)


def _pure_reduction(op):
    """A generic with a reduction iterator. Its seed is read, so a match needs the same seed value."""
    from xdsl.dialects.linalg.attrs import IteratorType

    return _closed_generic(op) and any(i.data == IteratorType.REDUCTION for i in op.iterator_types)


def _pure_fill(op):
    """A scalar broadcast into a static tensor."""
    from xdsl.dialects.builtin import TensorType

    return (op.name == "linalg.fill" and not _strict(op) and len(op.results) == 1 and len(op.inputs) == 1
            and len(op.outputs) == 1 and not isinstance(op.inputs[0].type, TensorType)
            and _static_tensor(op.outputs[0]) and op.results[0].type == op.outputs[0].type
            and _structural_attributes_only(op, {"operandSegmentSizes"}) and _pure_scalar_body(op))


def _pure_named_reduction(op):
    """A ``linalg.reduce`` over static tensors with a pure combiner; it reads every seed."""
    if (op.name != "linalg.reduce" or _strict(op) or len(op.regions) != 1 or len(op.regions[0].blocks) != 1
            or not op.results or len(op.operands) != 2 * len(op.results)):
        return False
    if not _structural_attributes_only(op, {"dimensions", "operandSegmentSizes"}):
        return False
    seeds = op.operands[len(op.results):]
    return (all(_static_tensor(v) for v in (*op.operands, *op.results))
            and tuple(v.type for v in op.results) == tuple(v.type for v in seeds) and _pure_scalar_body(op))


def _seed_count(op, pure_elementwise):
    """How many trailing seed operands ``op`` reads, or 0 when it overwrites an unread seed."""
    if not pure_elementwise:
        return 0
    if _pure_named_reduction(op):
        return len(op.results)
    return 1 if _pure_reduction(op) else 0


def _eligible(op, pure_elementwise):
    return _supported(op) or (pure_elementwise and (
        _pure_elementwise(op) or _pure_reduction(op) or _pure_named_reduction(op)))


#: Tensor operations whose operand at this index is the destination they write into.
_INSERT_DESTINATION = {"tensor.insert": 1, "tensor.insert_slice": 1, "tensor.parallel_insert_slice": 1}


def _written_into(op):
    """Whether an operation writes into one of ``op``'s results as its destination.

    Sharing such a value between two writers forces bufferization to copy it
    for one of them, which can cost more than computing it twice.
    """
    for value in op.results:
        for use in value.uses:
            user = use.operation
            if user.name.startswith("linalg."):
                # Destination operands trail the inputs: ``outputs``, or ``init`` on reduce/broadcast.
                destinations = getattr(user, "outputs", None)
                if destinations is None:
                    destinations = getattr(user, "init", None)
                if destinations is not None and not isinstance(destinations, tuple):
                    destinations = (destinations,)
                if destinations and use.index >= len(user.operands) - len(destinations):
                    return True
            if _INSERT_DESTINATION.get(user.name) == use.index:
                return True
    return False


def _seed_signature(seed):
    """The value a reduction seed holds: one scalar filled or splatted into a static tensor, else itself."""
    from xdsl.dialects import tensor

    owner = seed.owner
    if (getattr(owner, "name", None) == "linalg.fill" and _pure_fill(owner)
            and isinstance(owner.outputs[0].owner, tensor.EmptyOp)):
        return ("splat", owner.inputs[0], seed.type)
    if (getattr(owner, "name", None) == "tensor.splat" and len(owner.operands) == 1 and _static_tensor(seed)
            and _structural_attributes_only(owner, set())):
        return ("splat", owner.operands[0], seed.type)
    return seed


def _parallel_output(op):
    from xdsl.dialects.linalg.attrs import IteratorType
    from xdsl.ir.affine import AffineMap

    maps = op.indexing_maps
    rank = len(op.results[0].type.get_shape())
    return (all(i.data == IteratorType.PARALLEL for i in op.iterator_types)
            and len(op.iterator_types) == rank and len(maps) == len(op.operands)
            and maps.data[-1].data == AffineMap.identity(rank))


def _stripped(op):
    clone = op.clone()
    for inner in clone.walk():
        for attrs in (inner.attributes, inner.properties):
            for name in tuple(attrs):
                if name.startswith("prov."):
                    del attrs[name]
    return clone


def _retain_provenance(kept, removed):
    from xdsl.dialects.builtin import ArrayAttr, DictionaryAttr

    for left, right in zip(kept.walk(), removed.walk(), strict=True):
        records = []
        for operation in (left, right):
            previous = operation.attributes.get("prov.cse_sources")
            if isinstance(previous, ArrayAttr):
                records.extend(previous.data)
            else:
                metadata = {k: v for k, v in operation.attributes.items() if k.startswith("prov.")}
                if metadata:
                    records.append(DictionaryAttr(metadata))
        if records:
            left.attributes["prov.cse_sources"] = ArrayAttr(tuple(dict.fromkeys(records)))
        for name in ("prov.source_node_ids", "prov.origin_node_ids"):
            arrays = [o.attributes.get(name) for o in (left, right)]
            if all(a is None or isinstance(a, ArrayAttr) for a in arrays):
                values = tuple(dict.fromkeys(v for a in arrays if a is not None for v in a.data))
                if values:
                    left.attributes[name] = ArrayAttr(values)


def _returned(op):
    # The selected upstream output conversion cannot materialize one tensor
    # returned twice, so two directly returned duplicates stay separate. A
    # shared producer of distinct returned values is ordinary storage.
    return any(use.operation.name == "func.return" for value in op.results for use in value.uses)


def deduplicate_tensor_preparation(module, *, pure_elementwise: bool = False) -> dict:
    """CSE in each sequential block; candidates never cross a region boundary.

    ``pure_elementwise`` also admits the generic elementwise computations
    described in the module documentation. False keeps the exact preparation
    contract byte-identical.
    """
    from collections import Counter

    from xdsl.dialects import tensor

    counts = Counter()
    for function in tuple(module.walk()):
        if function.name != "func.func" or not function.regions or any(
            "strictfp" in k or "strictfp" in str(v)
            for k, v in (*function.attributes.items(), *function.properties.items())
        ):
            continue
        for block in function.regions[0].blocks:
            candidates = {}
            for op in tuple(block.ops):
                if not _eligible(op, pure_elementwise):
                    continue
                if pure_elementwise and _written_into(op):
                    continue
                operands = tuple(op.operands)
                seeds = ()
                read = _seed_count(op, pure_elementwise)
                if read:
                    # A reduction reads its seeds: each must hold the same value as its counterpart.
                    seeds = operands[-read:]
                    operands = (*operands[:-read], *(_seed_signature(seed) for seed in seeds))
                elif op.name.startswith("linalg."):
                    # The whole seed is overwritten unread, so only its type matters.
                    if not isinstance(operands[-1].owner, tensor.EmptyOp):
                        continue
                    operands, seeds = operands[:-1], operands[-1:]
                key = (op.name, operands, tuple(v.type for v in op.results))
                normalized = _stripped(op)
                match = None
                for previous in candidates.get(key, ()):
                    other = _stripped(previous)
                    context = dict(zip(seeds, previous.operands[len(previous.operands) - len(seeds):]))
                    equivalent = normalized.is_structurally_equivalent(other, context)
                    other.drop_all_references()
                    if equivalent and not (_returned(op) and _returned(previous)):
                        match = previous
                        break
                normalized.drop_all_references()
                if match is None:
                    candidates.setdefault(key, []).append(op)
                    continue
                _retain_provenance(match, op)
                for before, after in zip(op.results, match.results, strict=True):
                    before.replace_all_uses_with(after)
                block.erase_op(op)
                counts[op.name] += 1
    module.verify()
    return dict(sorted(counts.items()))


def rewrite_text(source: str, *, pure_elementwise: bool = False) -> tuple[str, dict]:
    from xdsl.printer import Printer

    from merlin.frontends.linalg_mlir import parse_mlir_text

    module = parse_mlir_text(source)
    report = deduplicate_tensor_preparation(module, pure_elementwise=pure_elementwise)
    if not report:
        return source, report
    output = io.StringIO()
    Printer(stream=output, print_generic_format=True).print_op(module)
    return output.getvalue(), report


def share_by_default(source: str) -> tuple[str, dict, str | None]:
    """The default selection over text: ``(output, rewrites, refusal)``.

    Nothing changes unless something merges. A source the pinned xDSL parser
    cannot read or verify keeps its bytes (``unparsed_source``); textual and
    stock routes read such sources without xDSL. Only reading is excused: a
    failure after it is a fault in the rewrite.
    """
    from xdsl.printer import Printer
    from xdsl.utils.exceptions import ParseError, VerifyException

    from merlin.frontends.linalg_mlir import parse_mlir_text

    try:
        module = parse_mlir_text(source)
        module.verify()
    except (ParseError, VerifyException):
        return source, {}, "unparsed_source"
    rewrites = deduplicate_tensor_preparation(module, pure_elementwise=True)
    if not rewrites:
        return source, {}, None
    output = io.StringIO()
    Printer(stream=output, print_generic_format=True).print_op(module)
    return output.getvalue(), rewrites, None


def ensure_registered():
    from .impr_features import ImprFeature, known, register

    if FEATURE not in known():
        register(ImprFeature(
            name=FEATURE,
            action_class="PASS",
            description=(
                "Share identical static immutable tensor views and exact i8/i16-to-f32 preparations, "
                "retaining all merged provenance; explicit and default off."
            ),
        ))
    if PURE_ELEMENTWISE_FEATURE not in known():
        register(ImprFeature(
            name=PURE_ELEMENTWISE_FEATURE,
            action_class="PASS",
            description=(
                "Also share identical linalg.generic and linalg.reduce computations with pure "
                "arith/math bodies over the same SSA operands and equal-valued seeds; never shares "
                "a destination; assumes the default floating-point environment, refuses strictfp, "
                "retains merged provenance. Selected by default through the pure-tensor-cse pass."
            ),
            implies=frozenset({FEATURE}),
        ))
    return FEATURE


def selected_by_default() -> bool:
    """Whether the default selection is on: the active pass selection, else ``MERLIN_PURE_TENSOR_CSE``."""
    import os

    from .optional_passes import switched

    return switched(PASS_NAME, os.environ.get("MERLIN_PURE_TENSOR_CSE", "1") != "0")


#: Receipt written by :func:`share_before_routing` in the caller's work directory.
BEFORE_ROUTING_RECEIPT = "tensor-cse-before-routing.json"
BEFORE_ROUTING_SOURCE = "model.tensor-cse-before-routing.mlir"


def _source_bound_routing(device, caller_transform):
    """Why a device selection cannot see a rewritten source, or None when it can."""
    if caller_transform or any(getattr(device, name, None) is not None
                               for name in ("prepared_transform", "post_offload_transform")):
        # A caller callback was written against the unshared source.
        return "caller_source_transform"
    if device is None:
        return None
    if any(getattr(device, name, None) is not None
           for name in ("exact_selection", "catalog_manifest", "catalog_object", "catalog_builder",
                        "offload_selection", "connected_spatial", "quantized_sum")):
        # These bind source bytes, operation ordinals, digests or named source operations
        # chosen against the unshared source.
        return "exact_source_selection"
    if getattr(device, "require_complete_groups", False) or getattr(device, "sibling_source", None) is not None:
        # These routes place device groups while preparing the source, before this point.
        return "routed_during_preparation"
    return None


def share_before_routing(prepared, work, *, device=None, caller_transform=False, explicit=True):
    """Share pure tensor computations in a prepared source before device routing reads it.

    Placement then sees one producer where the frontend emitted one per
    consumer. A device selection bound to exact source bytes or operations, one
    that routed during preparation, or a caller source transform keeps the
    original source; the receipt records that refusal. Returns the path routing
    should read.

    ``explicit`` is an explicit feature selection: it always writes a receipt and
    raises on a source it cannot parse. The default writes nothing and keeps the
    source unless something merges.
    """
    from pathlib import Path

    from merlin.common.digest import sha256_text
    from merlin.common.jsonio import write_pretty_json

    prepared, work = Path(prepared), Path(work)
    source = prepared.read_text(encoding="utf-8")
    refusal = _source_bound_routing(device, caller_transform)
    if refusal:
        output, rewrites = source, {}
    elif explicit:
        output, rewrites = rewrite_text(source, pure_elementwise=True)
    else:
        output, rewrites, refusal = share_by_default(source)
    if not explicit and not rewrites:
        return prepared
    work.mkdir(parents=True, exist_ok=True)
    selected = prepared
    if rewrites:
        selected = work / BEFORE_ROUTING_SOURCE
        selected.write_text(output, encoding="utf-8")
    write_pretty_json(work / BEFORE_ROUTING_RECEIPT, {
        "schema": "merlin.tensor_cse_before_routing.v1",
        "source_sha256": sha256_text(source),
        "output_sha256": sha256_text(output),
        "rewrites": rewrites,
        "refusal": refusal,
        "provenance": "all merged metadata retained; source and origin IDs unioned",
        "hardware_cycles": "not_measured",
    })
    return selected
