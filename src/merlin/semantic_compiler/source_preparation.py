"""Replayable source preparation with separately selected numerical changes."""

from .constant_folding import fold_source_constants, verify_constant_folding
from .constant_math_backend import MathHelper, validate_policy
from .constant_math_precision import prepare_constant_math, verify_constant_math

_LEGACY_SCHEMA = "merlin.source_preparation.v1"
# Exact folding inside an opted-in constant-math preparation folds up to this
# many elements per round, so large exact constant masks and their broadcasts
# do not consume the alternating math rounds one 65536-element slice at a time.
EXACT_ROUND_ELEMENTS = 1 << 22
SCHEMA = "merlin.source_preparation.v2"
_VIEWS_SCHEMA = "merlin.source_preparation.v3"
_EMBEDDING_SCHEMA = "merlin.source_preparation.v4"
_PRUNED_SCHEMA = "merlin.source_preparation.v5"
_SCHEDULE_SCHEMA = "merlin.source_preparation.v6"
_LAYOUT_SCHEMA = "merlin.source_preparation.v7"
_REPRESENTATION_SCHEMA = "merlin.source_preparation.v8"
_VALUE_SCHEMA = "merlin.source_preparation.v9"
_SESSION_SCHEMA = "merlin.source_preparation.v10"


def prepare_source(
    source,
    *,
    constant_math_policy=None,
    include_tensor_constants=True,
    removable_inputs=(),
    input_schedules=(),
    layout_rules=None,
    representation_rules=None,
    value_rules=None,
    session_invariant_inputs=(),
    session_part=None,
):
    """Prepare the source, lift finite input schedules, then drop unread caller-named inputs.

    ``input_schedules`` pairs a declared input with every exact value it takes
    across invocations; its constant closure is evaluated per value and the
    closure frontier becomes runtime inputs (see ``input_schedule``).
    ``removable_inputs`` names boundary inputs the caller binds outside the
    invocation ABI (immutable parameters); empty keeps every declared input.
    """
    source, record = _prepare_embedded_source(
        source, constant_math_policy=constant_math_policy, include_tensor_constants=include_tensor_constants
    )
    if layout_rules is not None:
        from .layout_propagation import propagate_layouts

        before = source
        source, layouts = propagate_layouts(source, layout_rules)
        if layouts["original_nodes"]:
            record = {
                "schema": _LAYOUT_SCHEMA,
                "before_digest": before.digest(),
                "after_digest": source.digest(),
                "prepared": record,
                "layouts": layouts,
                "limits": record.get("limits", []),
            }
    if representation_rules is not None:
        from .representation_folding import fold_representations

        before = source
        source, folded = fold_representations(source, representation_rules)
        if folded["original_nodes"]:
            record = {
                "schema": _REPRESENTATION_SCHEMA,
                "before_digest": before.digest(),
                "after_digest": source.digest(),
                "prepared": record,
                "representations": folded,
                "limits": record.get("limits", []),
            }
    if value_rules is not None:
        from .value_numbering import number_values

        before = source
        source, merged = number_values(source, value_rules)
        if merged["merged"]:
            record = {
                "schema": _VALUE_SCHEMA,
                "before_digest": before.digest(),
                "after_digest": source.digest(),
                "prepared": record,
                "values": merged,
                "limits": record.get("limits", []),
            }
    if input_schedules:
        source, record = _lift_schedules(
            source, record, input_schedules, constant_math_policy, include_tensor_constants
        )
    if session_part is not None:
        from .session_hoisting import split_session

        before = source
        source, session = split_session(
            source, session_invariant_inputs, removable_inputs, session_part, value_rules
        )
        record = {
            "schema": _SESSION_SCHEMA,
            "before_digest": before.digest(),
            "after_digest": source.digest(),
            "prepared": record,
            "session": session,
            "limits": record.get("limits", []),
        }
    if not removable_inputs:
        return source, record
    from .input_pruning import prune_unused_inputs

    before = source
    source, pruned = prune_unused_inputs(source, removable_inputs)
    if not pruned["removed"]:
        return source, record
    return source, {
        "schema": _PRUNED_SCHEMA,
        "before_digest": before.digest(),
        "after_digest": source.digest(),
        "prepared": record,
        "pruned_inputs": pruned,
        "limits": record.get("limits", []),
    }


def _closure_preparation(constant_math_policy, include_tensor_constants):
    def prepare(request):
        return _prepare_embedded_source(
            request, constant_math_policy=constant_math_policy, include_tensor_constants=include_tensor_constants
        )

    return prepare


def _lift_schedules(source, record, input_schedules, constant_math_policy, include_tensor_constants):
    from .input_schedule import lift_input_schedule

    before, receipts = source, []
    prepare = _closure_preparation(constant_math_policy, include_tensor_constants)
    for input_id, values in input_schedules:
        source, receipt = lift_input_schedule(source, input_id, list(values), prepare)
        receipts.append(receipt)
    return source, {
        "schema": _SCHEDULE_SCHEMA,
        "before_digest": before.digest(),
        "after_digest": source.digest(),
        "prepared": record,
        "schedules": receipts,
        "closure_preparation": {
            "constant_math_policy": constant_math_policy,
            "include_tensor_constants": include_tensor_constants,
        },
        "limits": record.get("limits", []),
    }


def _prepare_embedded_source(source, *, constant_math_policy=None, include_tensor_constants=True):
    """Prepare exact indexing, numerical changes, then lookups made constant by folding."""
    from .constant_embedding import rewrite_constant_embeddings

    source, record = _prepare_indexed_source(
        source, constant_math_policy=constant_math_policy, include_tensor_constants=include_tensor_constants
    )
    before = source
    source, embeddings = rewrite_constant_embeddings(source)
    if not embeddings["rewrites"]:
        return source, record
    return source, {
        "schema": _EMBEDDING_SCHEMA,
        "before_digest": before.digest(),
        "after_digest": source.digest(),
        "prepared": record,
        "embeddings": embeddings,
        "limits": record.get("limits", []),
    }


def _prepare_indexed_source(source, *, constant_math_policy=None, include_tensor_constants=True):
    """Prepare exact indexing before separately selected numerical changes."""
    from .affine_views import fuse_affine_views

    original = source
    source, views = fuse_affine_views(source)
    source, numerical = _prepare_numerical_source(
        source,
        constant_math_policy=constant_math_policy,
        include_tensor_constants=include_tensor_constants,
    )
    if not views["rewrites"]:
        return source, numerical
    return source, {
        "schema": _VIEWS_SCHEMA,
        "before_digest": original.digest(),
        "after_digest": source.digest(),
        "views": views,
        "numerical": numerical,
        "limits": numerical.get("limits", []),
    }


def _prepare_numerical_source(source, *, constant_math_policy=None, include_tensor_constants=True):
    """Keep exact folding as the default; mathematical power needs an opt-in."""
    if constant_math_policy is None:
        return fold_source_constants(source, eliminate_dead=True, include_tensor_ops=include_tensor_constants)
    policy = validate_policy(constant_math_policy)
    helper = MathHelper.selected(policy)
    original, stages, remaining = source, [], policy["element_budget"]
    limited = []
    for _ in range(policy["max_rounds"]):
        source, receipt = fold_source_constants(
            source,
            element_budget=EXACT_ROUND_ELEMENTS,
            eliminate_dead=True,
            include_tensor_ops=include_tensor_constants,
        )
        stages.append({"kind": "exact_constants", "receipt": receipt})
        source, receipt = prepare_constant_math(source, policy, helper=helper, element_limit=remaining)
        stages.append({"kind": "math_precision", "receipt": receipt})
        remaining -= receipt["element_work"]
        limited = [row for row in receipt["deferred"] if row["status"] == "resource_limit"]
        if limited or not receipt["folds"]:
            break
    deferred = receipt["deferred"]
    source, receipt = fold_source_constants(
        source, element_budget=EXACT_ROUND_ELEMENTS, eliminate_dead=True, include_tensor_ops=include_tensor_constants
    )
    stages.append({"kind": "exact_constants", "receipt": receipt})
    # After the final exact fold, a formerly runtime dependency may have become
    # constant. It needs another round; absence of that budget is inconclusive.
    if not limited:
        limited = [
            {"node": row["node"], "status": "resource_limit", "reason": "constant math preparation round budget"}
            for row in deferred
            if row["reason"] == "runtime power operand"
            and all(source.node(key).effect == "constant" for key in source.node(row["node"]).inputs)
        ]
    return source, {
        "schema": SCHEMA if include_tensor_constants else _LEGACY_SCHEMA,
        "before_digest": original.digest(),
        "after_digest": source.digest(),
        "policy": policy,
        "stages": stages,
        "limits": limited,
    }


def verify_source_preparation(source, record, layout_rules=None, representation_rules=None, value_rules=None):
    """Reconstruct the source and replay stage order, limits and numerical policy."""
    if isinstance(record, dict) and record.get("schema") == _SESSION_SCHEMA:
        from .session_hoisting import verify_session_hoisting

        if (
            set(record) != {"schema", "before_digest", "after_digest", "prepared", "session", "limits"}
            or record["after_digest"] != source.digest()
            or not isinstance(record["prepared"], dict)
            or record["prepared"].get("schema") in {_SESSION_SCHEMA, _PRUNED_SCHEMA}
            or record["limits"] != record["prepared"].get("limits", [])
        ):
            raise ValueError("source preparation session receipt has invalid fields or identity")
        prepared = verify_session_hoisting(source, record["session"], value_rules)
        if prepared.digest() != record["before_digest"]:
            raise ValueError("source preparation session input changed")
        return verify_source_preparation(prepared, record["prepared"], layout_rules, representation_rules, value_rules)
    if isinstance(record, dict) and record.get("schema") == _VALUE_SCHEMA:
        from .value_numbering import verify_value_numbering

        if (
            set(record) != {"schema", "before_digest", "after_digest", "prepared", "values", "limits"}
            or record["after_digest"] != source.digest()
            or not isinstance(record["prepared"], dict)
            or record["prepared"].get("schema") in {_VALUE_SCHEMA, _SCHEDULE_SCHEMA, _PRUNED_SCHEMA, _SESSION_SCHEMA}
            or record["limits"] != record["prepared"].get("limits", [])
        ):
            raise ValueError("source preparation value numbering receipt has invalid fields or identity")
        prepared = verify_value_numbering(source, record["values"], value_rules)
        if prepared.digest() != record["before_digest"]:
            raise ValueError("source preparation value numbering input changed")
        return verify_source_preparation(prepared, record["prepared"], layout_rules, representation_rules)
    if isinstance(record, dict) and record.get("schema") == _REPRESENTATION_SCHEMA:
        from .representation_folding import verify_representation_folding

        if (
            set(record) != {"schema", "before_digest", "after_digest", "prepared", "representations", "limits"}
            or record["after_digest"] != source.digest()
            or not isinstance(record["prepared"], dict)
            or record["prepared"].get("schema") in {_REPRESENTATION_SCHEMA, _SCHEDULE_SCHEMA, _PRUNED_SCHEMA, _SESSION_SCHEMA}
            or record["limits"] != record["prepared"].get("limits", [])
        ):
            raise ValueError("source preparation representation receipt has invalid fields or identity")
        prepared = verify_representation_folding(source, record["representations"], representation_rules)
        if prepared.digest() != record["before_digest"]:
            raise ValueError("source preparation representation input changed")
        return verify_source_preparation(prepared, record["prepared"], layout_rules)
    if isinstance(record, dict) and record.get("schema") == _LAYOUT_SCHEMA:
        from .layout_propagation import verify_layout_propagation

        if (
            set(record) != {"schema", "before_digest", "after_digest", "prepared", "layouts", "limits"}
            or record["after_digest"] != source.digest()
            or not isinstance(record["prepared"], dict)
            or record["prepared"].get("schema") in {_LAYOUT_SCHEMA, _SCHEDULE_SCHEMA, _PRUNED_SCHEMA, _SESSION_SCHEMA}
            or record["limits"] != record["prepared"].get("limits", [])
        ):
            raise ValueError("source preparation layout receipt has invalid fields or identity")
        prepared = verify_layout_propagation(source, record["layouts"], layout_rules)
        if prepared.digest() != record["before_digest"]:
            raise ValueError("source preparation layout input changed")
        return verify_source_preparation(prepared, record["prepared"])
    if isinstance(record, dict) and record.get("schema") == _PRUNED_SCHEMA:
        from .input_pruning import verify_unused_input_pruning

        if (
            set(record) != {"schema", "before_digest", "after_digest", "prepared", "pruned_inputs", "limits"}
            or record["after_digest"] != source.digest()
            or not isinstance(record["prepared"], dict)
            or record["prepared"].get("schema") == _PRUNED_SCHEMA
            or not isinstance(record["pruned_inputs"], dict)
            or not record["pruned_inputs"].get("removed")
            or record["limits"] != record["prepared"].get("limits", [])
        ):
            raise ValueError("source preparation input pruning receipt has invalid fields or identity")
        prepared = verify_unused_input_pruning(source, record["pruned_inputs"])
        if prepared.digest() != record["before_digest"]:
            raise ValueError("source preparation pruning input changed")
        return verify_source_preparation(prepared, record["prepared"], layout_rules, representation_rules, value_rules)
    if isinstance(record, dict) and record.get("schema") == _SCHEDULE_SCHEMA:
        from .input_schedule import verify_input_schedule_lifting

        fields = {"schema", "before_digest", "after_digest", "prepared", "schedules", "closure_preparation", "limits"}
        closure = record.get("closure_preparation") if isinstance(record, dict) else None
        if (
            set(record) != fields
            or record["after_digest"] != source.digest()
            or not isinstance(record["prepared"], dict)
            or record["prepared"].get("schema") in {_SCHEDULE_SCHEMA, _PRUNED_SCHEMA, _SESSION_SCHEMA}
            or not isinstance(record["schedules"], list)
            or not record["schedules"]
            or not isinstance(closure, dict)
            or set(closure) != {"constant_math_policy", "include_tensor_constants"}
            or type(closure["include_tensor_constants"]) is not bool
            or record["limits"] != record["prepared"].get("limits", [])
        ):
            raise ValueError("source preparation schedule receipt has invalid fields or identity")
        prepare = _closure_preparation(closure["constant_math_policy"], closure["include_tensor_constants"])
        prepared = source
        for receipt in reversed(record["schedules"]):
            prepared = verify_input_schedule_lifting(prepared, receipt, prepare)
        if prepared.digest() != record["before_digest"]:
            raise ValueError("source preparation schedule input changed")
        return verify_source_preparation(prepared, record["prepared"], layout_rules, representation_rules, value_rules)
    if isinstance(record, dict) and record.get("schema") == _EMBEDDING_SCHEMA:
        from .constant_embedding import verify_constant_embeddings

        if (
            set(record) != {"schema", "before_digest", "after_digest", "prepared", "embeddings", "limits"}
            or record["after_digest"] != source.digest()
            or not isinstance(record["prepared"], dict)
            or record["prepared"].get("schema") == _EMBEDDING_SCHEMA
            or not isinstance(record["embeddings"], dict)
            or not record["embeddings"].get("rewrites")
            or record["limits"] != record["prepared"].get("limits", [])
        ):
            raise ValueError("source preparation embedding receipt has invalid fields or identity")
        prepared = verify_constant_embeddings(source, record["embeddings"])
        if prepared.digest() != record["before_digest"]:
            raise ValueError("source preparation embedding input changed")
        return verify_source_preparation(prepared, record["prepared"])
    if isinstance(record, dict) and record.get("schema") == _VIEWS_SCHEMA:
        from .affine_views import verify_affine_views

        if (
            set(record) != {"schema", "before_digest", "after_digest", "views", "numerical", "limits"}
            or record["after_digest"] != source.digest()
            or not isinstance(record["numerical"], dict)
            or record["numerical"].get("schema") == _VIEWS_SCHEMA
            or not isinstance(record["views"], dict)
            or not record["views"].get("rewrites")
            or record["limits"] != record["numerical"].get("limits", [])
        ):
            raise ValueError("source preparation indexing receipt has invalid fields or identity")
        indexed = verify_source_preparation(source, record["numerical"])
        original = verify_affine_views(indexed, record["views"])
        if original.digest() != record["before_digest"]:
            raise ValueError("source preparation indexing original changed")
        return original
    if not isinstance(record, dict) or record.get("schema") not in {SCHEMA, _LEGACY_SCHEMA}:
        return verify_constant_folding(source, record)
    if (
        set(record) != {"schema", "before_digest", "after_digest", "policy", "stages", "limits"}
        or source.digest() != record["after_digest"]
        or not isinstance(record["stages"], list)
    ):
        raise ValueError("source preparation receipt has invalid fields or result identity")
    policy = validate_policy(record["policy"])
    if not 3 <= len(record["stages"]) <= 2 * policy["max_rounds"] + 1:
        raise ValueError("source preparation stage count differs from the work budget")
    original = source
    for index in reversed(range(len(record["stages"]))):
        stage = record["stages"][index]
        expected = "exact_constants" if index % 2 == 0 else "math_precision"
        if not isinstance(stage, dict) or set(stage) != {"kind", "receipt"} or stage["kind"] != expected:
            raise ValueError("source preparation stage order changed")
        if expected == "math_precision":
            if stage["receipt"].get("policy") != policy:
                raise ValueError("source preparation numerical policy changed")
            original = verify_constant_math(original, stage["receipt"])
        else:
            original = verify_constant_folding(original, stage["receipt"])
    if original.digest() != record["before_digest"]:
        raise ValueError("source preparation original identity changed")
    replayed, expected = _prepare_numerical_source(
        original,
        constant_math_policy=policy,
        include_tensor_constants=record["schema"] == SCHEMA,
    )
    if replayed.digest() != source.digest() or expected != record:
        raise ValueError("source preparation differs from bounded replay")
    return original


def preparation_filename(record):
    composite = record.get("schema") in {
        SCHEMA,
        _LEGACY_SCHEMA,
        _VIEWS_SCHEMA,
        _EMBEDDING_SCHEMA,
        _PRUNED_SCHEMA,
        _SCHEDULE_SCHEMA,
        _LAYOUT_SCHEMA,
        _REPRESENTATION_SCHEMA,
        _VALUE_SCHEMA,
        _SESSION_SCHEMA,
    }
    return "source-preparation.json" if composite else "source-constant-folding.json"


def preparation_counts(record):
    if record.get("schema") == _SESSION_SCHEMA:
        return {
            **preparation_counts(record["prepared"]),
            "source_session_frontier_values": len(record["session"]["frontier"]),
        }
    if record.get("schema") == _VALUE_SCHEMA:
        return {
            **preparation_counts(record["prepared"]),
            "source_value_numbering_merges": len(record["values"]["merged"]),
        }
    if record.get("schema") == _REPRESENTATION_SCHEMA:
        return {
            **preparation_counts(record["prepared"]),
            "source_representation_folding_nodes": len(record["representations"]["original_nodes"]),
        }
    if record.get("schema") == _LAYOUT_SCHEMA:
        return {
            **preparation_counts(record["prepared"]),
            "source_layout_propagation_nodes": len(record["layouts"]["original_nodes"]),
        }
    if record.get("schema") == _SCHEDULE_SCHEMA:
        return {
            **preparation_counts(record["prepared"]),
            "source_lifted_input_schedules": len(record["schedules"]),
        }
    if record.get("schema") == _PRUNED_SCHEMA:
        return {
            **preparation_counts(record["prepared"]),
            "source_pruned_inputs": len(record["pruned_inputs"]["removed"]),
        }
    if record.get("schema") == _EMBEDDING_SCHEMA:
        return {
            **preparation_counts(record["prepared"]),
            "source_constant_embedding_rewrites": len(record["embeddings"]["rewrites"]),
        }
    if record.get("schema") == _VIEWS_SCHEMA:
        return {
            **preparation_counts(record["numerical"]),
            "source_affine_view_rewrites": len(record["views"]["rewrites"]),
        }
    composite = record.get("schema") in {SCHEMA, _LEGACY_SCHEMA}
    stages = [row["receipt"] for row in record["stages"]] if composite else [record]
    return {
        "source_constant_folds": sum(len(row["folds"]) for row in stages),
        "source_dead_computations": sum(len(row.get("dead_computations", ())) for row in stages),
    }
