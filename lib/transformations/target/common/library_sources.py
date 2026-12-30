# Migrated from merlin-refactored@2451b8134: src/merlin/compiler/schedule/library_sources.py
"""Explicit shared compiler source owners; no discovery or import grants.

The export writer and ordinary pass receipts consume this same roster. Adding
an owner requires review of its import/resource closure and authoring boundary.
This roster does not attest loaded code or external dependency implementations.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from contextvars import ContextVar
from merlin.common.paths import python_source_dir

# ---- library_sources ---------------------------------------------------------------------------

# The single reviewed shared-compiler library.
# Adapted for the migration: the donor's roster listed 242 modules; this roster lists only
# those migrated so far (134), plus the hardware facts reader the scheduling contracts resolve
# hardware references through and the transfer-bounds check that reads it. Source identities
# therefore differ from donor receipts.
CURRENT_LIBRARY_MODULES = (
    "merlin.compiler.dialects.visibility",
    "merlin.compiler.schedule",
    "merlin.compiler.global_opt.transforms",
    "merlin.compiler.dialects",
    "merlin.compiler.linalg",
    "merlin.compiler.lower",
    "merlin.compiler",
    "merlin.compiler.ir",
    "merlin.compiler.target.systolic.shared_operands",
    "merlin.compiler.target.systolic.panels",
    "merlin.compiler.target.common.storage",
    "merlin.compiler.target.common.loops",
    "merlin.compiler.target.systolic.dense",
    "merlin.compiler.target.systolic.spatial",
    "merlin.compiler.target.systolic.elementwise",
    "merlin.compiler.target.common.pipeline",
    "merlin.compiler.target.systolic.convolution",
    "merlin.compiler.schedule.commands",
    "merlin.compiler.semantic",
    "merlin.compiler.semantic.search",
    "merlin.compiler.hardware",
    "merlin.compiler.hardware.isa",
    "merlin.compiler.checks",
    "merlin.compiler.checks.references",
    "merlin.compiler.lower.quant",
    "merlin.compiler.lower.host",
    "merlin.compiler.lower.source",
    "merlin.common",
    "merlin.compiler.global_opt.transforms.exploration",
    "merlin.compiler.target.common.device",
    "merlin.compiler.schedule.nests",
    "merlin.compiler.ir.xdsl_io",
    "merlin.common.xdsl_parse",
    "merlin.compiler.schedule.blocks",
    "merlin.compiler.target.systolic.shared_operands.shared_inputs",
    "merlin.compiler.target.systolic.panels.transfers",
    "merlin.compiler.target.systolic.dense.compact",
    "merlin.compiler.target.systolic.dense.loaded_sums",
    "merlin.compiler.target.systolic.dense.verification",
    "merlin.compiler.target.common.loops.configuration",
    "merlin.compiler.target.common.loops.configuration_loops",
    "merlin.compiler.target.common.storage.temporaries",
    "merlin.compiler.target.systolic.dense.contracts",
    "merlin.compiler.target.systolic.dense.source",
    "merlin.compiler.target.common.storage.spills",
    "merlin.compiler.target.systolic.elementwise.fusion",
    "merlin.compiler.target.systolic.elementwise.pointwise_source",
    "merlin.compiler.target.common.pipeline.fusion_contracts",
    "merlin.compiler.target.common.library_sources",
    "merlin.compiler.schedule.commands.counted_loops",
    "merlin.compiler.target.common.pipeline.program_contracts",
    "merlin.compiler.target.common.pipeline.program_limits",
    "merlin.compiler.target.common.pipeline.row_contracts",
    "merlin.compiler.target.systolic.elementwise.row_softmax_checks",
    "merlin.compiler.target.common.pipeline.stages",
    "merlin.compiler.target.common.pipeline.selected_contracts",
    "merlin.compiler.target.common.pipeline.spill_contracts",
    "merlin.compiler.target.common.pipeline.storage_contracts",
    "merlin.compiler.target.systolic.dense.staged",
    "merlin.compiler.target.systolic.convolution.windows",
    "merlin.compiler.lower.command_c",
    "merlin.compiler.lower.encoded_loops",
    "merlin.compiler.schedule.commands.ir",
    "merlin.compiler.schedule.commands.parse",
    "merlin.compiler.semantic.search.allocation",
    "merlin.compiler.semantic.allocation_types",
    "merlin.compiler.semantic.convolution",
    "merlin.compiler.semantic.model",
    "merlin.compiler.semantic.rules",
    "merlin.compiler.hardware.isa.dialect_generation",
    "merlin.compiler.hardware.isa.spec",
    "merlin.compiler.ir.certificates",
    "merlin.compiler.dialects.dense_schedule",
    "merlin.compiler.target.systolic.planning",
    "merlin.compiler.global_opt.transforms.structural_rewrites",
    "merlin.compiler.ir.pipeline_state",
    "merlin.compiler.checks.references.epilogue_applicability",
    "merlin.compiler.target.systolic.spatial.producer",
    "merlin.compiler.target.systolic.spatial.readouts",
    "merlin.compiler.lower.quant.readout",
    "merlin.compiler.lower.quant.requantization",
    "merlin.compiler.lower.host.writers",
    "merlin.compiler.lower.host.borrowed_effects",
    "merlin.compiler.lower.host.borrowed_buffer_calls",
    "merlin.compiler.dialects.xdsl_context",
    "merlin.compiler.target.systolic.dense.plans",
    "merlin.compiler.dialects.schedule",
    "merlin.compiler.dialects.contract",
    "merlin.compiler.schedule.commands.primitives",
    "merlin.compiler.target.systolic.panels.pipeline",
    "merlin.compiler.target.systolic.panels.construction",
    "merlin.compiler.target.systolic.panels.retained",
    "merlin.compiler.target.common.loops.scf_commands",
    "merlin.compiler.dialects.runtime",
    "merlin.compiler.target.systolic.panels.readouts",
    "merlin.compiler.target.systolic.panels.load_coalescing",
    "merlin.compiler.target.systolic.panels.tile_loads",
    "merlin.compiler.target.systolic.panels.segmented_pipeline",
    "merlin.compiler.target.systolic.panels.array_retention",
    "merlin.compiler.target.systolic.spatial.rolling_window",
    "merlin.compiler.lower.host.builder",
    "merlin.compiler.target.systolic.shared_operands.projections",
    "merlin.compiler.target.systolic.panels.ready_readout",
    "merlin.compiler.target.systolic.panels.ready_schedule",
    "merlin.compiler.target.common.loops.completion_events",
    "merlin.compiler.schedule.commands.loops",
    "merlin.common.paths",
    "merlin.common.digest",
    "merlin.compiler.linalg.linalg_mlir",
    "merlin.compiler.lower.source.dense",
    "merlin.compiler.target.systolic.convolution.exploration",
    "merlin.compiler.target.systolic.convolution.choices",
    "merlin.compiler.target.systolic.shared_operands.shared_rhs",
    "merlin.compiler.target.systolic.shared_operands.row_join",
    "merlin.compiler.global_opt.transforms.exploration.branch_policy",
    "merlin.compiler.global_opt.transforms.exploration.pass_orders",
    "merlin.compiler.target.systolic.panels.epochs",
    "merlin.compiler.target.systolic.convolution.dense_views",
    "merlin.compiler.target.systolic.convolution.input_rows",
    "merlin.compiler.target.systolic.dense.batched",
    "merlin.compiler.target.systolic.convolution.output_groups",
    "merlin.compiler.target.systolic.panels.loaded_sums",
    "merlin.compiler.target.systolic.spatial.rolling_lookahead",
    "merlin.compiler.target.systolic.shared_operands.shared_lhs",
    "merlin.compiler.target.systolic.shared_operands.shared_lhs_checks",
    "merlin.compiler.target.systolic.shared_operands.shared_rhs_checks",
    "merlin.compiler.ir.mlir_query",
    "merlin.compiler.lower.source.dense_group",
    "merlin.compiler.lower.source.model",
    "merlin.compiler.semantic.search.allocation_schedule",
    "merlin.compiler.semantic.instruction",
    "merlin.compiler.semantic.view_descriptors",
    "merlin.compiler.schedule.nests.model",
    "merlin.compiler.schedule.nests.construction",
    "merlin.compiler.schedule.nests.execution",
    "merlin.compiler.target.systolic.convolution.tile_transfers",
    "merlin.compiler.target.systolic.convolution.storage",
    "merlin.compiler.target.systolic.convolution.realization",
    "merlin.compiler.target.systolic.panels.verification",
    "merlin.compiler.target.common.pipeline.contracts",
    "merlin.compiler.target.common.pipeline.actions",
    "merlin.contracts.hardware.facts",
    "merlin.contracts.hardware.partials",
    "merlin.contracts.hardware.traits",   # with isa.operands: a design's own description of its commands,
    "merlin.contracts.index_map",         # affine access relations in the semantic model
    "merlin.contracts.views",             # shared record types used by instruction operands
    "merlin.contracts.isa.operands",      # from which the configuration passes build their adapter
    "merlin.compiler.target.common.transfers",
    "merlin.compiler.target.systolic.dense.replay",
    "merlin.verification.products",
    "merlin.verification.reorder",
)


def library_modules():
    """Select the closed reviewed inventory; this grants no import access."""
    return CURRENT_LIBRARY_MODULES


def shared_library_sources():
    """Current source identities, equal for every treatment of one library."""
    root = python_source_dir()
    sources = {}
    for name in library_modules():
        stem = root.joinpath(*name.split("."))
        path = stem.with_suffix(".py")
        if not path.is_file():
            path = stem / "__init__.py"
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return sources


# ----------------------------------------------------------- author-visible admission records
#
# Checked consumers either return a checked result or refuse (``ValueError`` naming the missing
# premise, or ``None`` when a planner's capacity does not fit). The caller then emits its own
# original route, and nothing used to say so. ``admission_point`` records each decision without
# changing it: the wrapped call's arguments, result and exception are passed through untouched,
# and recording failures are swallowed. Records stay in this process (``admission_records``) and,
# unless ``MERLIN_SCHEDULING_ADMISSION_REPORT=0``, one bounded line per distinct decision goes to
# stderr, which the host retains per invocation. They are advisory author feedback produced by the
# copy of this module the compiler imports: never a qualification, grant or performance claim.
ADMISSION_SCHEMA = "merlin.scheduling_admission"
ADMISSION_PREFIX = "merlin-scheduling-admission: "
ADMISSION_ENV = "MERLIN_SCHEDULING_ADMISSION_REPORT"
ADMISSION_LIMIT = 64
ADMISSION_TEXT = 300
_ADMISSIONS: dict = {}
_ADMISSION_STATE = {"dropped": 0, "exit_hook": False}
_CAPTURE = ContextVar("merlin_admission_capture", default=None)


@contextmanager
def capture_admissions():
    """Collect premises from this proposal, even if a previous call logged the same decision."""
    rows = []
    token = _CAPTURE.set(rows)
    try:
        yield rows
    finally:
        _CAPTURE.reset(token)


def _admission_shape(args, kwargs):
    for value in (*args, *kwargs.values()):
        dims = tuple(getattr(value, axis, None) for axis in ("m", "k", "n"))
        if all(type(v) is int for v in dims):
            return dict(zip(("m", "k", "n"), dims))
    return None


def _admission_route(fallback_route, args):
    """The caller's fallback, plus the input checked route kind when the first argument has one."""
    try:
        realization = getattr(args[0], "realization", None) if args else None
        kind = ((realization or {}).get("schedule_ir") or {}).get("pipeline_kind")
    except Exception:  # noqa: BLE001 -- advisory description only
        kind = None
    return fallback_route + (f" (input route: {kind})" if type(kind) is str and kind else "")


def _admission_partial(result):
    refusals = getattr(result, "refusals", None)
    if isinstance(refusals, (list, tuple)) and refusals:
        return [str(value)[:ADMISSION_TEXT] for value in refusals[:4]]
    return None


def _admission_line(document):
    import json
    import os
    import sys

    if os.environ.get(ADMISSION_ENV, "1").strip() == "0" or sys.stderr is None:
        return
    sys.stderr.write(ADMISSION_PREFIX + json.dumps(document, sort_keys=True) + "\n")
    sys.stderr.flush()


def _admission_summary():
    if _ADMISSIONS:
        counts = {str(record["id"]): record["count"] for record in _ADMISSIONS.values()}
        _admission_line({"schema": ADMISSION_SCHEMA, "summary": counts, "dropped": _ADMISSION_STATE["dropped"]})


def _record_admission(api, admitted, premise, route, args, kwargs, result=None):
    import atexit

    shape = _admission_shape(args, kwargs)
    partial = _admission_partial(result) if admitted else None
    capture = _CAPTURE.get()
    if capture is not None and len(capture) < ADMISSION_LIMIT:
        capture.append({"api": api, "admitted": admitted, "failed_premise": premise,
                        "fallback_route": route, "shape": shape, "partial_refusals": partial})
    key = (api, admitted, premise, route, tuple(sorted((shape or {}).items())), tuple(partial or ()))
    record = _ADMISSIONS.get(key)
    if record is not None:
        record["count"] += 1
        return
    if len(_ADMISSIONS) >= ADMISSION_LIMIT:
        _ADMISSION_STATE["dropped"] += 1
        return
    record = {
        "schema": ADMISSION_SCHEMA,
        "id": len(_ADMISSIONS),
        "api": api,
        "admitted": admitted,
        "failed_premise": premise,
        "fallback_route": route,
        "shape": shape,
        "partial_refusals": partial,
        "count": 1,
    }
    _ADMISSIONS[key] = record
    if not _ADMISSION_STATE["exit_hook"]:
        _ADMISSION_STATE["exit_hook"] = True
        atexit.register(_admission_summary)
    _admission_line({k: v for k, v in record.items() if k != "count"})


def admission_point(api, *, fallback_route, none_refuses=None):
    """Record admit/refuse for one checked consumer; never change its result or exception.

    ``fallback_route`` says what the caller emits when this consumer refuses. ``none_refuses``
    is the premise text for planners whose ``None`` result means "does not fit".
    """
    import functools

    def decorate(function):
        @functools.wraps(function)
        def checked(*args, **kwargs):
            try:
                result = function(*args, **kwargs)
            except Exception as error:
                try:
                    premise = str(error) if isinstance(error, ValueError) else f"{type(error).__name__}: {error}"
                    _record_admission(
                        api, False, premise[:ADMISSION_TEXT], _admission_route(fallback_route, args), args, kwargs
                    )
                except Exception:  # noqa: BLE001 -- recording never changes the refusal
                    pass
                raise
            try:
                if result is None and none_refuses is not None:
                    _record_admission(api, False, none_refuses, _admission_route(fallback_route, args), args, kwargs)
                else:
                    _record_admission(api, True, None, None, args, kwargs, result)
            except Exception:  # noqa: BLE001 -- recording never changes the result
                pass
            return result

        checked.admission_api = api
        checked.admission_fallback_route = fallback_route
        return checked

    return decorate


def admission_records():
    """Copies of this process's distinct admission records, with occurrence counts."""
    import copy

    return [copy.deepcopy(record) for record in sorted(_ADMISSIONS.values(), key=lambda r: r["id"])]


def parse_admission_stream(text, *, limit=ADMISSION_LIMIT):
    """Distinct records from one process's stderr; malformed or foreign lines are ignored."""
    import json

    records, counts, dropped = {}, {}, 0
    for line in str(text).splitlines():
        if not line.startswith(ADMISSION_PREFIX):
            continue
        try:
            document = json.loads(line[len(ADMISSION_PREFIX) :])
        except ValueError:
            continue
        if type(document) is not dict or document.get("schema") != ADMISSION_SCHEMA:
            continue
        if type(document.get("summary")) is dict:
            counts = {str(k): v for k, v in document["summary"].items() if type(v) is int and v > 0}
            dropped = document.get("dropped") if type(document.get("dropped")) is int else 0
            continue
        if (
            type(document.get("id")) is not int
            or type(document.get("api")) is not str
            or type(document.get("admitted")) is not bool
            or len(records) >= limit
        ):
            continue
        premise, route = document.get("failed_premise"), document.get("fallback_route")
        shape = document.get("shape")
        partial = document.get("partial_refusals")
        records[document["id"]] = {
            "api": document["api"][:120],
            "admitted": document["admitted"],
            "failed_premise": premise[:ADMISSION_TEXT] if type(premise) is str else None,
            "fallback_route": route[:ADMISSION_TEXT] if type(route) is str else None,
            "shape": (
                {k: shape[k] for k in ("m", "k", "n") if type(shape.get(k)) is int} if type(shape) is dict else None
            ),
            "partial_refusals": (
                [str(v)[:ADMISSION_TEXT] for v in partial[:4]] if type(partial) is list and partial else None
            ),
        }
    rows = []
    for identifier, record in sorted(records.items()):
        rows.append(dict(record, count=counts.get(str(identifier), 1)))
    return rows, dropped
