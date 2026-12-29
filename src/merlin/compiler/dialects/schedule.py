# Migrated from merlin-refactored@2451b8134: src/merlin/compiler/dialects/schedule.py
"""Checked scheduling decisions and source-bound program placement.

Program control flow and counted command emission use upstream SCF.
"""

from __future__ import annotations

from xdsl.dialects.builtin import IntegerAttr, i1, i64
from xdsl.ir import Dialect, ParametrizedAttribute, TypeAttribute
from xdsl.irdl import (
    IRDLOperation,
    irdl_attr_definition,
    irdl_op_definition,
    operand_def,
    opt_region_def,
    prop_def,
    result_def,
    traits_def,
)
from xdsl.traits import NoTerminator

from merlin.compiler.dialects.xdsl_context import HAS_XDSL

# ---- schedule ----------------------------------------------------------------------------------

DIALECT_NAME = "schedule"
OPS = [
    "plan",
    "bind",
    "group_dispatch",
    "block_contraction",
    "loop_transform",
    "panel_pipeline",
    "program",
    "host",
    "dispatch",
    "return",
]
TYPES = ["handle"]

DEFAULT_PANEL_ISSUE_ORDER = "compute_then_prefetch"
PANEL_ISSUE_ORDERS = (DEFAULT_PANEL_ISSUE_ORDER, "prefetch_rhs_between_columns")
OUTPUT_GROUP_PREFETCH = "prefetch_rhs_between_output_groups"
SEGMENTED_PANEL_ISSUE_ORDERS = (*PANEL_ISSUE_ORDERS, "prefetch_rhs_between_k_tiles", OUTPUT_GROUP_PREFETCH)

if HAS_XDSL:
    from xdsl.dialects.builtin import ArrayAttr, BoolAttr, DenseArrayBase, IntegerAttr, StringAttr, i64
    from xdsl.ir import Dialect, ParametrizedAttribute, SpacedOpaqueSyntaxAttribute, TypeAttribute
    from xdsl.dialects.utils import EnumAttribute
    from xdsl.irdl import (
        IRDLOperation,
        irdl_attr_definition,
        irdl_op_definition,
        operand_def,
        opt_prop_def,
        prop_def,
        region_def,
        result_def,
        traits_def,
        var_operand_def,
        var_result_def,
    )
    from xdsl.traits import IsTerminator, NoTerminator
    from xdsl.utils.exceptions import VerifyException
    from xdsl.utils.str_enum import StrEnum

    from merlin.compiler.dialects.dense_schedule import DenseScheduleOp

    class DispatchGranularity(StrEnum):
        OP = "op"
        TILE = "tile"
        FUSED_REGION = "fused_region"
        COMMAND_BUFFER = "command_buffer"
        PERSISTENT_REGION = "persistent_region"

    @irdl_attr_definition
    class DispatchGranularityAttr(EnumAttribute[DispatchGranularity], SpacedOpaqueSyntaxAttribute):
        """#schedule.dispatch_granularity — how ops are grouped into dispatches."""

        name = "schedule.dispatch_granularity"

    @irdl_attr_definition
    class HandleType(ParametrizedAttribute, TypeAttribute):
        """!schedule.handle — a handle to payload IR or a logical workload object."""

        name = "schedule.handle"

    @irdl_op_definition
    class PlanOp(IRDLOperation):
        """schedule.plan — a named schedule plan holding decision ops."""

        name = "schedule.plan"
        sym_name = prop_def(StringAttr)
        body = region_def()
        traits = traits_def(NoTerminator())

        def verify_(self) -> None:
            if not self.sym_name.data:
                raise VerifyException("schedule.plan must be named")

    @irdl_op_definition
    class BindOp(IRDLOperation):
        """schedule.bind — binds a schedule handle to payload IR (symbolic ref for MVP)."""

        name = "schedule.bind"
        target = prop_def(StringAttr)
        handle = result_def(HandleType)

        def verify_(self) -> None:
            if not self.target.data:
                raise VerifyException("schedule.bind target reference must be non-empty")

    @irdl_op_definition
    class PanelPipelineOp(IRDLOperation):
        """Executed completion epochs; each kind needs its own admission."""

        name = "schedule.panel_pipeline"
        target = operand_def(HandleType)
        prefetch = prop_def(BoolAttr)
        issue_order = opt_prop_def(StringAttr)
        window_offsets = opt_prop_def(DenseArrayBase)
        kind = opt_prop_def(StringAttr)

        def verify_(self) -> None:
            kind = self.kind.data if self.kind is not None else "two_window"
            if kind not in ("two_window", "retained_full_k", "retained_lhs_segmented_k"):
                raise VerifyException("unsupported executable panel pipeline kind")
            if (
                kind == "retained_full_k"
                and (self.prefetch.value.data or self.issue_order is not None or self.window_offsets is not None)
            ):
                raise VerifyException("retained full-K stages do not accept prefetch or two-window decisions")
            if self.issue_order is not None:
                order = self.issue_order.data
                supported = SEGMENTED_PANEL_ISSUE_ORDERS if kind == "retained_lhs_segmented_k" else PANEL_ISSUE_ORDERS
                if order not in supported:
                    raise VerifyException(f"{kind}: unsupported executable panel issue order {order!r}")
                if kind == "retained_lhs_segmented_k" and order != DEFAULT_PANEL_ISSUE_ORDER and not self.prefetch.value.data:
                    raise VerifyException(f"{kind}: {order} requires prefetch")
            if self.window_offsets is not None and (
                self.window_offsets.elt_type != i64
                or len(values := tuple(self.window_offsets.get_values())) != 4
                or any(value < 0 for value in values)
            ):
                raise VerifyException("panel windows need four nonnegative i64 row offsets (LHS/RHS for each slot)")

    @irdl_op_definition
    class LoopTransformOp(IRDLOperation):
        """An executed loop proposal; its source-family verifier owns legality."""

        name = "schedule.loop_transform"
        target = operand_def(HandleType)
        action = prop_def(StringAttr)
        path = prop_def(ArrayAttr[StringAttr])
        factor = opt_prop_def(IntegerAttr)
        cut = opt_prop_def(IntegerAttr)
        names = opt_prop_def(ArrayAttr[StringAttr])
        index = opt_prop_def(IntegerAttr)
        cuts = opt_prop_def(DenseArrayBase)

        def verify_(self) -> None:
            action = self.action.data
            if action not in ("split", "unroll", "reorder", "fuse", "fission", "hoist", "partition") or not self.path:
                raise VerifyException("loop_transform requires an executable action and nonempty path")
            if any(not value.data for value in self.path):
                raise VerifyException("loop_transform path names must be nonempty")
            if self.cuts is not None and self.cuts.elt_type != i64:
                raise VerifyException("loop_transform interior cuts must be i64")
            cuts = () if self.cuts is None else tuple(self.cuts.get_values())
            if action == "partition":
                if (
                    self.cuts is None
                    or not 1 <= len(cuts) <= 15
                    or any(value <= 0 for value in cuts)
                    or tuple(sorted(set(cuts))) != cuts
                    or self.factor is not None
                    or self.cut is not None
                    or self.index is not None
                ):
                    raise VerifyException("partition requires only 1..15 increasing positive i64 interior cuts")
            elif self.cuts is not None:
                raise VerifyException("only partition can carry interior cuts")
            if self.names is not None:
                names = tuple(value.data for value in self.names)
                expected_names = 2 if action in ("split", "unroll") else len(cuts) + 1 if action == "partition" else 1
                if (
                    any(not value for value in names)
                    or len(set(names)) != len(names)
                    or len(names) != expected_names
                    or action in ("reorder", "fuse", "hoist")
                ):
                    raise VerifyException("loop result names must name exactly the split or fission loops")
            if action == "hoist":
                if (
                    self.index is None
                    or self.index.type != i64
                    or self.index.value.data < 0
                    or self.factor is not None
                    or self.cut is not None
                ):
                    raise VerifyException("hoist requires only a nonnegative i64 statement index")
            elif self.index is not None:
                raise VerifyException("only hoist can carry a statement index")
            elif action in ("split", "unroll"):
                if (
                    self.factor is None
                    or self.factor.type != i64
                    or not 2 <= self.factor.value.data <= 64
                    or self.cut is not None
                ):
                    raise VerifyException("split/unroll requires only an i64 factor 2..64")
            elif action == "fission":
                if self.cut is None or self.cut.type != i64 or self.cut.value.data <= 0 or self.factor is not None:
                    raise VerifyException("fission requires only a positive i64 body cut")
            elif self.factor is not None or self.cut is not None:
                raise VerifyException("reorder/fuse cannot carry ignored factor or cut decisions")

    @irdl_op_definition
    class GroupDispatchOp(IRDLOperation):
        """schedule.group_dispatch — groups ops into one dispatch/command-buffer region."""

        name = "schedule.group_dispatch"
        items = var_operand_def(HandleType)
        granularity = prop_def(DispatchGranularityAttr)

        def verify_(self) -> None:
            if not self.items:
                raise VerifyException("schedule.group_dispatch needs at least one item")
            if len(set(self.items)) != len(self.items):
                raise VerifyException("schedule.group_dispatch requires distinct handles")

    @irdl_op_definition
    class ProgramOp(IRDLOperation):
        """Bind an ordered schedule of host and device regions to one placed program."""

        name = "schedule.program"
        entry = prop_def(StringAttr)
        source_sha256 = prop_def(StringAttr)
        residency_requests = prop_def(ArrayAttr)
        body = region_def("single_block")

    @irdl_op_definition
    class HostOp(IRDLOperation):
        """Carry boundary values of an ordered, opaque region in the host payload."""

        name = "schedule.host"
        inputs = var_operand_def()
        outputs = var_result_def()
        operations = prop_def(DenseArrayBase)

    @irdl_op_definition
    class DispatchOp(IRDLOperation):
        """Schedule one outlined call, returning its ordered results in host storage."""

        name = "schedule.dispatch"
        inputs = var_operand_def()
        outputs = var_result_def()
        operation = prop_def(IntegerAttr)
        callee = prop_def(StringAttr)
        unit = prop_def(StringAttr)
        mapping = prop_def(StringAttr)
        eligible_results = prop_def(DenseArrayBase)
        bound_tile = prop_def(BoolAttr)

    @irdl_op_definition
    class ScheduleReturnOp(IRDLOperation):
        name = "schedule.return"
        values = var_operand_def()
        traits = traits_def(IsTerminator())

    _OP_CLASSES = [
        DenseScheduleOp,
        LoopTransformOp,
        PanelPipelineOp,
        PlanOp,
        BindOp,
        GroupDispatchOp,
        ProgramOp,
        HostOp,
        DispatchOp,
        ScheduleReturnOp,
    ]
    _ATTR_CLASSES = [HandleType, DispatchGranularityAttr]
    SCHEDULE_DIALECT = Dialect(DIALECT_NAME, _OP_CLASSES, _ATTR_CLASSES)
    def get_dialect() -> Dialect:
        return SCHEDULE_DIALECT

else:  # pragma: no cover - exercised only when xDSL is absent

    def get_dialect():
        return None


# ---- rolling_window ----------------------------------------------------------------------------
# Typed transport/residency boundaries for an original sliding input window.
#
# These operations encode no target instruction or timing law. A binding must
# implement complete transport and complete consumer use at their explicit
# boundaries; source content and target effects remain separate obligations.


@irdl_attr_definition
class TransferType(ParametrizedAttribute, TypeAttribute):
    name = "rolling_window.transfer"


@irdl_attr_definition
class ResidentType(ParametrizedAttribute, TypeAttribute):
    name = "rolling_window.resident"


@irdl_attr_definition
class ConsumerType(ParametrizedAttribute, TypeAttribute):
    name = "rolling_window.consumer"


@irdl_op_definition
class BeginOp(IRDLOperation):
    name = "rolling_window.begin"
    transfer = result_def(TransferType)


@irdl_op_definition
class StageRowOp(IRDLOperation):
    """Copy row_bytes when valid; otherwise write exactly those zero bytes."""

    name = "rolling_window.stage_row"
    transfer = operand_def(TransferType)
    image = operand_def(i64)
    input_row = operand_def(i64)
    source_byte = operand_def(i64)
    cache_byte = operand_def(i64)
    valid = operand_def(i1)
    row_bytes = prop_def(IntegerAttr)


@irdl_op_definition
class AwaitOp(IRDLOperation):
    name = "rolling_window.await"
    transfer = operand_def(TransferType)
    resident = result_def(ResidentType)


@irdl_op_definition
class ConsumeOp(IRDLOperation):
    """The original consumer may read only its checked original window view."""

    name = "rolling_window.consume"
    resident = operand_def(ResidentType)
    image = operand_def(i64)
    output_y = operand_def(i64)
    consumer = result_def(ConsumerType)


@irdl_op_definition
class ConsumeGroupOp(IRDLOperation):
    """Consume an explicit contiguous interval of original output-row views.

    The complete source-row union must remain resident through this consumer's
    completion. This operation grants no arithmetic reordering or target effect.
    """

    name = "rolling_window.consume_group"
    resident = operand_def(ResidentType)
    image = operand_def(i64)
    output_y = operand_def(i64)
    output_rows = prop_def(IntegerAttr)
    consumer = result_def(ConsumerType)


@irdl_op_definition
class CompleteOp(IRDLOperation):
    name = "rolling_window.complete"
    consumer = operand_def(ConsumerType)


@irdl_op_definition
class StartConsumerOp(IRDLOperation):
    """Initialize one original grouped consumer with live retained state."""

    name = "rolling_window.start_consumer"
    resident = operand_def(ResidentType)
    image = operand_def(i64)
    output_y = operand_def(i64)
    output_rows = prop_def(IntegerAttr)
    consumer = result_def(ConsumerType)


@irdl_op_definition
class AdvanceConsumerOp(IRDLOperation):
    """Run a contiguous original reduction interval and retain its continuation.

    A run contains the whole stationary-weight fresh/stay traversal. It is an
    issue boundary, not completion; only the final real Complete ends use.
    """

    name = "rolling_window.advance_consumer"
    previous = operand_def(ConsumerType)
    first_run = prop_def(IntegerAttr)
    run_count = prop_def(IntegerAttr)
    consumer = result_def(ConsumerType)
    after_run = opt_region_def("single_block")
    traits = traits_def(NoTerminator())


@irdl_op_definition
class BeginRhsOp(IRDLOperation):
    """Bind the real assigned RHS rows; completion is the current full drain."""

    name = "rolling_window.begin_rhs"
    rhs_row = prop_def(IntegerAttr)
    transfer = result_def(TransferType)


@irdl_op_definition
class StageRhsOp(IRDLOperation):
    """Issue the next original RHS tile at the current panel's last use."""

    name = "rolling_window.stage_rhs"
    transfer = operand_def(TransferType)
    reduction_row = operand_def(i64)
    output_column = operand_def(i64)
    local_row = operand_def(i64)
    rows = operand_def(i64)
    columns = prop_def(IntegerAttr)


@irdl_op_definition
class FinishConsumerOp(IRDLOperation):
    """Read out only after every original reduction run has been issued."""

    name = "rolling_window.finish_consumer"
    previous = operand_def(ConsumerType)
    consumer = result_def(ConsumerType)


RollingWindow = Dialect(
    "rolling_window",
    [
        BeginOp,
        StageRowOp,
        AwaitOp,
        ConsumeOp,
        ConsumeGroupOp,
        CompleteOp,
        StartConsumerOp,
        AdvanceConsumerOp,
        FinishConsumerOp,
        BeginRhsOp,
        StageRhsOp,
    ],
    [TransferType, ResidentType, ConsumerType],
)
