# Migrated from merlin-refactored@2451b8134: src/merlin/compiler/dialects/schedule.py
"""The ``schedule`` dialect (xDSL): chosen compiler decisions.

``schedule`` says which decision was selected: layout preservation, pack hoisting,
memory placement, accumulator lifetime, dispatch grouping, vector strategy, interface
selection. It is not a runtime dialect; it never submits work or encodes target commands.
See docs/core_dialects.md and docs/dialects.md.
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

from merlin.compiler.dialects.xdsl_context import HAS_XDSL, Visibility

# ---- schedule ----------------------------------------------------------------------------------

DIALECT_NAME = "schedule"
OPS = [
    "plan",
    "bind",
    "apply_policy",
    "preserve_layout",
    "hoist_pack",
    "place",
    "keep_accumulator_live",
    "group_dispatch",
    "vector_strategy",
    "select_interface",
    "block_contraction",
    "loop_transform",
    "panel_pipeline",
    "program",
    "host",
    "dispatch",
    "for",
    "if",
    "return",
]
TYPES = ["handle", "plan", "policy"]

DEFAULT_PANEL_ISSUE_ORDER = "compute_then_prefetch"
PANEL_ISSUE_ORDERS = (DEFAULT_PANEL_ISSUE_ORDER, "prefetch_rhs_between_columns")
OUTPUT_GROUP_PREFETCH = "prefetch_rhs_between_output_groups"
SEGMENTED_PANEL_ISSUE_ORDERS = (*PANEL_ISSUE_ORDERS, "prefetch_rhs_between_k_tiles", OUTPUT_GROUP_PREFETCH)

# Interface abstractions `schedule.select_interface` may materialize (verifier-checked).
KNOWN_INTERFACES = {
    "resident_packed_tensor",
    "accumulator_commit",
    "event_token_queue",
    "producer_consumer_fifo",
    "async_copy",
    "command_region",
}

if HAS_XDSL:
    from xdsl.dialects.builtin import ArrayAttr, BoolAttr, DenseArrayBase, IndexType, IntegerAttr, StringAttr, TensorType, i64
    from xdsl.ir import Dialect, EnumAttribute, ParametrizedAttribute, SpacedOpaqueSyntaxAttribute, TypeAttribute
    from xdsl.irdl import (
        IRDLOperation,
        AttrSizedOperandSegments,
        irdl_attr_definition,
        irdl_op_definition,
        operand_def,
        opt_operand_def,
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

    from merlin.compiler.dialects.contract import CapabilityType
    from merlin.compiler.dialects.dense_schedule import DenseScheduleOp

    # -- enums ---------------------------------------------------------------

    class MemoryState(StrEnum):
        NORMAL = "normal"
        STREAMING = "streaming"
        PACKED = "packed"
        RESIDENT = "resident"
        ACCUMULATOR = "accumulator"
        COMMITTED = "committed"
        FIFO = "fifo"

    class DispatchGranularity(StrEnum):
        OP = "op"
        TILE = "tile"
        FUSED_REGION = "fused_region"
        COMMAND_BUFFER = "command_buffer"
        PERSISTENT_REGION = "persistent_region"

    class VectorStrategy(StrEnum):
        FIXED_WIDTH = "fixed_width"
        SCALABLE_VL = "scalable_vl"
        PREDICATED_TAIL = "predicated_tail"
        MASKED_TAIL = "masked_tail"
        SCALAR_CLEANUP = "scalar_cleanup"

    class PolicySource(StrEnum):
        MANUAL = "manual"
        KERNEL_MINING = "kernel_mining"
        GRID_SEARCH = "grid_search"
        EVOLUTIONARY_SEARCH = "evolutionary_search"
        MAP_ELITES = "map_elites"
        ORACLE = "oracle"

    @irdl_attr_definition
    class MemoryStateAttr(EnumAttribute[MemoryState], SpacedOpaqueSyntaxAttribute):
        """#schedule.memory_state — the memory state assigned to an object."""

        name = "schedule.memory_state"

    @irdl_attr_definition
    class DispatchGranularityAttr(EnumAttribute[DispatchGranularity], SpacedOpaqueSyntaxAttribute):
        """#schedule.dispatch_granularity — how ops are grouped into dispatches."""

        name = "schedule.dispatch_granularity"

    @irdl_attr_definition
    class VectorStrategyAttr(EnumAttribute[VectorStrategy], SpacedOpaqueSyntaxAttribute):
        """#schedule.vector_strategy — vector lowering strategy."""

        name = "schedule.vector_strategy"

    @irdl_attr_definition
    class PolicySourceAttr(EnumAttribute[PolicySource], SpacedOpaqueSyntaxAttribute):
        """#schedule.policy_source — provenance of a schedule decision."""

        name = "schedule.policy_source"

    @irdl_attr_definition
    class VisibilityAttr(EnumAttribute[Visibility], SpacedOpaqueSyntaxAttribute):
        """#schedule.visibility — DSE variant requested for the selected interface."""

        name = "schedule.visibility"

    # -- types ---------------------------------------------------------------

    @irdl_attr_definition
    class HandleType(ParametrizedAttribute, TypeAttribute):
        """!schedule.handle — a handle to payload IR or a logical workload object."""

        name = "schedule.handle"

    @irdl_attr_definition
    class PlanType(ParametrizedAttribute, TypeAttribute):
        """!schedule.plan — a schedule plan value."""

        name = "schedule.plan"

    @irdl_attr_definition
    class PolicyType(ParametrizedAttribute, TypeAttribute):
        """!schedule.policy — a reference to a policy rule."""

        name = "schedule.policy"

    # -- ops -----------------------------------------------------------------

    @irdl_op_definition
    class PlanOp(IRDLOperation):
        """schedule.plan — a named schedule plan holding decision ops."""

        name = "schedule.plan"
        sym_name = prop_def(StringAttr)
        source = opt_prop_def(PolicySourceAttr)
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
    class ApplyPolicyOp(IRDLOperation):
        """schedule.apply_policy — applies a named policy to bound handles."""

        name = "schedule.apply_policy"
        handles = var_operand_def(HandleType)
        policy = prop_def(StringAttr)

        def verify_(self) -> None:
            if not self.policy.data:
                raise VerifyException("schedule.apply_policy policy name must be non-empty")

    @irdl_op_definition
    class PreserveLayoutOp(IRDLOperation):
        """schedule.preserve_layout — declares layout preservation over a scope."""

        name = "schedule.preserve_layout"
        value = operand_def()
        layout = prop_def(StringAttr)
        scope = prop_def(StringAttr)

        def verify_(self) -> None:
            if not self.layout.data:
                raise VerifyException("schedule.preserve_layout layout must be non-empty")

    @irdl_op_definition
    class HoistPackOp(IRDLOperation):
        """schedule.hoist_pack — hoist a pack of an immutable operand out of a loop."""

        name = "schedule.hoist_pack"
        value = operand_def()
        outside = prop_def(StringAttr)
        layout = prop_def(StringAttr)

    @irdl_op_definition
    class PlaceOp(IRDLOperation):
        """schedule.place — assigns a logical object to a memory state.

        The optional ``capability`` operand names the contract capability that must
        allow the placement; that legality is a cross-op analysis (lowering/analyses.py).
        """

        name = "schedule.place"
        value = operand_def()
        capability = opt_operand_def(CapabilityType)
        state = prop_def(MemoryStateAttr)
        lifetime = opt_prop_def(StringAttr)

    @irdl_op_definition
    class KeepAccumulatorLiveOp(IRDLOperation):
        """schedule.keep_accumulator_live — no materialization before commit."""

        name = "schedule.keep_accumulator_live"
        value = operand_def()
        until = prop_def(StringAttr)

        def verify_(self) -> None:
            if not self.until.data:
                raise VerifyException("schedule.keep_accumulator_live requires an `until` marker")

    @irdl_op_definition
    class GroupDispatchOp(IRDLOperation):
        """schedule.group_dispatch — groups ops into one dispatch/command-buffer region."""

        name = "schedule.group_dispatch"
        items = var_operand_def()
        granularity = prop_def(DispatchGranularityAttr)

        def verify_(self) -> None:
            if not self.items:
                raise VerifyException("schedule.group_dispatch needs at least one item")

    @irdl_op_definition
    class VectorStrategyOp(IRDLOperation):
        """schedule.vector_strategy — selects vector lowering + tail strategy."""

        name = "schedule.vector_strategy"
        value = operand_def()
        strategy = prop_def(VectorStrategyAttr)
        tail = opt_prop_def(VectorStrategyAttr)

        def verify_(self) -> None:
            if self.tail is not None and self.tail.data in (VectorStrategy.FIXED_WIDTH, VectorStrategy.SCALABLE_VL):
                raise VerifyException(
                    "schedule.vector_strategy tail must be a tail policy (predicated_tail/masked_tail/scalar_cleanup)"
                )

    @irdl_op_definition
    class SelectInterfaceOp(IRDLOperation):
        """schedule.select_interface — selects an interface abstraction to materialize."""

        name = "schedule.select_interface"
        value = operand_def()
        interface = prop_def(StringAttr)
        reason = opt_prop_def(StringAttr)
        visibility = opt_prop_def(VisibilityAttr)

        def verify_(self) -> None:
            if self.interface.data not in KNOWN_INTERFACES:
                raise VerifyException(
                    "schedule.select_interface %r not a known interface abstraction "
                    "(known: %s)" % (self.interface.data, sorted(KNOWN_INTERFACES))
                )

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
    class ScheduleIfOp(IRDLOperation):
        """Schedule the selected payload branch with explicit captures and ordered results."""

        name = "schedule.if"
        condition = operand_def(i1)
        captures = var_operand_def()
        outputs = var_result_def()
        operation = prop_def(IntegerAttr)
        true_region = region_def("single_block")
        false_region = region_def("single_block")

        def verify_(self) -> None:
            for region in self.regions:
                if tuple(region.block.arg_types) != tuple(value.type for value in self.captures):
                    raise VerifyException("schedule branch arguments must match the captures")
                tail = region.block.last_op
                if not isinstance(tail, ScheduleReturnOp) or tuple(tail.operand_types) != tuple(self.result_types):
                    raise VerifyException("schedule branch results must match in type and order")

    @irdl_op_definition
    class ScheduleForOp(IRDLOperation):
        """Bind a payload loop's bounds, captures and ordered recurrence."""

        name = "schedule.for"
        lower = operand_def(IndexType)
        upper = operand_def(IndexType)
        step = operand_def(IndexType)
        initial = var_operand_def()
        captures = var_operand_def()
        outputs = var_result_def()
        operation = prop_def(IntegerAttr)
        owned_carry = opt_prop_def(IntegerAttr)
        body = region_def("single_block")
        irdl_options = (AttrSizedOperandSegments(as_property=True),)

        def verify_(self) -> None:
            carried = tuple(value.type for value in self.initial)
            arguments = (IndexType(), *carried, *(value.type for value in self.captures))
            tail = self.body.block.last_op
            if (tuple(self.body.block.arg_types) != arguments or tuple(self.result_types) != carried
                    or not isinstance(tail, ScheduleReturnOp) or tuple(tail.operand_types) != carried):
                raise VerifyException("schedule loop arguments and yields must match its ordered recurrence")
            tensors = [index for index, typ in enumerate(carried) if isinstance(typ, TensorType)]
            ownership = [] if self.owned_carry is None else [self.owned_carry.value.data]
            if len(tensors) > 1 or tensors != ownership:
                raise VerifyException("schedule loop must identify its single owned tensor carry")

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
        ApplyPolicyOp,
        PreserveLayoutOp,
        HoistPackOp,
        PlaceOp,
        KeepAccumulatorLiveOp,
        GroupDispatchOp,
        VectorStrategyOp,
        SelectInterfaceOp,
        ProgramOp,
        HostOp,
        DispatchOp,
        ScheduleForOp,
        ScheduleIfOp,
        ScheduleReturnOp,
    ]
    _ATTR_CLASSES = [
        HandleType,
        PlanType,
        PolicyType,
        MemoryStateAttr,
        DispatchGranularityAttr,
        VectorStrategyAttr,
        PolicySourceAttr,
        VisibilityAttr,
    ]
    SCHEDULE_DIALECT = Dialect(DIALECT_NAME, _OP_CLASSES, _ATTR_CLASSES)

    def get_dialect() -> Dialect:
        return SCHEDULE_DIALECT

    def build_example():
        """A small, verifiable module demonstrating schedule choices."""
        from xdsl.dialects.builtin import ArrayAttr, FunctionType, ModuleOp, TensorType, i8
        from xdsl.dialects.func import FuncOp, ReturnOp
        from xdsl.ir import Block, Region

        from merlin.compiler.dialects.contract import CapabilityOp

        Wt = TensorType(i8, [128, 64])
        blk = Block(arg_types=[Wt])
        (w,) = blk.args
        cap = CapabilityOp(
            result_types=[CapabilityType(StringAttr("toy_npu"))],
            properties={
                "sym_name": StringAttr("toy_npu"),
                "features": ArrayAttr([StringAttr("resident_packed_tensor")]),
            },
        )
        bind = BindOp(result_types=[HandleType()], properties={"target": StringAttr("@payload::@main::%matmul0")})
        apply_p = ApplyPolicyOp(operands=[[bind.handle]], properties={"policy": StringAttr("resident_packed_rhs")})
        pres = PreserveLayoutOp(
            operands=[w], properties={"layout": StringAttr("packed_rhs"), "scope": StringAttr("region")}
        )
        hoist = HoistPackOp(
            operands=[w], properties={"outside": StringAttr("@loop_i"), "layout": StringAttr("packed_rhs")}
        )
        place = PlaceOp(
            operands=[w, [cap.cap]],
            properties={"state": MemoryStateAttr(MemoryState.RESIDENT), "lifetime": StringAttr("region")},
        )
        keep = KeepAccumulatorLiveOp(operands=[w], properties={"until": StringAttr("epilogue_commit")})
        group = GroupDispatchOp(
            operands=[[w, w]], properties={"granularity": DispatchGranularityAttr(DispatchGranularity.COMMAND_BUFFER)}
        )
        vec = VectorStrategyOp(
            operands=[w],
            properties={
                "strategy": VectorStrategyAttr(VectorStrategy.SCALABLE_VL),
                "tail": VectorStrategyAttr(VectorStrategy.PREDICATED_TAIL),
            },
        )
        sel = SelectInterfaceOp(
            operands=[w],
            properties={
                "interface": StringAttr("resident_packed_tensor"),
                "reason": StringAttr("reuse_count >= threshold and capacity fits"),
                "visibility": VisibilityAttr(Visibility.SOFTWARE_VISIBLE),
            },
        )
        inner = Block()
        plan = PlanOp(
            regions=[Region([inner])],
            properties={
                "sym_name": StringAttr("resident_rhs_plan"),
                "source": PolicySourceAttr(PolicySource.KERNEL_MINING),
            },
        )
        ret = ReturnOp()
        blk.add_ops([cap, bind, apply_p, pres, hoist, place, keep, group, vec, sel, plan, ret])
        fn = FuncOp("decisions", FunctionType.from_lists([Wt], []), Region([blk]))
        return ModuleOp([fn])

else:  # pragma: no cover - exercised only when xDSL is absent

    def get_dialect():
        return None

    def build_example():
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
