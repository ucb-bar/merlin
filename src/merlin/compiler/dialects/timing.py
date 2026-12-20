# Migrated from merlin-scheduling@06d11f6e6: src/merlin/xdsl_dialects/schedule.py
"""The self-contained part of the schedule dialect used by instruction schedulers."""

from __future__ import annotations

from xdsl.dialects.builtin import IntegerAttr, StringAttr, i64
from xdsl.dialects.utils import EnumAttribute
from xdsl.ir import (
    Dialect,
    ParametrizedAttribute,
    SpacedOpaqueSyntaxAttribute,
    TypeAttribute,
)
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
)
from xdsl.traits import NoTerminator
from xdsl.utils.exceptions import VerifyException
from xdsl.utils.str_enum import StrEnum


class PolicySource(StrEnum):
    MANUAL = "manual"
    KERNEL_MINING = "kernel_mining"
    GRID_SEARCH = "grid_search"
    EVOLUTIONARY_SEARCH = "evolutionary_search"
    MAP_ELITES = "map_elites"
    ORACLE = "oracle"


@irdl_attr_definition
class PolicySourceAttr(EnumAttribute[PolicySource], SpacedOpaqueSyntaxAttribute):
    """#schedule.policy_source — provenance of a schedule decision."""

    name = "schedule.policy_source"


@irdl_attr_definition
class HandleType(ParametrizedAttribute, TypeAttribute):
    """!schedule.handle — a handle to payload IR or a logical workload object."""

    name = "schedule.handle"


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
class TimeAnnotationOp(IRDLOperation):
    """A selected issue/completion point in an explicitly named clock.

    This is a decision to check against target timing effects, never a
    declaration of hardware latency or permission to remove a wait.
    """

    name = "schedule.time_annotation"
    target = operand_def(HandleType)
    event = prop_def(StringAttr)
    cycle = prop_def(IntegerAttr)
    clock = prop_def(StringAttr)

    def verify_(self) -> None:
        if self.event.data not in ("issue", "complete"):
            raise VerifyException("time_annotation event must be issue or complete")
        if self.cycle.type != i64 or self.cycle.value.data < 0 or not self.clock.data:
            raise VerifyException("time_annotation needs a nonnegative i64 cycle and explicit clock")


@irdl_op_definition
class OverlapOp(IRDLOperation):
    """Require or forbid overlap between two bound operation lifetimes."""

    name = "schedule.overlap"
    first = operand_def(HandleType)
    second = operand_def(HandleType)
    mode = prop_def(StringAttr)

    def verify_(self) -> None:
        if self.first is self.second or self.mode.data not in ("require", "forbid"):
            raise VerifyException("overlap needs distinct handles and require/forbid mode")


@irdl_op_definition
class DrainOp(IRDLOperation):
    """Complete this fixed-latency scope before transferring control."""

    name = "schedule.drain"
    cycle = prop_def(IntegerAttr)
    clock = prop_def(StringAttr)

    def verify_(self) -> None:
        if self.cycle.type != i64 or self.cycle.value.data < 0 or not self.clock.data:
            raise VerifyException("drain needs a nonnegative i64 cycle and explicit clock")


@irdl_op_definition
class AwaitCompletionOp(IRDLOperation):
    """Select an actual source call's completion token, not a predicted time."""

    name = "schedule.await_completion"
    target = operand_def(HandleType)


def get_dialect() -> Dialect:
    """Register just the timing subset in standalone compilers."""
    return Dialect(
        "schedule",
        [PlanOp, BindOp, TimeAnnotationOp, OverlapOp, DrainOp, AwaitCompletionOp],
        [HandleType, PolicySourceAttr],
    )
