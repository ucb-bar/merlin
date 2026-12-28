# Migrated from merlin-full-model@e7df771e8: merlin/tests/ir/test_xdsl_schedule.py
"""schedule dialect: metadata, build+verify, invalid cases, round-trip."""

from __future__ import annotations

import pytest

from tests.assertions import raises

from merlin.compiler.dialects import xdsl_context as _common
from merlin.compiler.dialects import schedule as s

pytestmark = pytest.mark.skipif(not _common.HAS_XDSL, reason="xDSL not installed")


def test_metadata():
    assert s.DIALECT_NAME == "schedule"
    d = s.get_dialect()
    names = {op.name for op in d.operations}
    assert names == {"schedule." + o for o in s.OPS}


def test_dense_plan_parser_rejects_retired_and_legacy_operations():
    from xdsl.parser import Parser
    from xdsl.utils.exceptions import ParseError

    context = _common.make_context(s.get_dialect())
    Parser(context, '"schedule.bind"() <{target = "@x"}> : () -> !schedule.handle').parse_op()
    for name in ("place", "vector_strategy", "for", "if"):
        with raises(ParseError, contains=f"schedule.{name}"):
            Parser(context, f'"schedule.{name}"() : () -> ()').parse_op()


@pytest.mark.parametrize(("kind", "prefetch", "order", "error"), [
    (None, True, "prefetch_rhs_between_k_tiles", "unsupported executable panel issue order"),
    ("retained_lhs_segmented_k", False, "prefetch_rhs_between_k_tiles", "requires prefetch"),
    ("retained_lhs_segmented_k", True, "prefetch_rhs_between_k_tiles", None),
])
def test_pipeline_verifies_the_selected_issue_order(kind, prefetch, order, error):
    from xdsl.dialects.builtin import BoolAttr, StringAttr
    from xdsl.utils.exceptions import VerifyException

    bind = s.BindOp(result_types=[s.HandleType()], properties={"target": StringAttr("@work")})
    properties = {"prefetch": BoolAttr.from_bool(prefetch), "issue_order": StringAttr(order)}
    if kind is not None:
        properties["kind"] = StringAttr(kind)
    proposal = s.PanelPipelineOp(operands=[bind.handle], properties=properties)
    if error:
        with raises(VerifyException, contains=error):
            proposal.verify()
    else:
        proposal.verify()


def test_partition_rejects_noninteger_dense_cuts():
    from xdsl.dialects.builtin import ArrayAttr, DenseArrayBase, StringAttr, f32
    from xdsl.utils.exceptions import VerifyException

    bind = s.BindOp(result_types=[s.HandleType()], properties={"target": StringAttr("@work")})
    proposal = s.LoopTransformOp(operands=[bind.handle], properties={
        "action": StringAttr("partition"), "path": ArrayAttr([StringAttr("k")]),
        "cuts": DenseArrayBase.from_list(f32, [2.0]),
    })
    with raises(VerifyException, contains="interior cuts must be i64"):
        proposal.verify()


def test_dispatch_members_are_distinct_schedule_handles():
    from xdsl.dialects import arith
    from xdsl.dialects.builtin import StringAttr, i64
    from xdsl.utils.exceptions import VerifyException

    first, second = [s.BindOp(result_types=[s.HandleType()], properties={"target": StringAttr(name)}).handle
                     for name in ("a", "b")]

    def group(*items):
        return s.GroupDispatchOp.create(
            operands=items, properties={"granularity": s.DispatchGranularityAttr(s.DispatchGranularity.FUSED_REGION)}
        )

    group(first, second).verify()
    with pytest.raises(VerifyException, match="distinct handles"):
        group(first, first).verify()
    with pytest.raises(VerifyException, match="schedule.handle"):
        group(first, arith.ConstantOp.from_int_and_width(1, i64).result).verify()
