# Migrated from merlin-full-model@e7df771e8: merlin/tests/ir/test_xdsl_schedule.py
"""schedule dialect: metadata, build+verify, invalid cases, round-trip."""

from __future__ import annotations

import pytest

from tests.assertions import raises

from merlin.compiler.dialects import xdsl_context as _common
from merlin.compiler.dialects import contract as c
from merlin.compiler.dialects import schedule as s

pytestmark = pytest.mark.skipif(not _common.HAS_XDSL, reason="xDSL not installed")


def test_metadata():
    assert s.DIALECT_NAME == "schedule"
    d = s.get_dialect()
    names = {op.name for op in d.operations}
    assert names == {"schedule." + o for o in s.OPS}


def test_build_verify_roundtrip():
    m = s.build_example()
    m.verify()
    m2 = _common.roundtrip(m, s.get_dialect(), c.get_dialect())
    m2.verify()
    assert _common.text(m) == _common.text(m2)


def _value():
    from xdsl.dialects.builtin import TensorType, i8
    from xdsl.ir import Block

    return Block(arg_types=[TensorType(i8, [4, 4])]).args[0]


def test_select_interface_rejects_unknown_interface():
    from xdsl.dialects.builtin import StringAttr
    from xdsl.utils.exceptions import VerifyException

    op = s.SelectInterfaceOp(operands=[_value()], properties={"interface": StringAttr("warp_drive")})
    with raises(VerifyException, contains="not a known interface"):
        op.verify()


def test_vector_strategy_rejects_non_tail_policy():
    from xdsl.utils.exceptions import VerifyException

    op = s.VectorStrategyOp(
        operands=[_value()],
        properties={
            "strategy": s.VectorStrategyAttr(s.VectorStrategy.SCALABLE_VL),
            "tail": s.VectorStrategyAttr(s.VectorStrategy.FIXED_WIDTH),
        },
    )
    with raises(VerifyException, contains="tail must be a tail policy"):
        op.verify()


def test_group_dispatch_rejects_empty():
    from xdsl.utils.exceptions import VerifyException

    op = s.GroupDispatchOp(
        operands=[[]], properties={"granularity": s.DispatchGranularityAttr(s.DispatchGranularity.OP)}
    )
    with raises(VerifyException, contains="at least one item"):
        op.verify()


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


def test_bad_enum_spelling_rejected_by_parser():
    from xdsl.parser import Parser
    from xdsl.utils.exceptions import ParseError

    ctx = _common.make_context(s.get_dialect())
    ir = '"schedule.bind"() <{target = "@x"}> : () -> !schedule.handle\n'
    Parser(ctx, ir).parse_op()  # sanity: valid op parses
    bad = (
        '"schedule.vector_strategy"(%0) <{strategy = #schedule<vector_strategy warp_speed>}> : (!schedule.handle) -> ()'
    )
    with pytest.raises(Exception):
        Parser(ctx, "%0 = " + ir + bad).parse_module()
