"""Independently named row operands, instruction modes and control fields."""
import pytest

from merlin.contracts.isa.controller import immediate_rows


def test_row_effects_follow_instruction_cases_and_reject_extra_guards():
    def tile(field):
        return dict(memory="tiles", format="half", at=["this", field], rows=["this", "extent"])

    def case(value):
        return dict(when=[[["this", "swizzle"], False], [["==", ["this", "code"], value], True]],
                    op="add", reads=[tile("left"), ["this", "constant"]], writes=[tile("result")])

    def bind(cases):
        return immediate_rows(cases, memories={"tiles": "physical"}, row_width="32", selector="code",
                              disabled="swizzle", formats={"half"}, operations={"add"})

    effect, guards, operand = bind([case(12), case(20)])
    assert operand == "constant" and guards == {"code": [12, 20], "swizzle": [0]}
    assert effect["reads"] == [dict(memory="physical", row="left", rows="extent", columns="32")]
    assert effect["writes"][0]["row"] == "result"
    other = case(20)
    other["when"].append([["this", "unmodeled"], False])
    with pytest.raises(ValueError, match="guard"):
        bind([other])
    other = case(20)
    other["writes"] = [tile("another")]
    with pytest.raises(ValueError, match="ambiguous"):
        bind([case(12), other])
    with pytest.raises(ValueError, match="ambiguous"):
        bind([case(12), case(12)])
