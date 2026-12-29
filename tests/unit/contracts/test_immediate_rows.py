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


def test_tiled_transfer_keeps_independent_pitch_padding_and_offset_bounds():
    from merlin.contracts.isa.effects import tiled_rows

    def access(groups, tail):
        return list(tiled_rows(
            "input", 100, groups=groups, columns=5, tile=8, element_bytes=2,
            row_stride=92, group_stride=6, row_tail=tail, column_tail=3,
            burst_tiles=2, offset_limit=256, when=True,
        ))

    body, last = access(2, 3)
    assert body["repeat"] == [[1, 96]] and body["requires"]
    assert last["address"] == 196 and last["rows"] == 5
    assert all(part["row_bytes"] == 74 and part["row_stride"] == 92 for part in (body, last))
    padded, = access(3, None)
    assert padded["repeat"] == [[3, 96]] and not padded["requires"]
