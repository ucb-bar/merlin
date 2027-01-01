"""The transfer semantics determine effect expressions, independently of the device."""

from copy import deepcopy

import pytest

from merlin.contracts.isa.dma_effects import AlignedDMA
from merlin.contracts.isa.effect_expression import Expr


def moves(width):
    def transfer(source, destination):
        return dict(cases=[dict(op="move", when=[], reads=[source], writes=[destination])])

    flags = dict(transposed=False, accumulate=False, null_is_zero=False, stride=None, block_stride=None,
                 format=None, through=None, copy=None)
    address = ["+", ["<<", ["last", "Select", "page"], 20], ["this", "offset"]]
    host = dict(flags, memory="host", rows=1, columns=["low", ["this", "span"], width], at=address)
    local = dict(flags, memory="buffer", rows=None, columns=None, at=["this", "cursor"])
    return transfer(host, local), deepcopy(transfer(local, host))


def derive(load, store, *, alias=None):
    return AlignedDMA.from_moves(load, store, line_slice=(2, 10), row_bytes="sw.line_bytes",
                                 beat_bytes="sw.beat_bytes", address_bits=40, reset_high=3,
                                 max_bytes=128, capacity="900", local_alias=alias)


@pytest.mark.parametrize("width", [11, 16])
def test_transfer_follows_isa_fields(width):
    binding = derive(*moves(width))
    region, = binding.host_region()["regions"]
    assert region["address"] == "latest(Select.page, 3) * (1 << 20) + offset"
    assert region["row_bytes"] == f"bits(span, 0, {width})"
    assert binding.local_rows() == dict(memory="buffer", row="bits(cursor, 2, 10)",
                                         rows=f"bits(span, 0, {width}) // sw.beat_bytes", columns="sw.line_bytes")


def test_limits_apply_before_either_address_is_truncated():
    binding = derive(*moves(11))
    last = {"sw.beat_bytes": 16, "Select.page": (1 << 20) - 1,
            "offset": (1 << 20) - 128, "span": 128, "cursor": 892 * 4}
    guard = Expr(binding.requires, set(last))
    assert guard(last)
    for field, value in (("span", 0), ("span", 144), ("cursor", 892 * 4 + 1),
                         ("cursor", 893 * 4), ("cursor", 1024 * 4), ("Select.page", 1 << 20)):
        assert not guard(last | {field: value})


def test_explicit_alias_preserves_alignment_and_the_last_row():
    load, store = moves(11)
    binding = derive(load, store, alias=8192)
    env = {"sw.beat_bytes": 16, "offset": 0, "span": 16, "cursor": 0}
    guard = Expr(binding.requires, {*env, "Select.page"})
    for base in (0, 8192):
        assert guard(env | {"cursor": base + 899 * 4})
        assert not guard(env | {"cursor": base + 900 * 4})
        assert not guard(env | {"cursor": base + 1})
    assert not guard(env | {"cursor": 4096})
    for bad in (2, 4095, 1 << 20):
        with pytest.raises(ValueError, match="DMA alias"):
            derive(load, store, alias=bad)


def test_reject_disagreement_or_noncontiguous_copy():
    load, store = moves(15)
    store["cases"][0]["writes"][0]["columns"][-1] = 14
    with pytest.raises(ValueError, match="reverse"):
        derive(load, store)
    load["cases"][0]["reads"][0]["stride"] = 5
    with pytest.raises(ValueError, match="contiguous"):
        derive(load, store)
