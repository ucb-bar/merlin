"""The transfer semantics determine effect expressions, independently of the device."""

from copy import deepcopy

import pytest

from merlin.contracts.isa.dma_effects import AlignedDMA


def moves(width):
    def transfer(source, destination):
        return dict(cases=[dict(op="move", when=[], reads=[source], writes=[destination])])

    flags = dict(transposed=False, accumulate=False, null_is_zero=False, stride=None, block_stride=None,
                 format=None, through=None, copy=None)
    address = ["+", ["<<", ["last", "Select", "page"], 20], ["this", "offset"]]
    host = dict(flags, memory="host", rows=1, columns=["low", ["this", "span"], width], at=address)
    local = dict(flags, memory="buffer", rows=None, columns=None, at=["this", "cursor"])
    return transfer(host, local), deepcopy(transfer(local, host))


def derive(load, store):
    return AlignedDMA.from_moves(load, store, line_slice=(2, 10), row_bytes="sw.line_bytes",
                                 beat_bytes="sw.beat_bytes", address_bits=40, reset_high=3)


@pytest.mark.parametrize("width", [11, 16])
def test_transfer_follows_isa_fields(width):
    binding = derive(*moves(width))
    region, = binding.host_region()["regions"]
    assert region["address"] == "latest(Select.page, 3) * (1 << 20) + offset"
    assert region["row_bytes"] == f"bits(span, 0, {width})"
    assert binding.local_rows() == dict(memory="buffer", row="bits(cursor, 2, 10)",
                                         rows=f"bits(span, 0, {width}) // sw.beat_bytes", columns="sw.line_bytes")


def test_reject_disagreement_or_noncontiguous_copy():
    load, store = moves(15)
    store["cases"][0]["writes"][0]["columns"][-1] = 14
    with pytest.raises(ValueError, match="reverse"):
        derive(load, store)
    load["cases"][0]["reads"][0]["stride"] = 5
    with pytest.raises(ValueError, match="contiguous"):
        derive(load, store)
