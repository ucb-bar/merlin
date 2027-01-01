"""A renamed transfer with three planes, three banks and a four-byte alignment."""

import pytest

from merlin.contracts.isa.plane_transfer import PlaneTransfer

RULE = {
    "selector": "which", "start": "to", "base": "from", "width": "span", "pitch": "jump",
    "rows": "count", "gated": "reserve", "planes": ["p", "q", "r"], "alignment": 4,
    "capacity": 96, "banks": 3, "address_bits": 8,
}
FIELDS = {"which": 2, "to": 32, "from": 4, "span": 8, "jump": 12, "count": 3, "reserve": 1}


def test_dense_destination_and_strided_source():
    plan = PlaneTransfer.resolve(RULE, FIELDS)
    assert (plan.plane, plan.bank, plan.stop) == ("r", 1, 56)
    assert list(plan.spans()) == [(4, 32, 8), (16, 40, 8), (28, 48, 8)]
    single = PlaneTransfer.resolve(RULE, FIELDS | {"jump": 0, "count": 0})
    assert single.rows == 1 and single.pitch == 8
    legacy = PlaneTransfer.resolve(RULE, FIELDS | {"reserve": 0, "to": 24})
    assert legacy.stop == 48
    assert list(PlaneTransfer.resolve(RULE, FIELDS | {"from": 224}).spans())[-1] == (248, 48, 8)
    assert PlaneTransfer.resolve(RULE, FIELDS | {"from": 228}, address_bits=9).base == 228


@pytest.mark.parametrize("wrong", [
    {"span": 0}, {"jump": 6}, {"from": 1}, {"which": 3}, {"which": -1}, {"reserve": 2},
    {"to": 24}, {"span": 7}, {"count": -1}, {"to": 80, "reserve": 0}, {"span": True}, {"from": 228},
])
def test_invalid_plane_requests(wrong):
    with pytest.raises(ValueError, match="plane|crosses"):
        PlaneTransfer.resolve(RULE, FIELDS | wrong)
