"""Read bytes under shared per-argument base alignment."""

import pytest

from merlin.contracts.hardware.read_packets import GreedyReads
from merlin.tools.cca.read_traffic import ReadTraffic, _cost, cost_change, shared_rule


@pytest.mark.parametrize("sizes", [(1,), (2, 16), (4, 8, 32)])
def test_split_packets_match_stepping_at_all_residues(sizes):
    rule = GreedyReads(sizes)
    for offset in range(max(sizes)):
        for width in range(1, 4 * max(sizes) + 2):
            packets = list(rule.row(offset, width))
            assert _cost(rule, offset, width) == (len(packets), sum(p.size for p in packets))
    assert _cost(rule, 0, 2**40) == (2**40 // max(sizes), 2**40)


def test_argument_residues_are_shared_by_rows_and_independent_across_arguments():
    rule = GreedyReads((8,))
    traffic = ReadTraffic(rule)
    # Two adjacent halves never both straddle a packet at the same base.
    traffic.add("x", 0, 4, prefix=True)
    traffic.add("x", 4, 4, prefix=False)
    x = traffic.describe()
    assert x["independent_base_byte_range"] == [16, 24]
    traffic.add("y", 6, 4, prefix=True)
    both = traffic.describe()
    assert both["independent_base_byte_range"] == [24, 40]
    assert both["aligned"] == {
        "packets": 4, "packet_bytes": 32, "payload_bytes": 12, "overfetch_bytes": 20,
        "prefix_packets": 3, "prefix_packet_bytes": 24,
    }
    assert both["by_argument"]["x"] == x["aligned"]
    change = cost_change({"read_traffic": x}, {"read_traffic": both})["aligned_read_change"]
    assert change["base_alignment_assumed"] == 8
    assert change["delta"]["packet_bytes"] == 16
    assert not cost_change({}, {"read_traffic": both})
    assert not cost_change({"read_traffic": x}, {"read_traffic": ReadTraffic(GreedyReads((4,))).describe()})


def test_unknown_mover_does_not_invent_a_selection_rule():
    a = GreedyReads((4, 16))
    x = {"read_packets": a.record()}
    y = {"read_packets": GreedyReads((16,)).record()}
    assert shared_rule({"stream": x, "other": x}) == a
    for movers in ({}, {"port": {}}, {"x": x, "y": {}}, {"x": x, "y": y}):
        assert shared_rule(movers) is None


def test_address_sweep_has_a_budget():
    counts = ReadTraffic(GreedyReads((2**20,)))
    counts.add("x", 0, 4, prefix=True)
    result = counts.describe()
    assert result["aligned"]["packet_bytes"] == 2**20
    assert "independent_base_byte_range" not in result
