"""A two-bank store exercises port timing without a target scheduler."""

from dataclasses import asdict, replace

import pytest

from merlin.contracts.hardware.bank_ports import BankPort, Occupancy, RowWriters
from merlin.contracts.hardware.storage import BankedMemory
from merlin.contracts.isa.bank_schedule import BankSchedule
from merlin.contracts.isa.setting_effects import schedule_words
from merlin.tools.cca.bank_timing import ScalarAccesses, bank_timing

PORT = BankPort.contiguous(
    "tiles", BankedMemory(128, 2, 8, "tile_store"),
    FILL=Occupancy(1), USE=Occupancy(1, 4), WRITE=Occupancy(3, 4),
)
ISA = {"instructions": [
    {"id": name, "width": 8, "encoding": "word", "priority": 0, "mask": 15, "match": op,
     "operands": [], "operand_domains": []}
    for op, name in enumerate(("NOP", "FILL", "USE", "WRITE"))
]}


def event(pc, name, start, end):
    key = "local_reads" if name == "USE" else "local_writes"
    return {"pc": pc, "name": name, "effects": {key: [{"memory": "tiles", "rows": [start, end]}]}}


def test_shared_writers_need_room_for_the_last_pipeline_results():
    writers = RowWriters("SCAN", "tiles", units=3, depth=6, stall_at=5, in_flight=2, interlock_read_banks=True)
    first = range(32, 40), range(8)
    second = range(16, 24), range(8, 16)
    assert writers.contend(16, first, second)
    assert not replace(writers, stall_at=4).contend(16, first, second)
    assert not writers.contend(16, first, (range(40, 48), second[1]))
    assert not writers.contend(16, first, (first[1], second[1]))
    assert not writers.contend(8, first, second)


def test_scalar_lanes_use_the_same_rows_as_pending_copies():
    local = ScalarAccesses(replace(PORT, wrap_scalar=True, align_scalar_down=True))
    local.observe({"issues": 2, "local_reads": [], **event(0, "FILL", 0, 1)["effects"]})
    with pytest.raises(ValueError, match="pending channel 2"):
        local.address(1, 129, 4, False)
    assert local.address(2, 137, 4, True) == 8
    local.observe({"completes": 2})
    assert local.address(3, 131, 2, True) == 2
    assert local.address(4, 131, 1, False) == 3
    assert set(local.written) == {0, 1}
    assert PORT.scalar_address(3, 2) == 3
    with pytest.raises(ValueError, match="invalid row"):
        PORT.scalar_address(129, 1)


def test_physical_geometry_and_interval_boundaries():
    assert BankPort.read(asdict(PORT)) == PORT
    storage = {"tiles": {"banks": 2, "bytes": 128}}
    PORT.check(storage, set(PORT.uses))
    with pytest.raises(ValueError, match="unknown access"):
        PORT.check(storage, {"WRITE"})
    with pytest.raises(ValueError, match="physical memory"):
        PORT.check({"tiles": {"banks": 1, "bytes": 128}}, set(PORT.uses))
    for args in [(True, 4), (-1, 1), (0, 0)]:
        with pytest.raises(ValueError, match="occupancy"):
            Occupancy(*args)
    assert PORT.bank(0, 8) == 0 and PORT.bank(8, 16) == 1
    for rows in [(-1, 2), (8, 8), (8, 17), (7, 9)]:
        with pytest.raises(ValueError):
            PORT.bank(*rows)


def test_disjoint_rows_same_bank_and_distinct_banks():
    words = [2, 0, 1]
    events = [event(0, "USE", 0, 4), event(2, "FILL", 4, 8)]
    with pytest.raises(ValueError, match="issue at 2 before ready at 4"):
        list(schedule_words(ISA, words, banks=BankSchedule(PORT, events)))
    report = bank_timing(ISA, PORT, events, words)
    assert report["status"] == "requires_stalls"
    assert report["checks"][1]["bank"] == {"number": 0, "cycles": [5, 6], "blocked_by": [0]}
    events[1] = event(2, "FILL", 8, 12)
    assert bank_timing(ISA, PORT, events, words)["status"] == "no_conflict"


def test_issue_order_does_not_force_port_order():
    # The first write books [3,7). A one-cycle booking at 2 fits the hole.
    events = [event(0, "WRITE", 0, 4), event(1, "FILL", 5, 6), event(2, "FILL", 6, 7)]
    stamps = bank_timing(ISA, PORT, events, [3, 1, 1])["checks"]
    assert [row["issue"] for row in stamps] == [0, 1, 6]
    assert stamps[2]["bank"]["blocked_by"] == [0]


def test_missing_duplicate_and_unbound_effects_cannot_certify_a_schedule():
    good = event(0, "FILL", 0, 4)
    for events in ([], [good, good], [event(0, "FILL", 6, 9)], [event(0, "USE", 1, 2)],
                   [event(0, "NOP", 1, 2)], [good, event(1, "USE", 2, 3)]):
        assert bank_timing(ISA, PORT, events, [1])["status"] == "unresolved"
