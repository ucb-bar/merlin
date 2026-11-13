import pytest
from transfer_census import transfer_census


def record():
    launches = [{"image_sha256": image} for image in ("a", "a", "b", "a")]
    transfers = [
        {"operation": "write", "bytes": 10, "after_launch": 0},
        {"operation": "write", "bytes": 7, "after_launch": 1},
        {"operation": "read", "bytes": 3, "after_launch": 2},
        {"operation": "read", "bytes": 5, "after_launch": 4},
    ]
    return {"launches": launches, "transfers": transfers}


def test_census_classifies_transfers_and_counts_image_switches():
    census = transfer_census(record())
    assert census["device_launches"] == 4
    assert census["image_loads"] == 3
    assert census["distinct_images"] == 2
    assert census["host_to_device_bytes"] == 17 and census["device_to_host_bytes"] == 8
    assert census["phases"]["before_first_launch"] == {"write_bytes": 10, "read_bytes": 0, "writes": 1, "reads": 0}
    assert census["phases"]["between_launches"] == {"write_bytes": 7, "read_bytes": 3, "writes": 1, "reads": 1}
    assert census["phases"]["after_last_launch"] == {"write_bytes": 0, "read_bytes": 5, "writes": 0, "reads": 1}


@pytest.mark.parametrize("mutation", [{"after_launch": 5}, {"after_launch": -1}, {"operation": "copy"}, {"bytes": -1}])
def test_census_refuses_records_outside_the_execution(mutation):
    bad = record()
    bad["transfers"][0].update(mutation)
    with pytest.raises(ValueError):
        transfer_census(bad)
