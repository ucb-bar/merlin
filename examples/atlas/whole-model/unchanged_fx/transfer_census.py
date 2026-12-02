"""Host<->device transfer and program-load census of one model execution record.

The census reads the ``launches``/``transfers`` lists that ``ModelRuntime`` and
``FunctionalModelRuntime`` record.  Each transfer carries ``after_launch``, the
number of launches started before it, so it can be classified as

* ``before_first_launch``: application inputs/parameters staged before any work,
* ``between_launches``: host<->device traffic interleaved with Atlas launches,
* ``after_last_launch``: final result readback.

Device-resident applications must drive ``between_launches`` to zero.  Program
loads are counted as image switches between consecutive launches: the generated
host runtime (``atlas_host_ensure_loaded``) rewrites IMEM exactly when the
requested image differs from the resident one.
"""

from __future__ import annotations

from collections import Counter

CENSUS_SCHEMA = "merlin.atlas_transfer_census.v1"
PHASES = ("before_first_launch", "between_launches", "after_last_launch")


def _phase(after_launch: int, launches: int) -> str:
    if type(after_launch) is not int or not 0 <= after_launch <= launches:
        raise ValueError("transfer launch ordinal is outside the execution")
    if after_launch == 0:
        return "before_first_launch"
    if after_launch == launches:
        return "after_last_launch"
    return "between_launches"


def transfer_census(record: dict) -> dict:
    launches = record["launches"]
    transfers = record["transfers"]
    images = [row["image_sha256"] for row in launches]
    loads = sum(1 for index, image in enumerate(images) if index == 0 or image != images[index - 1])
    phases = {phase: {"write_bytes": 0, "read_bytes": 0, "writes": 0, "reads": 0} for phase in PHASES}
    for row in transfers:
        if row["operation"] not in ("write", "read") or type(row["bytes"]) is not int or row["bytes"] < 0:
            raise ValueError("unknown host transfer record")
        bucket = phases[_phase(row["after_launch"], len(launches))]
        bucket[row["operation"] + "_bytes"] += row["bytes"]
        bucket[row["operation"] + "s"] += 1
    return {
        "schema": CENSUS_SCHEMA,
        "device_launches": len(launches),
        "image_loads": loads,
        "distinct_images": len(set(images)),
        "host_to_device_bytes": sum(row["write_bytes"] for row in phases.values()),
        "device_to_host_bytes": sum(row["read_bytes"] for row in phases.values()),
        "phases": phases,
        "launches_per_image": dict(sorted(Counter(images).items())),
    }
