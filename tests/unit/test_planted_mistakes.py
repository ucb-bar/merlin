"""No library checker accepts a wrong schedule, over mistakes planted in the schedules its own tests produce.

See ``tests/planted_mistakes.py``. To print the table, with more mistakes per schedule:

    PLANTED_EACH=20 python -m pytest -s tests/unit/test_planted_mistakes.py
"""

import collections
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from merlin import library
from tests.planted_mistakes import CHECKERS

ROOT = Path(__file__).resolve().parents[2]
UNIT = ROOT / "tests/unit"
#: Test files that together make every checker in CHECKERS accept schedules.
SOURCES = [
    "compiler/target/test_window_spans.py", "compiler/target/test_window_groups.py",
    "compiler/target/test_regular_steps.py",
    "compiler/pipeline/test_quantized_mean.py",
    "compiler/pipeline/test_pipeline.py::test_transforms_run_in_plan_order_and_are_checked_each",
    "verification/test_schedule.py", "compiler/schedule/test_rolling_cli.py",
    *(f"compiler/target/test_{name}.py" for name in (
        "dense_products", "compact_dense_bias", "loop_tiling_tails", "panel_tile_loads", "dense_segmented_blocks",
        "dense_ready_input_bias", "compact_dense_group_readout", "dense_shared_rhs", "dense_array_retention",
        "configuration_elision", "configuration_loops", "counted_configuration_cleanup", "private_copy_elimination",
        "completion_streams", "spatial_producer"))]
#: Catalog entries whose checker gets no planted mistakes here, and why. The list may only shrink.
NOT_PLANTED = {
    "move.split_rows": "test_movement_rows.py breaks its programs and executes them",
    "contract.accumulate": "test_contraction_accumulate.py breaks its programs and executes them",
}


def plant(folder, blind):
    folder.mkdir()
    env = {**os.environ, "PLANTED_SCHEDULES": "1", "PYTHONHASHSEED": "0", "PLANTED_BLIND": "1" if blind else "",
           "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "src")])}
    # A fixed sample gives both arms the same mutations independent of runner speed.
    env = {"PLANTED_EACH": "3", "PLANTED_SECONDS": "0", **env}

    def run(source):
        out = folder / f"{Path(source).stem}.jsonl"
        done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "tests.planted_mistakes",
                               f"--basetemp={folder / Path(source).stem}", str(UNIT / source)],
                              cwd=ROOT, env={**env, "PLANTED_OUT": str(out)}, capture_output=True, text=True)
        # Without mistakes let through, planting must not disturb the tests it runs in.
        assert done.returncode == 0 or blind and done.returncode == 1, done.stdout[-3000:]
        return [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []

    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    with ThreadPoolExecutor(max(1, min(4, cpus // 2))) as pool:
        rows = [row for found in pool.map(run, SOURCES) for row in found]
    table = collections.defaultdict(collections.Counter)
    for row in rows:
        table[row["checker"]][row["verdict"]] += 1
    return rows, table


def test_every_catalog_entry_is_planted_or_says_why_not():
    checkers = {entry["id"]: library.resolve(entry["checker"]) for entry in library.catalog().values()}
    planted = {id(library.resolve(name)) for name in CHECKERS}
    assert {name for name, checker in checkers.items() if id(checker) not in planted} == set(NOT_PLANTED)


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    folder = tmp_path_factory.mktemp("planted")
    with ThreadPoolExecutor(2) as pool:  # each half waits for its own processes
        return dict(zip((False, True), pool.map(lambda blind: plant(folder / str(blind), blind), (False, True))))


@pytest.mark.parametrize("blind", [False, True], ids=["real", "blind"])
def test_planted_mistakes(planted, blind):
    rows, table = planted[blind]
    print(f"\n{'accept everything' if blind else 'real checkers'}")
    for name, count in sorted(table.items()):
        print(f"  {name.partition(':')[2]:40} {dict(count)}")
    assert set(table) == set(CHECKERS)
    if directory := os.environ.get("MERLIN_MUTATION_REPORT"):
        path = Path(directory) / ("bypass.jsonl" if blind else "checked.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    if blind:
        # Bypassing each checker must expose at least one independently observable failure.
        assert all(count["WRONG"] for count in table.values())
    else:
        assert not [row for row in rows if row["verdict"] not in {"refused", "harmless"}]
        assert all(count["refused"] >= 5 for count in table.values())
