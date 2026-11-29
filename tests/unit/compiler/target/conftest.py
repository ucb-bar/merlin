"""Ported family tests: sibling helper imports, and the tests that need unmigrated code.

``unmigrated.json`` maps a test id to why it cannot pass yet. Each is a strict expected
failure: when a later migration makes it pass, the run fails until the entry is removed.
"""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
UNMIGRATED = json.loads((HERE / "unmigrated.json").read_text())


def pytest_collection_modifyitems(config, items):
    for item in items:
        node = item.nodeid.split("tests/unit/compiler/target/", 1)[-1]
        if node in UNMIGRATED:
            item.add_marker(pytest.mark.xfail(strict=True, reason=UNMIGRATED[node]))
