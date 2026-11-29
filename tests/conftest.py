"""Every test gets its own Merlin cache (merlin.common.cache): nothing reaches, or is reused from, the host's.

The launch guard (merlin.common.disk) is off: a test's temporary directory may sit on a small disk.
"""

import pytest


@pytest.fixture(autouse=True)
def _private_cache(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("MERLIN_CACHE", str(tmp_path_factory.mktemp("merlin-cache")))
    monkeypatch.setenv("MERLIN_MIN_FREE", "0")
