"""Every test gets its own Merlin cache (merlin.common.cache): nothing reaches, or is reused from, the host's."""

import pytest


@pytest.fixture(autouse=True)
def _private_cache(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("MERLIN_CACHE", str(tmp_path_factory.mktemp("merlin-cache")))
