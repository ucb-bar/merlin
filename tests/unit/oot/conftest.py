import pytest

from merlin.oot.grading import run


@pytest.fixture(autouse=True)
def workers_stay_in_this_process(monkeypatch):
    """The fake engines here record what a worker did, and a forked worker would record it in its own memory."""
    monkeypatch.setattr(run, "_can_fork", lambda: False)
