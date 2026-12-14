"""Check exception diagnostics with literal strings."""

from contextlib import contextmanager

import pytest


def _includes(message, fragments):
    if isinstance(fragments, str):
        return fragments in message
    for fragment in fragments:
        _, match, message = message.partition(fragment)
        if not match:
            return False
    return True


@contextmanager
def raises(exception, *, contains=None, alternatives=()):
    with pytest.raises(exception) as error:
        yield error
    message = str(error.value)
    expected = (contains,) if contains is not None else alternatives
    assert any(_includes(message, fragments) for fragments in expected), (
        f"expected {expected!r} in {message!r}"
    )
