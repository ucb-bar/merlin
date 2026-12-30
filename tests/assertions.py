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


def product_tensors(params):
    """The tensors of a traced matmul as ``command_stream.check_matmul`` takes them."""
    size = {"i8": 1, "i32": 4}
    return {role: {"name": role, "address": p["address"], "bytes": size[p["element"]], "shape": p["shape"]}
            for role, p in zip(("lhs", "rhs", "output"), params, strict=True)}
