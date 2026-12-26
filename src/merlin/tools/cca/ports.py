"""Pinned readers for external compiler publications. Never used to interpret CCA observations."""
from collections.abc import Callable
from dataclasses import dataclass

from merlin.contracts.providers import provider


@dataclass(frozen=True)
class Hooks:
    bind_image: Callable | None = None
    timing: Callable | None = None
    bind_connected: Callable | None = None
    replay_arm: Callable | None = None


def hooks(spec):
    if not spec or not spec.get("publication_sha256"):
        return Hooks()
    value = provider(spec.get("target"), "publication", expected=spec["publication_sha256"])
    if not isinstance(value, Hooks):
        raise ValueError("invalid publication reader")
    return value
