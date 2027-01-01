"""Public contracts between authored views. The serializers own the record layouts."""

from typing import Any, Literal, NotRequired, TypeAlias, TypedDict

# Boundary for serialized, heterogeneous contract metadata.
Record: TypeAlias = dict[str, Any]


def requirements(items: object) -> list[str]:
    """Check before serialization so a bare string never becomes a list of characters."""
    if not isinstance(items, (tuple, list)) or any(not isinstance(x, str) or not x.strip() for x in items):
        raise ValueError("unresolved requirements must be a sequence of nonempty strings")
    return list(items)


class _View(TypedDict):
    target: str
    unresolved: list[str]


class Configuration(_View):
    schema: Literal["merlin.design.config"]
    parameters: dict
    constants: dict
    domains: dict


class Numerics(_View):
    schema: Literal["merlin.design.nums"]
    formats: dict
    functions: dict
    reductions: dict
    policy: dict
    readouts: NotRequired[dict]
    elementwise: NotRequired[dict]
    regression: NotRequired[dict]


class Acceptance(TypedDict):
    kind: Literal["exact_integer", "unresolved"]
    scope: str
    device_errors: NotRequired[dict]


class Application(_View):
    schema: Literal["merlin.design.app"]
    matmuls: list[dict]
    workloads: list[dict]
    acceptance: dict
    reference_kernels: NotRequired[dict]
