"""Public contracts between authored views. The serializers own the record layouts."""

from typing import Any, Literal, NotRequired, TypeAlias, TypedDict

# Boundary for serialized, heterogeneous contract metadata.
Record: TypeAlias = dict[str, Any]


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


class Application(_View):
    schema: Literal["merlin.design.app"]
    matmuls: list[dict]
    workloads: list[dict]
    acceptance: dict
    reference_kernels: NotRequired[dict]
