"""Source locations, model-only capacities and matched hardware profiles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath

from merlin.common.digest import is_sha256

from ..views import Record
from .profile import Selection


def _local(name: str) -> None:
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or str(path) != name:
        raise ValueError(f"expected a relative source path, got {name!r}")


def lines(path: str, *ranges: tuple[int, int]) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Select one or more inclusive ranges within a source file."""
    return path, ranges


@dataclass(frozen=True)
class Sources:
    """A pinned source tree and the subtree containing its hardware definitions."""

    name: str
    revision: str
    root: str

    def __post_init__(self) -> None:
        _local(self.root)
        if not self.name or not 7 <= len(self.revision) <= 64 or set(self.revision) - set("0123456789abcdef"):
            raise ValueError("expected a named tree and a hexadecimal source revision")

    def file(self, path: str) -> str:
        _local(path)
        return f"{self.root}/{path}"

    def cite(self, note: str, *spans: tuple[str, tuple[tuple[int, int], ...]]) -> str:
        if not note or not spans:
            raise ValueError("expected an observation and at least one source range")
        sites = []
        for path, ranges in spans:
            _local(path)
            if not ranges or any(type(a) is not int or type(b) is not int or not 1 <= a <= b for a, b in ranges):
                raise ValueError("invalid source range")
            sites.append(path + ":" + ",".join(f"{a}-{b}" for a, b in ranges))
        return f"{self.name} {self.revision} {' and '.join(sites)} ({note})"


@dataclass(frozen=True)
class ModelLimit:
    """A measured model capacity is scoped to an explicit set of input files."""

    model: str
    source: str

    def record(self, *, pins: dict[str, str], **capacities: int) -> Record:
        _local(self.source.partition("#")[0])
        if not self.model or not pins or not all(k.isidentifier() and is_sha256(v) for k, v in pins.items()):
            raise ValueError("expected a model and named SHA-256 pins")
        if not capacities or any(
            not k.isidentifier() or k == "source" or k.endswith("_sha256") or type(v) is not int or v < 1
            for k, v in capacities.items()
        ):
            raise ValueError("expected positive named capacities")
        hashes = {f"{key}_sha256": digest for key, digest in pins.items()}
        return {self.model: {**capacities, "source": self.source, **hashes}}


@dataclass(frozen=True)
class Resources:
    """Check the exact shape, then require a subset of the advertised resources."""

    profile: Selection

    def has_geometry(self, **dimensions: int) -> bool:
        data = self.profile.geometry
        return data == dimensions and all(type(data[k]) is type(dimensions[k]) is int for k in dimensions)

    def provides(self, **required: int | bool) -> bool:
        data = self.profile.resources
        return all(type(data.get(k)) is type(v) and data[k] == v for k, v in required.items())

    def resource_count(self, group: str, key: str) -> int:
        data = self.profile.resources.get(group)
        count = data.get(key) if isinstance(data, dict) else None
        return count if type(count) is int and count >= 0 else 0
