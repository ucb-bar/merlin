"""Validate selected hardware against a source-pinned profile before enabling a capability."""

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Mapping

from ..model import canonical, configuration_digest


def _hex(value: object, length: int) -> bool:
    return isinstance(value, str) and len(value) == length and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True, kw_only=True)
class Profile:
    """Profile identity is independent of the hardware geometry selected by the author."""

    schema: str
    transport: str
    qualification: str
    revisions: Mapping[str, str]
    sources: tuple[str, ...]
    source_pins: Mapping[str, str] = field(default_factory=dict)

    def select(self, data: dict) -> "Selection":
        if (not isinstance(data, dict) or data.get("schema") != self.schema or data.get("transport") != self.transport
                or data.get("qualification") != self.qualification or not isinstance(data.get("name"), str)
                or not data["name"]):
            raise ValueError(f"expected a named {self.schema} profile {self.schema.rsplit('.', 1)[-1]}")
        source = data.get("source")
        if not isinstance(source, dict) or not all(_hex(source.get(key), 40) for key in self.revisions):
            raise ValueError(f"expected pinned {' and '.join(self.revisions.values())} revisions")
        hashes = source.get("sha256")
        if not isinstance(hashes, dict) or not all(_hex(hashes.get(key), 64) for key in self.sources):
            raise ValueError("missing pinned source digests")
        if self.source_pins:
            # An exporter may record additional files beyond the declared input set.
            inputs = {key: source[key] for key in self.revisions}
            inputs["sha256"] = {path: hashes[path] for path in self.sources}
            digest = sha256(canonical(inputs) + b"\n").hexdigest()
            if self.source_pins.get(data["name"]) != digest:
                raise ValueError("profile name or source identity differs from the pinned build")
        for section in ("resources", "geometry"):
            if not isinstance(data.get(section), dict):
                raise ValueError(f"expected profile {section} record")

        return Selection(data["name"], sha256(canonical(data) + b"\n").hexdigest(),
                         data["geometry"], data["resources"])


@dataclass(frozen=True)
class Selection:
    name: str
    digest: str
    geometry: dict
    resources: dict

    def bind(self, record: dict, key: str) -> None:
        config = record["config"]
        config["parameters"] = {**config["parameters"], key: {"name": self.name, "sha256": self.digest}}
        record["sw"]["configuration"] = config["parameters"]
        record["isa"]["configuration_sha256"] = configuration_digest(config)
