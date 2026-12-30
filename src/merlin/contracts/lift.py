"""Draft spec declarations from hardware inputs without running generators or editing a design."""

import json
import keyword
import tomllib
from pathlib import Path

from merlin.common.digest import sha256_bytes
from merlin.tools.circt.facts import SCHEMA, FactSet

from .authored import bundled
from .hardware.facts import derive, storage_fact
from .hardware.storage import BankedMemory
from .io import load_design
from .model import Design
from .views import Record


def _selections(fields: list[str]) -> dict[str, str]:
    chosen: dict[str, str] = {}
    for field in fields:
        name, _, key = field.partition("=")
        if not name.isidentifier() or keyword.iskeyword(name) or not key or name in chosen:
            raise ValueError(f"expected distinct name=source pairs, got {field!r}")
        chosen[name] = key
    return chosen


def _storage(doc: Record, chosen: dict[str, str], design: Design | None) -> list[str]:
    facts = FactSet.from_json(doc)
    lines = [f"# CIRCT {facts.design!r}, top {facts.top!r}"]
    if design is not None:
        derive(design, facts)
        declared = {name: row["rtl_fact"] for section in ("memories", "storage_resources")
                    for name, row in design.software.get(section, {}).items() if row.get("rtl_fact")}
        chosen = chosen or declared
        if not chosen or not chosen.items() <= declared.items():
            raise ValueError("expected storage names and RTL identities declared together in the spec")
    if not chosen:
        return [*lines, *(f"# {f.id!r}  {f.value['width']} bits x {f.value['depth']} rows per bank"
                          for f in facts.of_kind("storage"))]
    if len(set(chosen.values())) != len(chosen):
        raise ValueError("a physical memory can have only one owner")
    for name, key in chosen.items():
        fact = storage_fact({"rtl_fact": key}, facts)
        if fact is None or not fact.evidence:
            raise ValueError(f"{key}: missing storage evidence")
        v = fact.value
        if "bytes_per_bank" not in v or "total_bytes" not in v:
            raise ValueError(f"{key}: missing bank capacity")
        # CIRCT already combines slices that share an address into one word.
        banks = v["banks"] * v["instances"]
        row, tail = divmod(v["width"], 8)
        if tail:
            raise ValueError(f"{key}: expected consistent whole-byte rows and bank capacity")
        memory = BankedMemory(v["total_bytes"], banks, row, key)
        lines.append(f"{name} = {memory!r}")
    return lines


def _dimensions(doc: Record, chosen: dict[str, str], design: Design | None) -> list[str]:
    if not chosen:
        raise ValueError("select at least one dimension with name=group.field")
    lines: list[str] = []
    for name, path in chosen.items():
        value = doc
        for part in path.split("."):
            if not isinstance(value, dict) or part not in value:
                raise ValueError(f"missing profile field {path!r}")
            value = value[part]
        if type(value) is not int or value <= 0:
            raise ValueError(f"{path!r}: expected a positive integer literal")
        if design is not None:
            declared = (design.configuration or {}).get("parameters", {}).get(name)
            if type(declared) is not int or declared != value:
                raise ValueError(f"{name}: spec declares {declared!r}, source gives {value}")
        lines.append(f"{name}: int = {value}  # {path!r}")
    return lines


def _source(spec: Path, digest: str) -> str:
    lock = json.loads((spec.parent / "provenance/sources.json").read_bytes())
    matches = [(repo, source["revision"], path) for repo, source in lock["sources"].items()
               for path, sha in source.get("sha256", {}).items() if digest == sha]
    if len(matches) != 1:
        raise ValueError("profile digest must match exactly one pinned source")
    repo, revision, path = matches[0]
    return f"# {repo!r} at {revision!r}, {path!r}"


def lift(source: Path, fields: list[str], *, check: Path | None = None) -> str:
    """Read one snapshot. Check its identity before accepting any correspondence with a spec."""
    if check is not None and not bundled(check):
        raise ValueError("comparison requires a trusted bundled spec")
    data = source.read_bytes()
    digest = sha256_bytes(data)
    chosen = _selections(fields)
    lines = [f"# Input SHA-256 {digest}"]
    doc = tomllib.loads(data.decode()) if source.suffix.lower() == ".toml" else json.loads(data)
    try:
        if not isinstance(doc, dict):
            raise TypeError("expected a profile object or a CIRCT fact set")
        if doc.get("schema") == SCHEMA:
            lines.extend(_storage(doc, chosen, load_design(check) if check else None))
        else:
            if check:
                lines.append(_source(check, digest))
            lines.extend(_dimensions(doc, chosen, load_design(check) if check else None))
    except (KeyError, TypeError, AttributeError, IndexError) as error:
        raise ValueError(f"incomplete hardware input ({error})") from error
    return "\n".join(lines)
