"""Fact records: a value about the hardware plus the IR ops and source lines that establish it."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMA = "merlin.circt_facts"


@dataclass(frozen=True)
class SourceRef:
    """A location carried through lowering: an authored source line or a FIRRTL line."""

    file: str
    line: int
    col: int

    @property
    def generated(self) -> bool:
        return self.file.endswith(".fir")

    def __str__(self) -> str:
        return f"{self.file}:{self.line}:{self.col}"


@dataclass(frozen=True)
class Evidence:
    """One IR operation supporting a fact, with the source lines it was lowered from."""

    module: str
    ir: str
    rtl: tuple[SourceRef, ...]
    instance: str = ""


@dataclass(frozen=True)
class Fact:
    id: str
    kind: str
    summary: str
    value: dict
    evidence: tuple[Evidence, ...] = ()


@dataclass
class FactSet:
    design: str
    top: str
    inputs: dict
    facts: list[Fact] = field(default_factory=list)

    def get(self, fact_id: str) -> Fact:
        for fact in self.facts:
            if fact.id == fact_id:
                return fact
        raise KeyError(fact_id)

    def of_kind(self, kind: str) -> list[Fact]:
        return [f for f in self.facts if f.kind == kind]

    def to_json(self) -> dict:
        return {"schema": SCHEMA, "design": self.design, "top": self.top, "inputs": self.inputs,
                "facts": [asdict(f) for f in self.facts]}

    def digest(self) -> str:
        """Identify the fact values and their evidence, independent of the filename."""
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_json(cls, doc: dict) -> FactSet:
        if doc.get("schema") != SCHEMA:
            raise ValueError(f"expected schema {SCHEMA}, found {doc.get('schema')!r}")
        facts = [
            Fact(f["id"], f["kind"], f["summary"], f["value"], tuple(
                Evidence(e["module"], e["ir"], tuple(SourceRef(**r) for r in e["rtl"]), e["instance"])
                for e in f["evidence"]))
            for f in doc["facts"]
        ]
        return cls(doc["design"], doc["top"], doc["inputs"], facts)

    def write(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_json(), indent=1) + "\n")

    @classmethod
    def read(cls, path: Path) -> FactSet:
        return cls.from_json(json.loads(Path(path).read_text()))
