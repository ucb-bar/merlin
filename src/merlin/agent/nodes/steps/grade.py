"""The JSON verdict a grading command prints.

``Check``, ``Verdict`` and ``parse_verdict`` are verbatim from this file on
``refactor/incremental-migration``; resolve a merge by taking that file.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class Verdict:
    passed: bool
    checks: tuple[Check, ...] = ()
    score: float | None = None
    tier: str | None = None
    summary: str = ""
    error: str | None = None
    # Measurements a tier reports (e.g. {"cycles": 1234}) and files it produced
    # ([{"path": ..., "sha256": ..., "run": "fpga-run-elf ..."}]).
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: tuple[dict[str, Any], ...] = ()
    # Each tier's own metrics, by tier name (a combined verdict; see the module docstring).
    metrics_by_tier: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Advisory tiers' verdicts (as dicts), by tier name: recorded and shown, never deciding.
    advisory: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Measure tiers' verdicts (as dicts), by tier name: run only on a passing ladder; an objective scores them.
    measured: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def n_passed(self) -> int:
        return sum(c.passed for c in self.checks)

    def progress_key(self) -> tuple[int, float]:
        """Higher is better. Used to detect a plateau, never to decide success."""
        return (self.n_passed, self.score or 0.0)

    def failing(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not self.measured:  # only runs with measure tiers record them, so other records read as before
            del data["measured"]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Verdict:
        return cls(
            passed=bool(data.get("passed")),
            checks=tuple(Check(**c) for c in data.get("checks", ())),
            score=data.get("score"),
            tier=data.get("tier"),
            summary=str(data.get("summary", "")),
            error=data.get("error"),
            metrics=dict(data.get("metrics") or {}),
            artifacts=tuple(data.get("artifacts") or ()),
            metrics_by_tier={str(k): dict(v) for k, v in (data.get("metrics_by_tier") or {}).items()},
            advisory={str(k): dict(v) for k, v in (data.get("advisory") or {}).items()},
            measured={str(k): dict(v) for k, v in (data.get("measured") or {}).items()},
        )


def parse_verdict(stdout: str) -> Verdict:
    """Read the verdict from stdout: the whole text, or else its last JSON line."""
    candidates = [stdout] + [line for line in reversed(stdout.splitlines()) if line.strip().startswith("{")]
    for text in candidates:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("passed"), bool):
            checks = tuple(
                Check(
                    str(c.get("name", f"check{i}")),
                    bool(c.get("passed")),
                    str(c.get("detail", "")),
                )
                for i, c in enumerate(data.get("checks") or ())
                if isinstance(c, dict)
            )
            score = data.get("score")
            if not isinstance(score, (int, float)) or isinstance(score, bool):
                score = (sum(c.passed for c in checks) / len(checks)) if checks else float(data["passed"])
            metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
            artifacts = tuple(a for a in data.get("artifacts") or () if isinstance(a, dict))
            return Verdict(
                data["passed"], checks, float(score), summary=str(data.get("summary", "")),
                metrics=metrics, artifacts=artifacts,
            )  # fmt: skip
    raise ValueError("no JSON verdict with a boolean 'passed' field on stdout")
