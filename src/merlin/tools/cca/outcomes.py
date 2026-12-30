"""Account for a decision on every member of a paired timing panel."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import exp, fsum, log
from statistics import geometric_mean

from merlin.contracts.views import Record


DEFAULT_PARITY_BPS = 100


def check_band(band_bps: int) -> None:
    if type(band_bps) is not int or not 0 <= band_bps < 10_000:
        raise ValueError("parity band must be between 0 and 9999 basis points")


def checked_cycles(receipt: Record, elf_sha256: str) -> tuple[int, tuple[str, Record]]:
    run, = receipt["runs"]
    if (receipt["elf_sha256"] != elf_sha256 or run["passed"] is not True
            or run["fidelity"] != "cycle-accurate" or type(run["timed_cycles"]) is not int
            or run["timed_cycles"] <= 0 or not isinstance(run["engine_build"].get("sha256"), dict)
            or not run["engine_build"]["sha256"]):
        raise ValueError("expected a passing, timed replay of the scheduled ELF with a simulator identity")
    return run["timed_cycles"], (run["engine"], run["engine_build"]["sha256"])


@dataclass(frozen=True)
class Cycles:
    before: int
    after: int

    def __post_init__(self) -> None:
        if any(type(v) is not int or v <= 0 for v in (self.before, self.after)):
            raise ValueError("expected positive integer cycle counts")

    @property
    def speedup(self) -> float:
        return self.before / self.after

    def outcome(self, band_bps: int) -> str:
        """Classify the speedup using an inclusive interval about one."""
        check_band(band_bps)
        delta = 10_000 * (self.before - self.after)
        if abs(delta) <= self.after * band_bps:
            return "parity"
        return "win" if delta > 0 else "loss"


def _sensitivity(ratios: list[float]) -> Record | None:
    """Extremes after removing any one workload. This measures dependence on a single case."""
    if len(ratios) < 2:
        return None
    gains = [log(x) for x in ratios]
    total = fsum(gains)
    return {"min": exp((total - max(gains)) / (len(gains) - 1)),
            "max": exp((total - min(gains)) / (len(gains) - 1))}


def assess(measured: Mapping[str, Cycles], trials: Mapping[str, bool], *, band_bps: int = DEFAULT_PARITY_BPS) -> Record:
    """Use the original program on every skipped case. Keep trial-only and full scores separate.

    Each workload has equal weight in the geometric means. The cycle sum
    instead models running every workload once. Neither assumes a traffic mix.
    """
    if not measured or measured.keys() != trials.keys() or any(type(v) is not bool for v in trials.values()):
        raise ValueError("expected one explicit trial decision per measured workload")
    selected = {k: p for k, p in measured.items() if trials[k]}
    withheld = {k: p for k, p in measured.items() if not trials[k]}

    def group(rows: Mapping[str, Cycles]) -> Record:
        outcomes = {key: p.outcome(band_bps) for key, p in rows.items()}
        return {
            "cases": len(rows),
            "speedup": geometric_mean(p.speedup for p in rows.values()) if rows else None,
            "wins": [k for k, outcome in outcomes.items() if outcome == "win"],
            "losses": [k for k, outcome in outcomes.items() if outcome == "loss"],
            "parity": sum(outcome == "parity" for outcome in outcomes.values()),
        }

    ratios = [p.speedup if trials[k] else 1.0 for k, p in measured.items()]
    baseline = sum(p.before for p in measured.values())
    saved = sum(p.before - p.after for p in selected.values())
    return {
        "cases": len(measured),
        "band_bps": band_bps,
        "trial_only": group(selected),
        "withheld": group(withheld),
        "unfiltered": geometric_mean(p.speedup for p in measured.values()),
        "with_fallback": geometric_mean(ratios),
        "leave_one_out": _sensitivity(ratios),
        "baseline_cycles": baseline,
        "saved_cycles": saved,
        "once_each": baseline / (baseline - saved),
        "oracle_upper_bound": geometric_mean(max(1.0, p.speedup) for p in measured.values()),
    }
