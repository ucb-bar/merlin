"""Compare predictions recorded before a timing run with the paired grades and replays measured after it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from merlin.common.digest import (
    canonical_json,
    canonical_sha256,
    is_sha256,
    sha256_bytes,
    sha256_file,
)
from merlin.contracts.views import Record
from merlin.tools.cca import feedback, panel
from merlin.tools.cca.outcomes import Cycles, assess, checked_cycles

__all__ = ["checked_cycles", "compare"]

def _read(path: Path, expected: str | None = None) -> Record:
    def unique(entries: list[tuple[str, object]]) -> Record:
        if len(dict(entries)) != len(entries):
            raise ValueError(f"duplicate key in {path.name}")
        return dict(entries)

    raw = path.read_bytes()
    if expected is not None and sha256_bytes(raw) != expected:
        raise ValueError(f"changed {path.name}")
    data = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise TypeError(f"expected object in {path.name}")
    return data


def _population(frozen: Record, validation: Record, roster: list[str], grades: list[Record]) -> None:
    if not roster or len(set(roster)) != len(roster) or set(frozen) != set(roster) or frozen.keys() != validation.keys():
        raise ValueError("expected the full frozen population")
    for grade in grades:
        profiles = grade["metrics"]["profile_by_program"]
        if (grade["passed"] is not True or [p["name"] for p in grade["programs"]] != roster
                or profiles.keys() != frozen.keys() or grade["metrics"]["cycles_by_program"].keys() != frozen.keys()):
            raise ValueError("expected complete passing grades for the same population")
    if any(canonical_json(grades[0][k]) != canonical_json(grades[1][k]) for k in ("seed", "panel_sha256", "programs")):
        raise ValueError("grades cover different seeded panels")
    for case, pred in frozen.items():
        row = validation[case]
        if (pred["decision"] not in {"trial", "reject", "unchanged", "abstain"}
                or set(row) != set(pred) | {"before", "after", "speedup"}
                or canonical_json(pred) != canonical_json({k: row[k] for k in pred})):
            raise ValueError(f"{case} changed a frozen prediction")
        if Cycles(row["before"], row["after"]).speedup != row["speedup"]:
            raise ValueError(f"{case} disagrees on modeled speedup")


def _replay(roots: tuple[Path, ...], case: str, side: str) -> Path:
    label = case.split(":", 1)[-1]
    if not label or Path(label).name != label:
        raise ValueError("expected a single case name")
    paths = [root / f"{label}-{side}/elf-replay.json" for root in roots]
    matches = [p for p in paths if p.is_file()]
    if len(matches) != 1:
        raise ValueError(f"{case} {side} requires exactly one replay")
    return matches[0]


def compare(validation: Path, before: Path, after: Path, *replays: Path, predictions_sha256: str) -> Record:
    """Check an archived dense panel. The original forecast digest must come from outside the results."""
    if not is_sha256(predictions_sha256):
        raise ValueError("expected a frozen prediction digest")
    frozen = _read(validation.with_name("predictions.json"), predictions_sha256)
    observed = _read(validation)["cases"]
    grades = [_read(before), _read(after)]
    manifest = validation.parent / "extra/panel.json"
    inventory = _read(manifest, grades[0]["panel_sha256"])
    if sha256_file(manifest.with_name("package.json")) != inventory["package_sha256"]:
        raise ValueError("changed panel package")
    _population(frozen, observed, inventory["selected_cases"], grades)
    cases: Record = {}
    identity = None
    rtl, modeled, trials = {}, {}, {}
    for program in grades[0]["programs"]:
        case = program["name"]
        prediction = frozen[case]
        trials[case] = prediction["decision"] == "trial"
        row = {"decision": prediction["decision"]}
        arms = []
        for grade, side, command in zip(grades, ("before", "after"), ("commands", "proposed"), strict=True):
            _, arm = panel.verified_arm(grade, program, inventory["design_sha256"])
            if arm["commands_sha256"] != prediction[command] or arm["modeled_cycles"] != observed[case][side]:
                raise ValueError(f"{case} {side} disagrees with the executed schedule or timing")
            path = _replay(replays, case, side)
            receipt = feedback._rtl(path, arm)
            cycles, engine = receipt["call_cycles"], receipt["emulator"]
            if identity is not None and engine != identity:
                raise ValueError("simulator changed within the panel")
            identity = engine
            row[side] = {"cycles": cycles, "estimate": arm["modeled_cycles"], "elf_sha256": arm["elf_sha256"],
                         "commands_sha256": arm["commands_sha256"], "replay_sha256": receipt["receipt_sha256"]}
            arms.append(arm)
        left, right = arms
        if canonical_json(left["domain"]) != canonical_json(right["domain"]):
            raise ValueError(f"{case} changed the input, host or measurement domain")
        if (left["elf_sha256"] == right["elf_sha256"]) != (prediction["decision"] == "unchanged"):
            raise ValueError(f"{case} disagrees on binary change")
        rtl[case] = Cycles(row["before"]["cycles"], row["after"]["cycles"])
        modeled[case] = Cycles(left["modeled_cycles"], right["modeled_cycles"])
        cases[case] = row | {"domain_sha256": canonical_sha256(left["domain"]), "speedup": rtl[case].speedup}
    report = {"panel_sha256": grades[0]["panel_sha256"], "predictions_sha256": predictions_sha256,
              "engine": identity, "cases": cases, "rtl": assess(rtl, trials), "modeled": assess(modeled, trials),
              "modeled_selection_on_rtl": assess(rtl, {k: p.before > p.after for k, p in modeled.items()})}
    return report | {"citation": canonical_sha256(report)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("replays", type=Path, nargs="+")
    parser.add_argument("--predictions-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.validation, args.before, args.after, *args.replays,
                             predictions_sha256=args.predictions_sha256), indent=2))
