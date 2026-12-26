"""Audit paired, self-checking ELF replays of a pass pipeline and its ablations."""

import argparse
import csv
import json
from pathlib import Path

from merlin.common.digest import sha256_file, write_pretty_json


def _require(value, message):
    if not value:
        raise ValueError(message)


def _replay(path, digest, engines, pins):
    record = json.loads((path / "elf-replay.json").read_text())
    rows = {item["engine"]: item for item in record["runs"]}
    _require(
        len(rows) == len(record["runs"]) and set(rows) == set(engines),
        f"{path}: engine set changed",
    )
    _require(len(engines) == len(set(engines)), "duplicate engine")
    _require(record["elf_sha256"] == digest, f"{path}: different ELF")
    for name, run in rows.items():
        expected = "cycle-approx" if name == engines[0] else "cycle-accurate"
        _require(run["fidelity"] == expected, f"{path}: wrong engine fidelity")
        build = run["engine_build"]
        (executable,) = (path / name).glob("*.elf")
        _require(
            sha256_file(executable) == digest and run["passed"] and build["pinned"],
            f"{path}: invalid replay",
        )
        _require(
            pins.setdefault(name, build["sha256"]) == build["sha256"],
            f"{path}: different engine build",
        )
        cycles = run["timed_cycles"]
        _require(type(cycles) is int and cycles > 0, f"{path}: incomplete timing")
        if name == engines[0]:
            profile = run["profile"]
            _require(
                profile["timing_complete"]
                and profile["estimated_cycles"] == cycles
                and profile["model_sha256"] == pins[name]["model"],
                f"{path}: timing model mismatch",
            )
    _require(
        len({rows[e]["timed_cycles"] for e in engines[1:]}) == 1,
        f"{path}: inconsistent RTL",
    )
    return [rows[e] for e in engines]


def _csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, *, control, ablations, engines):
    """Use one common pipeline as B. No-op binaries never count as successful decisions."""
    root = Path(root)
    arms = (*ablations, control)
    _require(
        len(arms) == len(set(arms)) > 1 and len(engines) >= 2,
        "need distinct variants and engines",
    )
    roster = {p.name for p in (root / "rank" / control).iterdir() if p.is_dir()}
    reference = json.loads((root / f"{control}.json").read_text())
    _require(
        len(roster) == len(reference["programs"])
        and {row["name"] for row in reference["programs"]} == roster,
        "missing generated program",
    )
    for arm in arms:
        verdict = json.loads((root / f"{arm}.json").read_text())
        _require(
            verdict["passed"]
            and verdict["programs"] == reference["programs"]
            and verdict["seed"] == reference["seed"],
            f"{arm}: changed program identities or failed check",
        )
        _require(
            roster
            and {p.name for p in (root / "rank" / arm).iterdir() if p.is_dir()}
            == roster,
            "mismatched case roster",
        )
    pins, binaries, pairs, selections = {}, {}, [], []
    seen = set()
    for case in sorted(roster):
        options, inputs = {}, set()
        for arm in arms:
            source = root / "rank" / arm / case
            inputs.add(
                (
                    sha256_file(source / "harness.c"),
                    sha256_file(source / "compile/input.interface.mlir"),
                )
            )
            (elf,) = source.glob("*.elf")
            digest = sha256_file(elf)
            model, rtl, *_ = _replay(
                root / "replayed" / arm / case, digest, engines, pins
            )
            if digest not in binaries:
                cost = _replay(root / "cost" / digest, digest, engines[:2], pins)
                for prior, current in zip((model, rtl), cost, strict=True):
                    _require(
                        prior["timed_cycles"] == current["timed_cycles"]
                        and current["execution_seconds"] > 0,
                        f"{case}: cost replay changed",
                    )
                binaries[digest] = {
                    "digest": digest,
                    "case": case,
                    "model": model["timed_cycles"],
                    "rtl": rtl["timed_cycles"],
                    "model_seconds": cost[0]["execution_seconds"],
                    "rtl_seconds": cost[1]["execution_seconds"],
                }
            row = binaries[digest]
            _require(
                row["model"] == model["timed_cycles"]
                and row["rtl"] == rtl["timed_cycles"],
                f"{case}: inconsistent repetitions",
            )
            options[arm] = row
        _require(len(inputs) == 1, f"{case}: different inputs, harness or interface")
        for arm in ablations:
            a, b = options[arm], options[control]
            key = tuple(sorted([a["digest"], b["digest"]]))
            status = (
                "unchanged"
                if key[0] == key[1]
                else "duplicate"
                if key in seen
                else "changed"
            )
            seen.add(key)
            x, y = (100 * (1 - b[k] / a[k]) for k in ("model", "rtl"))
            pairs.append(
                {
                    "case": case,
                    "a": arm,
                    "b": control,
                    "elf_a": a["digest"],
                    "elf_b": b["digest"],
                    "status": status,
                    "model": x,
                    "rtl": y,
                    "agree": ((x > 0) - (x < 0)) == ((y > 0) - (y < 0)),
                }
            )
        best = min(o["model"] for o in options.values())
        actual = min(o["rtl"] for o in options.values())
        chosen = [v for v in options.values() if v["model"] == best]
        selections.append(
            {
                "case": case,
                "choices": len({v["digest"] for v in options.values()}),
                "regret_pct": 100 * (max(v["rtl"] for v in chosen) / actual - 1),
            }
        )
    _csv(root / "binaries.csv", list(binaries.values()))
    _csv(root / "pairs.csv", pairs)
    _csv(root / "decisions.csv", selections)
    write_pretty_json(root / "pins.json", pins)
    return pairs, selections


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--control", required=True)
    parser.add_argument("--ablations", nargs="+", required=True)
    parser.add_argument(
        "--engines",
        nargs="+",
        required=True,
        help="timing model followed by RTL engine(s)",
    )
    analyze(**vars(parser.parse_args()))
