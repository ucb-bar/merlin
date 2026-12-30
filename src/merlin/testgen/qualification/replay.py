"""Derive effects from a captured command stream, ignoring any precomputed transitions in the capture."""

import argparse
import json
from pathlib import Path

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.contracts import load_design
from merlin.contracts.isa.command_binding import load_command_binding
from merlin.contracts.isa.execution import Execution


def replay(design, target, commands):
    """The input uses the existing CCA oracle's raw command format, with optional scalar register values."""
    machine = Execution(design, target)

    def number(x):
        return int(x, 0) if isinstance(x, str) else x

    for step, event in enumerate(commands):
        raw = event.get("command", event)
        registers = {k: number(raw[k]) for k in ("rs1", "rs2") if k in raw}
        scalar = {int(k): number(v) for k, v in raw.get("scalar", {}).items()}
        yield machine.issue(step, number(raw["word"]), registers=registers, scalar=scalar, pc=number(raw.get("pc")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    design = load_design(args.spec)
    target = load_command_binding(args.spec, args.facts)
    args.out.mkdir(parents=True, exist_ok=False)
    summary = {"design_sha256": design.sha256, "facts_sha256": target.facts_sha256,
               "scope": "derived command effects only", "captures": []}
    for index, path in enumerate(args.traces):
        trace = json.loads(path.read_bytes())
        rows = list(replay(design, target, trace["commands"]))
        if not rows:
            raise ValueError(f"{path}: empty capture")
        out = args.out / f"effects-{index}.json"
        write_pretty_json(out, rows)
        launches = [r for r in rows if (r["transition"] or {}).get("action") == "launch"]
        loops = [r["loop"] for r in launches if "loop" in r]
        summary["captures"].append({
            "source_sha256": sha256_file(path), "source_design": trace.get("design"),
            "source_matches": trace.get("design") == design.sha256,
            "effects": out.name, "effects_sha256": sha256_file(out), "commands": len(rows),
            "launches": len(launches), "expanded": len(loops),
            "known_counts": sum(bool(loop["unrolls_to"]) and None not in loop["unrolls_to"].values()
                                for loop in loops),
            "bounded_launch_io": sum(all("ranges" in (loop[k] or {}) for k in ("reads", "writes"))
                                     for loop in loops),
        })
    write_pretty_json(args.out / "replay.json", summary)
    print({k: sum(row[k] for row in summary["captures"])
           for k in ("commands", "launches", "expanded", "known_counts", "bounded_launch_io")})


if __name__ == "__main__":
    main()
