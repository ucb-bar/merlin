# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["merlin"]
# [tool.uv.sources]
# merlin = { path = "..", editable = true }
# ///
"""Compare two placements of the bundled INT8 program on the CPU."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def lower(directory, plan=None):
    command = [
        sys.executable,
        "-m",
        "merlin.cli",
        "lower",
        "tests/fixtures/frontend/int8",
        "--design",
        "examples/designs/gemmini/spec",
        "--check",
        "each",
        "--out",
        str(directory),
    ]
    if plan:
        command.extend(["--plan", str(plan)])
    result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, text=True, check=False)
    if result.returncode:
        raise SystemExit(
            result.stdout or "Lowering failed. See the compiler diagnostic above."
        )
    program = directory / "forward"
    check = json.loads((program / "lowering.json").read_text())["check"]["final"]
    if not (
        check["ok"] and check["outputs_bit_exact"] and all(check["outputs_bit_exact"])
    ):
        raise SystemExit(f"Output mismatch. See {program / 'lowering.json'}")
    return json.loads((program / "placement.json").read_text())["sites"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "out/scratch/merlin-first-run"
    )
    parser.add_argument(
        "--host", nargs="+", default=["matmul_0"], help="Sites to place on the host"
    )
    args = parser.parse_args()
    out = args.out.resolve()
    print("Checking the default placement...", flush=True)
    baseline = lower(out / "default")
    names = [site["site"] for site in baseline]
    if set(args.host) - set(names):
        parser.error("Choose host sites from " + ", ".join(names))
    print("Moving " + ", ".join(args.host) + " to the host CPU...", flush=True)
    plan = out / "host.json"
    plan.write_text(
        json.dumps(
            {
                "schema": "merlin.plan",
                "placement": {"sites": dict.fromkeys(args.host, "host")},
            }
        )
    )
    trial = lower(out / "host", plan)
    placements = {site["site"]: site["placed"] for site in trial}
    if any(placements.get(name) != "host" for name in args.host):
        raise SystemExit(
            "The requested placement was not applied. Check host/forward/placement.json."
        )
    print()
    print("Operation   Default   With the plan")
    for site in baseline:
        name = site["site"]
        print(f"{name:<12}{site['placed']:<10}{placements[name]}")
    print()
    print("Both placements matched the original program bit for bit.")
    print(f"Files: {out}")


if __name__ == "__main__":
    main()
