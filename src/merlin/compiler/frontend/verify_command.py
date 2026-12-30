"""``merlin verify BUNDLE [--native]``: prepare a bundle and run the independent numerical checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _run(args: argparse.Namespace) -> int:
    from merlin.api import verify

    report = verify(args.bundle, min_cosine=args.min_cosine, max_rel_l2=args.max_rel_l2, native=args.native,
                    workdir=args.workdir, require_unanchored=args.require_unanchored)
    for name, program in report["programs"].items():
        line = {"program": name, "ok": program["ok"], "rewrite": program["rewrite"]["ok"],
                "capture": [row["ok"] for row in program["capture"]],
                "anchored": program.get("anchored", {}).get("ok")}
        if "native" in program:
            line["native"] = {"ok": program["native"]["ok"], "execution_s": program["native"]["execution_s"]}
        if "unanchored_ok" in program:
            line["unanchored"] = program["unanchored_ok"]
        print(json.dumps(line))
    for row in report["session"]:
        print(json.dumps({"binding": [row["from"], row["to"]], "ok": row["ok"]}))
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return 0 if report["ok"] else 1


def configure(parser: argparse.ArgumentParser) -> None:
    parser.description = __doc__
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--min-cosine", type=float, default=0.9999)
    parser.add_argument("--max-rel-l2", type=float, default=1e-3)
    parser.add_argument("--json", type=Path, help="write the full report here")
    parser.add_argument("--native", action="store_true",
                        help="also compile for the host CPU with upstream MLIR/LLVM, run, time and check")
    parser.add_argument("--require-unanchored", action="store_true",
                        help="also require the complete outputs produced without quantization anchors to agree")
    parser.add_argument("--workdir", type=Path,
                        help="native build directory (default out/models/<workload>/<format>/native)")
    parser.set_defaults(func=_run)
