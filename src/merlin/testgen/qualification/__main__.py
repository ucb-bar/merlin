"""Run a pre-OOT check on each independent program of an admitted capture."""

import argparse

from merlin.contracts import load_design
from merlin.testgen.qualification.panel import qualify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    parser.add_argument("bundle")
    parser.add_argument("--out", required=True)
    parser.add_argument("--covers", type=int, default=0, help="checked alternatives per exact program")
    parser.add_argument("--compiler", help="check declared OOT plans and allowed dispatch forms")
    parser.add_argument("--against", action="append", default=[], help="check for repeated arguments from this split")
    parser.add_argument("--element", action="append", default=[], help="additional admitted MLIR element type")
    parser.add_argument("--tolerance", type=float, default=0, help="relative L2 bound, default exact output words")
    parser.add_argument("--require-dispatch", action="store_true",
                        help="reject programs with no checked device dispatch")
    args = parser.parse_args()
    r = qualify(load_design(args.spec), args.bundle, args.out, against=args.against,
                elements=args.element, tolerance=args.tolerance, repository=args.compiler, covers=args.covers)
    print(f"{r['checked']}/{r['programs']} checked, {r['checked_with_dispatch']} checked with dispatch, "
          f"{len(r['repeated_arguments'])} repeated argument sets")
    return int(r["checked"] != r["programs"] or bool(r["repeated_arguments"])
               or (args.require_dispatch and bool(r["without_checked_dispatch"] or r.get("unplaced_requests"))))


if __name__ == "__main__":
    raise SystemExit(main())
