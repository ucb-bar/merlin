"""Execute the checked-in recurrent capture with a compatible OOT and a fresh initial state."""

import argparse
from pathlib import Path

import numpy as np

from merlin.api import run_oot_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="OOT compiler accepting the capture's int8 contractions")
    parser.add_argument("--out", required=True, type=Path, help="new directory for the linked ELF and outputs")
    parser.add_argument("--engine", help="engine name from the design's simulator declarations")
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "frontend" / "session-int8"
    state = np.full((2, 8), 1.75, dtype=np.float32)
    (output,) = run_oot_session(
        args.repo, bundle, args.out, inputs={("step", 1): state}, repeats={"step": 2}, engine=args.engine
    )
    print(output)
    print(args.out / "session.json")


if __name__ == "__main__":
    main()
