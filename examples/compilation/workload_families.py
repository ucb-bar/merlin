"""Write the sampling profile and a compact test for every observed template geometry.

    python examples/compilation/workload_families.py SPEC BUNDLE DESTINATION

BUNDLE is a model2MLIR capture named by a workload in SPEC/app.py.
The destination must be new. Inspect family-profile.json for source occurrences
and the families/ subdirectories for standalone generic-form MLIR programs.
"""

import argparse
from pathlib import Path

from merlin.common.digest import write_pretty_json
from merlin.contracts import load_design
from merlin.oot.grading.families import workload_witnesses
from merlin.testgen.workload.families import workload_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    profile = workload_profile(load_design(args.spec), [args.bundle])
    args.destination.mkdir(parents=True, exist_ok=False)
    write_pretty_json(args.destination / "family-profile.json", profile)
    for folder, evidence in workload_witnesses(profile, args.destination / "families"):
        print(f"{folder.relative_to(args.destination)}  pattern={evidence['pattern']}  occurrences={evidence['observed_count']}")


if __name__ == "__main__":
    main()
