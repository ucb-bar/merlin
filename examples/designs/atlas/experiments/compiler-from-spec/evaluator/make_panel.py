"""Make a panel for ``merlin oot grade-images`` from a bundle of ``merlin design module-tests``.

Merlin lowers each module with the operations that the manifest of a compiler lists, and the arithmetic of the placed functions gives
the expected outputs. ``--without`` names modules to leave out, as patterns.
"""

import argparse
import json
import shutil
from fnmatch import fnmatchcase
from pathlib import Path

from merlin.compiler import pipeline
from merlin.contracts import load_design
from merlin.contracts.isa.realize import float_elements
from merlin.oot.grading.image_panel import create_panel
from merlin.oot.repository import forms, manifest

PLAN = {"schema": "merlin.plan", "placement": {"operations": True}}


def leave_out(bundle, patterns):
    """Remove the programs whose names match one of ``patterns`` from a copied bundle, and the record of how all were made."""
    contents, kept = json.loads((bundle / "bundle.json").read_text()), []
    for program in contents["programs"]:
        if any(fnmatchcase(program["name"], pattern) for pattern in patterns):
            shutil.rmtree(bundle / "programs" / program["name"])
        else:
            kept.append(program)
    contents |= {"programs": kept, "timing": {}, "workload": contents["workload"] | {"params": {}}}
    (bundle / "bundle.json").write_text(json.dumps(contents, indent=2))
    (bundle / "workload.toml").unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("design", "runner", "compiler", "modules", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--without", nargs="+", metavar="PATTERN", default=[])
    args = parser.parse_args()
    design, accepted = load_design(args.design), manifest.load(args.compiler)
    args.out.mkdir(parents=True)
    bundle, cases, layouts = Path(shutil.copytree(args.modules, args.out / "bundle")), [], {}
    if args.without:
        leave_out(bundle, args.without)
    for lowered in pipeline.lower(bundle, [design], PLAN, elements=float_elements(design),
                                  supports_region=lambda region: forms.supports_region(accepted, region)):
        interface = args.out / f"{lowered.name}.mlir"
        interface.write_text(lowered.text)
        cases.append((lowered.name, interface, bundle, lowered.name))
        layouts[lowered.name] = lowered.record["normalized"]["weight_layouts"]
        print(f"{lowered.name:32} device calls {lowered.placement['dispatches']}", flush=True)
    create_panel(args.design, args.runner, cases, args.out / "panel.json", placed_arithmetic=True, weight_layouts=layouts)


if __name__ == "__main__":
    main()
