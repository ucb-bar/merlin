"""Make a panel for ``merlin oot grade-images`` from a bundle of ``merlin design module-tests``.

Merlin lowers each module with the operations that the manifest of a compiler lists. The expected outputs are those of PyTorch. NVDLA
rounds a little differently, so an image is compared with the arithmetic of its placed functions, and only the program around the images
with PyTorch. Modules without a device call are left out.
"""

import argparse
import shutil
from pathlib import Path

from merlin.compiler import pipeline
from merlin.contracts import load_design
from merlin.oot.grading.image_panel import create_panel
from merlin.oot.repository import forms, manifest

PLAN = {"schema": "merlin.plan", "placement": {"operations": True}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("design", "runner", "compiler", "modules", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    design, accepted = load_design(args.design), manifest.load(args.compiler)
    args.out.mkdir(parents=True)
    bundle, cases, layouts = Path(shutil.copytree(args.modules, args.out / "bundle")), [], {}
    for lowered in pipeline.lower(bundle, [design], PLAN, supports_region=lambda region: forms.supports_region(accepted, region)):
        calls = lowered.placement["dispatches"]
        print(f"{lowered.name:32} device calls {calls or '0, left out'}", flush=True)
        if calls:
            interface = args.out / f"{lowered.name}.mlir"
            interface.write_text(lowered.text)
            cases.append((lowered.name, interface, bundle, lowered.name))
            layouts[lowered.name] = lowered.record["normalized"]["weight_layouts"]
    create_panel(args.design, args.runner, cases, args.out / "panel.json", weight_layouts=layouts)


if __name__ == "__main__":
    main()
