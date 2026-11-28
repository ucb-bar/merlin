"""Admit, prepare, verify and inspect a small model2MLIR capture bundle.

    python examples/compilation/frontend_fixture.py [BUNDLE]

The default bundle is the int8 test fixture. The inspection is written under
``out/frontend/`` (ignored by git).
"""

import sys
from pathlib import Path

from merlin.api import inspect, load_bundle, prepare, verify

ROOT = Path(__file__).resolve().parents[2]
bundle = load_bundle(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "tests" / "fixtures" / "frontend" / "int8")

for program in prepare(bundle):
    census = program.census["prepared"]
    print(f"{program.name}: {census['ops']} ops, {census['integer_contractions']} integer contractions, "
          f"{program.rewrites['quantize_per_tensor']} quantize ops lowered, {len(program.warnings)} warnings")
report = verify(bundle)
print(f"independent numerical checks: {'passed' if report['ok'] else 'FAILED'}")
print(inspect(bundle, out=ROOT / "out" / "frontend" / bundle.workload / bundle.format) / "REPORT.md")
