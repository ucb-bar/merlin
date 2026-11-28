"""Admit, prepare, verify and inspect a small model2MLIR capture bundle.

    python examples/compilation/frontend_fixture.py [BUNDLE]

The default bundle is the int8 test fixture. The inspection is written under
``out/frontend/`` (ignored by git).
"""

import sys
from pathlib import Path

from merlin.compiler.frontend import open_bundle, prepare
from merlin.compiler.frontend.inspect import inspect_bundle
from merlin.verification.numerical import verify_program

ROOT = Path(__file__).resolve().parents[2]
bundle_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "tests" / "fixtures" / "frontend" / "int8"

bundle = open_bundle(bundle_path)
for program in prepare(bundle):
    census = program.census["prepared"]
    print(f"{program.name}: {census['ops']} ops, {census['integer_contractions']} integer contractions, "
          f"{program.rewrites['quantize_per_tensor']} quantize ops lowered, "
          f"{len(program.warnings)} warnings")
    report = verify_program(bundle.path, program.name, program.received_text, program.prepared_text)
    print(f"  independent numerical check: {'passed' if report['ok'] else 'FAILED'}")
print(inspect_bundle(bundle_path, out=ROOT / "out" / "frontend" / bundle.workload / bundle.format) / "REPORT.md")
