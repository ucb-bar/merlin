"""The verification package never imports the compiler it checks, and nothing imports torch."""

import ast
import subprocess
import sys
from pathlib import Path

import merlin.verification

PACKAGE = Path(merlin.verification.__file__).parent


def test_verification_does_not_import_the_compiler():
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert not any(n.startswith("merlin.compiler") for n in names), (path, names)


def test_handoff_checker_loads_without_even_transitive_compiler_imports():
    code = ("import sys, merlin.verification.handoffs; "
            "print([m for m in sys.modules if m == 'merlin.compiler' or m.startswith('merlin.compiler.')])")
    assert subprocess.check_output([sys.executable, "-c", code], text=True).strip() == "[]"


def test_frontend_and_verification_run_without_torch_or_model2mlir():
    code = ("import sys; import merlin.compiler.frontend, merlin.compiler.frontend.inspect, "
            "merlin.verification.numerical; print(sorted({'torch', 'm2m'} & set(sys.modules)))")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          check=True).stdout.strip() == "[]"
