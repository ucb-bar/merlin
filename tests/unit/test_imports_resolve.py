"""Every module under ``src/merlin`` imports, and every ``merlin`` import statement resolves.

Imports inside functions and under ``TYPE_CHECKING`` count: a module that names a missing module
there still loads, and fails only when that path runs. The statements of the examples and the
tests are checked too; those files are not imported.
"""

import ast
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
#: Modules that cannot be imported in place, each with the reason. Their import statements are still checked.
NOT_IMPORTABLE = {
    "merlin.testgen.capsules.capsule_replay":
        "copied into a generated repository, where it reads the index.json written beside it",
}


def modules():
    """``(dotted name, path, package it resolves relative imports against)`` for every source file."""
    for directory, children, files in os.walk(SRC / "merlin", followlinks=True):  # the library is linked in
        children[:] = sorted(c for c in children if c != "__pycache__")
        for file in sorted(files):
            if file.endswith(".py"):
                path = Path(directory) / file
                parts = path.relative_to(SRC).with_suffix("").parts
                package = ".".join(parts[:-1])
                yield (package if file == "__init__.py" else ".".join(parts)), path, package


def _missing(name, member=None):
    """Why ``name`` (or ``member`` of it) does not resolve, or None. An absent optional package is not a reason."""
    try:
        module = importlib.import_module(name)
        if member is not None and member != "*" and not hasattr(module, member):
            importlib.import_module(f"{name}.{member}")
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "merlin":
            return None
        return f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 -- any other failure to load is reported with its cause
        return f"{type(exc).__name__}: {exc}"
    return None


def statements(path, package=None):
    """Each ``merlin`` import statement of ``path`` that does not resolve; relative ones need ``package``."""
    where = path.relative_to(ROOT).as_posix()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            target = node.module or ""
            if node.level:
                if package is None:
                    continue
                base = package.split(".")
                target = ".".join(base[:len(base) - node.level + 1] + ([target] if target else []))
            names = [(target, alias.name) for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [(alias.name, None) for alias in node.names]
        else:
            continue
        for target, member in names:
            if target.split(".")[0] == "merlin" and (why := _missing(target, member)):
                statement = f"from {target} import {member}" if member else f"import {target}"
                yield f"{where}:{node.lineno}: {statement}: {why}"


def unresolved():
    found = []
    for name, path, package in modules():
        if path.name != "__main__.py" and name not in NOT_IMPORTABLE and (why := _missing(name)):
            found.append(f"{path.relative_to(ROOT).as_posix()}: import {name}: {why}")
        found.extend(statements(path, package))
    for folder in ("examples", "tests"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            found.extend(statements(path))
    return found


def test_every_module_imports_and_every_merlin_import_resolves():
    # A fresh interpreter: importing every module must not change what the other tests see.
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (str(SRC), os.environ.get("PYTHONPATH")))))
    done = subprocess.run([sys.executable, __file__], capture_output=True, text=True, env=environment)
    assert done.returncode == 0, done.stderr[-4000:]
    found = json.loads(done.stdout.splitlines()[-1])
    assert not found, "imports that do not resolve:\n" + "\n".join(found)


if __name__ == "__main__":
    print(json.dumps(unresolved()))
