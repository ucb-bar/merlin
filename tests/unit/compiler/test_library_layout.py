"""Rules for the library (``lib/``) and the scheduling core, checked over the source tree."""

import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / "lib"
CORE = [ROOT / "src/merlin/compiler" / d for d in ("schedule", "dialects", "ir")] + [ROOT / "src/merlin/contracts"]
LIBRARY_PACKAGES = ("merlin.compiler.global_opt", "merlin.compiler.target")
#: Workloads of the release studies; behavior may not depend on them.
WORKLOADS = ("resnet", "llama", "smolvla", "bert", "mobilenet", "vit")
#: Hardware quantities that must come from a design or RTL facts, never a literal.
ASSUMED = re.compile(r"^\s*(DIM|MESH\w*|\w*SCRATCHPAD\w*|\w*SPAD\w*|\w*ACC(?:UMULATOR)?_ROWS|VLEN|LMUL|WARP\w*)\s*=\s*\d+",
                     re.I | re.M)


def python_files(*roots):
    return sorted(p for r in roots for p in r.rglob("*.py") if "__pycache__" not in p.parts)


def forbidden_names():
    designs = [p.name for p in (ROOT / "examples" / "designs").iterdir() if (p / "spec").is_dir()]
    names = {n for d in designs for n in (d, *d.split("_"))} | set(WORKLOADS)
    return re.compile(r"\b(" + "|".join(sorted(names, key=len, reverse=True)) + r")\b", re.I)


def imported_modules(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            yield node.module
        elif isinstance(node, ast.Import):
            yield from (a.name for a in node.names)


def test_core_does_not_import_the_library():
    found = [(p.relative_to(ROOT).as_posix(), m) for p in python_files(*CORE) if p.name != "cli.py"
             for m in imported_modules(p) if m.startswith(LIBRARY_PACKAGES)]
    assert not found, f"core modules reach the library directly: {found}"


def test_library_and_core_name_no_design_or_workload():
    pattern = forbidden_names()
    found = [(p.relative_to(ROOT).as_posix(), m.group(0)) for p in python_files(LIB, *CORE[:3])
             for m in pattern.finditer(p.read_text())]
    assert not found, f"design or workload names in target-agnostic code: {found[:20]}"


def test_library_assumes_no_hardware_constant():
    found = [(p.relative_to(ROOT).as_posix(), m.group(0).strip()) for p in python_files(LIB, *CORE[:3])
             for m in ASSUMED.finditer(p.read_text())]
    assert not found, f"hardware quantities assigned as literals: {found}"


def test_migrated_files_record_their_donor():
    doc = json.loads((ROOT / "docs" / "library-sources.json").read_text())
    for record in doc["files"]:
        path = ROOT / record["path"]
        assert path.is_file(), record["path"]
        header = f"# Migrated from {record['donor']}: {record['donor_path']}"
        assert path.read_text().splitlines()[0] == header, record["path"]
        assert re.fullmatch("[0-9a-f]{64}", record["donor_sha256"])
    for record in doc["tests"]:
        assert (ROOT / record["path"]).read_text().startswith(f"# Migrated from {record['donor']}: "), record["path"]
