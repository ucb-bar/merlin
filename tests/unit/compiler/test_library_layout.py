"""Rules for the library (``lib/``) and the scheduling core, checked over the source tree."""

import ast
import json
from pathlib import Path
import subprocess
import sys
from itertools import groupby

from merlin.common.digest import is_sha256

ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / "lib"
CORE = [ROOT / "src/merlin/compiler" / d for d in ("schedule", "dialects", "ir", "normalize", "discovery", "placement", "semantic")] + [ROOT / "src/merlin/contracts"]
LIBRARY_PACKAGES = ("merlin.compiler.global_opt", "merlin.compiler.target")
#: Load-time imports of shared library roster members that are not on the roster, each with the
#: reason; the list may only shrink.
OUTSIDE_ROSTER = {
    ("merlin.compiler.schedule", "merlin.compiler.schedule.derive"):
        "the scheduling core package re-exports the design-to-Machine derivation, which no roster member uses",
    ("merlin.compiler.lower.source.dense", "merlin.compiler.lower.host.borrowed_buffer_calls"):
        "migrated with dense source lowering; its import closure has not been reviewed for the roster",
}
#: Imports in source lowering whose modules are not migrated, each with the reason; the list may only
#: shrink.
UNMIGRATED_SOURCE_IMPORTS = {
    ("dense", "merlin.runtime.backends.baremetal.host_provider"):
        "type of the prepare/build provider callbacks; the provider link transaction is not migrated",
    ("dense", "merlin.compiler.checks.host.packing"):
        "convolution packing-storage effects; only an explicit packing_allocation_effects selection loads it",
}
#: Workloads of the release studies; behavior may not depend on them.
WORKLOADS = ("resnet", "llama", "smolvla", "bert", "mobilenet", "vit")
#: Products and vendor interfaces the hardware-class prompts must describe generically.
PRODUCTS = ("nvdla", "tpu", "cuda", "rocm", "hip", "opencl", "amx", "sme", "radiance", "saturn", "muon")
#: Hardware quantities that must come from a design or RTL facts, never a literal.
def _hardware_quantity(name):
    name = name.upper()
    return (name in {"DIM", "VLEN", "LMUL"} or name.startswith(("MESH", "WARP"))
            or "SCRATCHPAD" in name or "SPAD" in name or name.endswith(("ACC_ROWS", "ACCUMULATOR_ROWS")))


def _named_words(text, names):
    for word, group in groupby(text.casefold(), lambda ch: ch.isalnum() or ch == "_"):
        token = "".join(group)
        if word and token in names:
            yield token
    # A hyphenated design name is a sequence of adjacent word tokens.
    for name in names:
        if "-" in name and name in text.casefold():
            fragments = text.casefold().split(name)
            if any((not left or not (left[-1].isalnum() or left[-1] == "_"))
                   and (not right or not (right[0].isalnum() or right[0] == "_"))
                   for left, right in zip(fragments, fragments[1:])):
                yield name


def python_files(*roots):
    return sorted(p for r in roots for p in r.rglob("*.py") if "__pycache__" not in p.parts)


def forbidden_names():
    designs = [p.name for p in (ROOT / "examples" / "designs").iterdir() if (p / "spec").is_dir()]
    names = {n for d in designs for n in (d, *d.split("_"))} | set(WORKLOADS)
    return {name.casefold() for name in names}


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


def test_dispatch_discovery_runs_with_agent_library_unavailable():
    program = """
import sys
from pathlib import Path

class BlockLibrary:
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith(("merlin.compiler.global_opt", "merlin.compiler.target")):
            raise AssertionError(fullname)

sys.meta_path.insert(0, BlockLibrary())
from merlin.compiler.discovery import discover
from merlin.contracts import load_design
from merlin.testgen import generate_matmul

design = load_design(Path(sys.argv[1]))
assert discover(design, generate_matmul(design, "partial_tiles")["program"])["regions"]
"""
    subprocess.run([sys.executable, "-c", program, ROOT / "examples/designs/gemmini/spec"], check=True)


def load_time_imports(module):
    """The Merlin modules ``module`` imports as it loads (not function bodies or TYPE_CHECKING blocks).

    ``from package import name`` counts as importing ``package.name`` when that is a module.
    """
    import importlib.util

    spec = importlib.util.find_spec(module)
    package = module if spec.submodule_search_locations else module.rpartition(".")[0]

    def is_module(name):
        try:
            return importlib.util.find_spec(name) is not None
        except ModuleNotFoundError:
            return False

    def body(nodes):
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
                yield from body(node.orelse)
            elif isinstance(node, ast.Import):
                yield from (a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parent = package.rsplit(".", node.level - 1)[0] if node.level > 1 else package
                    base = parent + ("." + base if base else "")
                submodules = [f"{base}.{a.name}" for a in node.names
                              if base.startswith("merlin") and is_module(f"{base}.{a.name}")]
                yield from submodules or [base]
            else:
                yield from body(ast.iter_child_nodes(node))

    return {m for m in body(ast.parse(Path(spec.origin).read_text()).body) if m.split(".")[0] == "merlin"}


def test_library_roster_is_closed_under_load_time_imports():
    from merlin.compiler.target.common.library_sources import library_modules

    roster = set(library_modules())
    found = {(member, m) for member in roster for m in load_time_imports(member) if m not in roster}
    allowed = set(OUTSIDE_ROSTER)
    assert found <= allowed, f"roster members load modules off the roster: {sorted(found - allowed)}"
    assert allowed <= found, f"no longer outside the roster, remove: {sorted(allowed - found)}"


def test_source_lowering_imports_only_existing_modules():
    import importlib.util

    def exists(name):
        try:
            return importlib.util.find_spec(name) is not None
        except ModuleNotFoundError:
            return False

    found = {(p.stem, m) for p in python_files(ROOT / "src/merlin/compiler/lower/source")
             for m in imported_modules(p) if m.startswith("merlin.") and not exists(m)}
    allowed = set(UNMIGRATED_SOURCE_IMPORTS)
    assert found <= allowed, f"source lowering imports missing modules: {sorted(found - allowed)}"
    assert allowed <= found, f"now migrated, remove: {sorted(allowed - found)}"


def test_library_and_core_name_no_design_or_workload():
    names = forbidden_names()
    found = [(p.relative_to(ROOT).as_posix(), word) for p in python_files(LIB, *CORE[:-1])
             for word in _named_words(p.read_text(), names)]
    assert not found, f"design or workload names in target-agnostic code: {found[:20]}"


def test_library_assumes_no_hardware_constant():
    found = []
    for path in python_files(LIB, *CORE[:-1]):
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Constant)
                    and type(node.value.value) is int):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                found.extend((path.relative_to(ROOT).as_posix(), target.id) for target in targets
                             if isinstance(target, ast.Name) and _hardware_quantity(target.id))
    assert not found, f"hardware quantities assigned as literals: {found}"


def test_migrated_files_record_their_donor():
    doc = json.loads((ROOT / "docs" / "library-sources.json").read_text())
    for record in doc["files"]:
        path = ROOT / record["path"]
        assert path.is_file(), record["path"]
        header = f"# Migrated from {record['donor']}: {record['donor_path']}"
        assert path.read_text().splitlines()[0] == header, record["path"]
        assert is_sha256(record["donor_sha256"])
    for record in doc["tests"]:
        assert (ROOT / record["path"]).read_text().startswith(f"# Migrated from {record['donor']}: "), record["path"]


def test_prompts_name_no_design_workload_or_product():
    names = forbidden_names() | set(PRODUCTS)
    found = [(p.relative_to(ROOT).as_posix(), word) for p in sorted((LIB / "prompts").rglob("*.md"))
             for word in _named_words(p.read_text(), names)]
    assert not found, f"named designs, workloads or products in prompts: {found[:20]}"


def test_each_architecture_class_states_the_traits_it_requires():
    from merlin.contracts.traits import TRAITS
    from merlin.oot.repository.hooks import family_requirements

    declared = family_requirements()

    for package in sorted(p for p in (LIB / "transformations" / "target").iterdir() if (p / "__init__.py").is_file()):
        if package.name == "common":
            continue
        requirements = declared.get(package.name)
        assert requirements, f"{package.name} does not state the traits it requires"
        assert set(requirements) <= TRAITS, requirements
