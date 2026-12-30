"""Load the trusted design packages shipped with this checkout."""

from __future__ import annotations

import hashlib
import importlib
import importlib.abc
import importlib.util
import inspect
import json
import sys
from dataclasses import replace
from pathlib import Path
from threading import RLock

from .assembly import Assembly
from .hardware.components import System
from .io import load_design
from .model import VIEWS, Design


def _from_record(record, hashes):
    return Design(*(record[key] for key in VIEWS), hashes, record.get("config"), record.get("rtl"))


_DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"


def bundled(directory):
    """Only design packages shipped with this checkout may run as Python."""
    root = Path(directory).resolve()
    return root.name == "spec" and root.parent.parent == _DESIGNS and (root / "isa_encoding.py").is_file()


def bundled_designs():
    """Enumerate the names of checked-in specs, excluding directory aliases."""
    return tuple(p.parent.name for p in sorted(_DESIGNS.glob("*/spec")) if p.is_dir()
                 and not p.is_symlink() and not p.parent.is_symlink() and bundled(p))


def bundled_table(digest: str) -> Path | None:
    """Find immutable output words by content, including for detached snapshots."""
    from merlin.common.digest import is_sha256

    if not is_sha256(digest):
        raise ValueError("invalid table digest")
    for name in bundled_designs():
        root = _DESIGNS / name / "provenance"
        path = root / "tables" / (digest + ".gz")
        if not root.is_symlink() and not path.parent.is_symlink() and path.is_file() and not path.is_symlink():
            return path
    return None


class _Sources(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Import one design package from the exact bytes that were hashed."""

    def __init__(self, name, root, sources):
        self.name, self.root, self.sources = name, root, sources

    def find_spec(self, fullname, path=None, target=None):
        package, _, leaf = fullname.rpartition(".")
        if fullname == self.name:
            return importlib.util.spec_from_loader(fullname, self, origin=str(self.root),
                                                   is_package=True)
        if package == self.name and leaf + ".py" in self.sources:
            return importlib.util.spec_from_loader(fullname, self, origin=str(self.root / (leaf + ".py")))
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if module.__name__ == self.name:
            return
        file = module.__name__.rpartition(".")[2] + ".py"
        exec(compile(self.sources[file], str(self.root / file), "exec", dont_inherit=True), module.__dict__)


_design_import = RLock()


def _call_bundled(root, function, *, _ancestors=(), _components=None, **options):
    """Run one of a trusted design package's functions. Also returns the hashes of the sources that were read."""
    root = Path(root).resolve()
    paths = sorted(root.glob("*.py"))
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError(f"{root}: expected ordinary design source files")
    from .structure import check_structure

    sources = {path.name: path.read_bytes() for path in paths}
    check_structure(root, sources)
    name = f"_merlin_design_{root.parent.name}"
    if function != "systems":
        return _call_package(root, name, sources, function, options)

    from .structure import system_inputs

    ancestors = (*_ancestors, root.parent.name)
    parent, dependencies = system_inputs(root / "sys.py", sources["sys.py"], "isa.py" not in sources)
    upstream = {}
    if parent:
        if parent in ancestors:
            raise ValueError(f"cyclic system inheritance: {' -> '.join((*ancestors, parent))}")
        folder = _DESIGNS / parent / "spec"
        if folder.parent.is_symlink() or folder.is_symlink() or not (folder / "sys.py").is_file():
            raise ValueError(f"missing trusted parent system {parent}")
        profiles, hashes = _call_bundled(folder, "systems", _ancestors=ancestors, _components=_components)
        selected = [s for s in profiles if s.name == parent]
        if len(selected) != 1:
            raise ValueError(f"parent package must declare a profile named {parent}")
        options["parent"] = selected[0]
        upstream = {f"{parent}/{k}": v for k, v in hashes.items()}
    inputs = {}
    for dependency in dependencies:
        if dependency not in bundled_designs() or dependency in ancestors:
            raise ValueError(f"missing trusted component design {dependency}")
        folder = _DESIGNS / dependency / "spec"
        pair, hashes = _call_bundled(folder, "bound_design")
        design = _component(pair, hashes)
        if design.name != dependency:
            raise ValueError(f"{dependency}: component package and design identity disagree")
        inputs[dependency] = design
        upstream.update({f"{dependency}/{k}": v for k, v in hashes.items()})
        if _components is not None:
            _components.append(design)
    options["inputs"] = inputs
    result, hashes = _call_package(root, name, sources, function, options, _components)
    return result, {**upstream, **hashes}


def _call_package(root, name, sources, function, options, components=None):
    hashes = {key: hashlib.sha256(value).hexdigest() for key, value in sources.items()}
    finder = _Sources(name, root, sources)
    with _design_import:
        # Other grading threads can be iterating the current list between
        # finders. Removing its first item in place makes them skip a finder.
        sys.meta_path = [finder, *sys.meta_path]
        try:
            if function == "systems":
                declaration = importlib.import_module(".sys", name).systems
                args = (_component(Assembly(name).bound_design(), hashes),) if "isa.py" in sources else ()
                if args and components is not None:
                    components.append(args[0])
                if "parent" in options:
                    args = (options["parent"],)
                result = declaration(*args, **options["inputs"])
                if (not isinstance(result, tuple) or not result
                        or any(not isinstance(s, System) or not s.backends for s in result)
                        or len({s.name for s in result}) != len(result)):
                    raise ValueError("expected distinct systems with explicit backend ownership")
                if "parent" in options:
                    for system in result:
                        system.check_parent(options["parent"])
            else:
                declared = getattr(Assembly(name), function)
                if not set(options) <= set(inspect.signature(declared).parameters):
                    raise ValueError(f"{root.parent.name} declares no {', '.join(sorted(options))} selection")
                result = declared(**options)
        finally:
            sys.meta_path = [item for item in sys.meta_path if item is not finder]
            for key in [key for key in list(sys.modules) if key == name or key.startswith(name + ".")]:
                del sys.modules[key]
    return result, hashes


def load_systems(directory: Path, *, components: list[Design] | None = None) -> tuple[tuple[System, ...], dict[str, str]]:
    """Run only a checked-in system definition using the same isolated source loader."""
    root = directory.resolve()
    if (root.name != "spec" or root.parent.parent != _DESIGNS or directory.is_symlink()
            or not (root / "sys.py").is_file()):
        raise ValueError("select a trusted bundled spec containing sys.py")
    # Collect the exact definitions used by the trusted parent chain in this load.
    definitions: list[Design] = []
    systems, hashes = _call_bundled(root, "systems", _components=definitions)
    if components is not None:
        components.extend(definitions)
    return systems, hashes


def _load_bundled(root: str | Path, **options: object) -> Design:
    """Assemble a trusted design package into the validated record."""
    return _from_record(*_call_bundled(root, "build", **options))


def _component(pair: tuple[Design, dict], hashes: dict) -> Design:
    """Preserve the declaration order of equations from the same import as the component."""
    design, binding = pair
    source = json.dumps([design.sha256, hashes, binding], allow_nan=False, separators=(",", ":")).encode()
    return replace(design, source_hashes=hashes, component_source=source)


def component_binding(design: Design) -> dict | None:
    """Read data captured during assembly. Never locate an effect provider by design name."""
    if design.component_source is None:
        return None
    identity, hashes, binding = json.loads(design.component_source)
    if identity != design.sha256 or hashes != design.source_hashes or not isinstance(binding, dict):
        return None
    return binding


def load_target(directory):
    """The live software target of a bundled design: its ``merlin.contracts.programming.SoftwareTarget``."""
    if not bundled(directory):
        raise ValueError("only a bundled design has live objects; other descriptions are data")
    return _call_bundled(directory, "target")[0]


def load_for_generation(directory, *, profile=None):
    """Load a design. A profile selects a variant that a bundled design declares."""
    if profile is None:
        return load_design(directory)
    if not bundled(directory):
        raise ValueError("a profile requires a bundled design package")
    data = Path(profile).read_bytes()
    design = _load_bundled(directory, profile=json.loads(data))
    design.source_hashes["profile.json"] = hashlib.sha256(data).hexdigest()
    return design
