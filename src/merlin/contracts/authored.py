"""Load the trusted design packages shipped with this checkout."""

from __future__ import annotations

import hashlib
import importlib.abc
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from threading import RLock

from .assembly import Assembly
from .io import load_design
from .model import VIEWS, Design


def _from_record(record, hashes):
    return Design(*(record[key] for key in VIEWS), hashes, record.get("config"))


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


def _call_bundled(root, function, **options):
    """Run one of a trusted design package's functions. Also returns the hashes of the sources that were read."""
    root = Path(root).resolve()
    paths = sorted(root.glob("*.py"))
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError(f"{root}: expected ordinary design source files")
    from .structure import check_structure

    sources = {path.name: path.read_bytes() for path in paths}
    check_structure(root, sources)
    name = f"_merlin_design_{root.parent.name}"
    return _call_package(root, name, sources, function, options)


def _call_package(root, name, sources, function, options):
    finder = _Sources(name, root, sources)
    with _design_import:
        # Other grading threads can be iterating the current list between
        # finders. Removing its first item in place makes them skip a finder.
        sys.meta_path = [finder, *sys.meta_path]
        try:
            declared = getattr(Assembly(name), function)
            if not set(options) <= set(inspect.signature(declared).parameters):
                raise ValueError(f"{root.parent.name} declares no {', '.join(sorted(options))} selection")
            result = declared(**options)
        finally:
            sys.meta_path = [item for item in sys.meta_path if item is not finder]
            for key in [key for key in list(sys.modules) if key == name or key.startswith(name + ".")]:
                del sys.modules[key]
    return result, {key: hashlib.sha256(value).hexdigest() for key, value in sources.items()}


def _load_bundled(root, **options):
    """Assemble a trusted design package into the validated record."""
    return _from_record(*_call_bundled(root, "build", **options))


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
