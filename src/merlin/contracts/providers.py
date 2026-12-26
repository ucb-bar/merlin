"""Trusted, optional services of a bundled accelerator specification.

A snapshot can identify a bundled contract. It can never supply a Python path,
a callable name, or module bytes. Separate service hashes keep public ISA and
numerical identities stable when an evaluator changes.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache

from .authored import _DESIGNS, _call_package, bundled


def designs():
    return tuple(p.parent.name for p in sorted(_DESIGNS.glob("*/spec")) if p.is_dir()
                 and not p.is_symlink() and not p.parent.is_symlink() and bundled(p))


def _package(root, service):
    return (root.parent if service == "references" else root) / service


def _sources(name, service):
    if service not in ("publication", "references", "tiles"):
        raise ValueError("unknown design service")
    if not isinstance(name, str) or not name.isidentifier():
        return ()
    root = _DESIGNS / name / "spec"
    package = _package(root, service)
    if not package.exists():
        return ()
    if not bundled(root) or any(p.is_symlink() for p in (root.parent, root, package)):
        raise ValueError("design services must be ordinary bundled packages")
    files = sorted(package.glob("*.py"))
    if not (package / "__init__.py").is_file() or any(f.is_symlink() or not f.is_file() for f in files):
        raise ValueError("incomplete or indirect provider sources")
    return tuple((f.name, f.read_bytes()) for f in files)


def identity(name, service):
    sources = _sources(name, service)
    if sources:
        return _digest(sources)


@lru_cache(maxsize=64)
def _digest(sources):
    return hashlib.sha256(b"".join(path.encode() + b"\0" + hashlib.sha256(data).digest()
                                   for path, data in sources)).hexdigest()


@lru_cache(maxsize=32)
def _load(name, service, sources, function="provide"):
    root = _package(_DESIGNS / name / "spec", service)
    return _call_package(root, f"_merlin_{service}_{name}", dict(sources), function, {})[0]


def provider(name, service, *, expected=None):
    sources = _sources(name, service)
    if expected is not None and (not sources or _digest(sources) != expected):
        raise ValueError(f"changed {service} provider for the recorded design")
    return _load(name, service, sources) if sources else None


def require(name, service, capability):
    value = getattr(provider(name, service), capability, None)
    if value is None:
        raise ValueError(f"design {name!r} does not declare {service}.{capability}")
    return value


def corpus_builder(name):
    sources = _sources(name, "references")
    if not sources:
        raise ValueError(f"no corpus builder for {name!r}")
    return _load(name, "references", sources, "builder")


def study(file):
    """Resolve an archived study by dataset, without target selection by convention."""
    if not all(part.isidentifier() for part in file.split("-")):
        raise ValueError("invalid study identifier")

    paths = [_DESIGNS / name / "provenance" / (file + ".json") for name in designs()]
    found = [p for p in paths if p.is_file() and not p.is_symlink() and not p.parent.is_symlink()]
    if len(found) != 1:
        raise ValueError(f"expected exactly one bundled {file!r} dataset")
    return json.loads(found[0].read_bytes()) | {"target": found[0].parents[1].name}
