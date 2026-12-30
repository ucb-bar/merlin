"""Static compiler bindings for a selected system. No candidate modules are imported."""

import os
from collections.abc import Mapping
from pathlib import Path

from merlin.contracts.hardware.components import System
from merlin.contracts.hardware.systems import compiler_plan
from merlin.contracts.views import Record

from .composition import Composition, base_digest, resolve


def bind(system: System, repositories: Mapping[str, Path]) -> Record:
    plan = compiler_plan(system)
    if not plan["roots"]:
        raise ValueError("system has no compute backends")
    if not repositories:
        return {"status": "planned", "required": sorted(plan["roots"])}
    if os.environ.get("MERLIN_COMPILER_PROFILE") == "native":
        raise ValueError("system binding requires explicit OOT manifests")
    if repositories.keys() != plan["roots"].keys():
        raise ValueError(f"expected exactly the compiler roots {sorted(plan['roots'])}")
    roots: Record = {}
    identities: dict[str, str] = {}
    for target, expected in plan["roots"].items():
        repo = repositories[target]
        if repo.is_symlink() or not repo.is_dir():
            raise ValueError(f"{target}: expected an ordinary repository directory")
        resolved = resolve(repo)
        if resolved.problems:
            raise ValueError(f"{target}: " + ", ".join(resolved.problems))
        part: Composition | None = resolved
        chain: list[str] = []
        while part:
            manifest = part.manifest
            if manifest.kind != "compiler" or manifest.input != resolved.manifest.input:
                raise ValueError(f"{target}: incompatible inherited compiler boundary")
            chain.append(manifest.target)
            digest = base_digest(part.root)
            if digest is None or identities.setdefault(manifest.target, digest) != digest:
                raise ValueError(f"{manifest.target}: inconsistent compiler contents")
            part = part.base
        if chain != expected:
            raise ValueError(f"{target}: expected extension chain {expected}, got {chain}")
        roots[target] = {"chain": chain, "owners": resolved.owners, "input": resolved.manifest.input,
                         "output": resolved.manifest.output, "levels": resolved.levels}
    return {"status": "manifests_checked", "roots": roots, "tree_sha256": identities,
            "unverified": ["hardware_compatibility", "handoffs", "linking", "execution"]}
