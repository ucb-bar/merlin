"""Composition: an SoC repository that inherits a base repository and adds its own units.

An extension (``"extends"`` in ``merlin-oot.json``) vendors its base at
``base/<target>-mlir/``, pinned by ``commit`` and ``tree_sha256``, and declares the
hardware ``units`` it adds and the ``operations`` it claims on them::

    saturn-gemmini-mlir/              the SoC compiler: RVV cores + a Gemmini matrix unit
      merlin-oot.json                 extends rvv; units: gemmini; operations: claims int8 matmul
      base/rvv-mlir/                  the base compiler, untouched, pinned
      dialect/tile/  conversion/...   only what the extension adds
      global-opt/

Ownership is resolved here, in Merlin, not by the repositories themselves:

- ``add``: a new operation on one of the extension's units (its name may not exist in the base);
- ``replace``: the extension takes over a base operation (``replaces``);
- ``alternative``: the extension offers a second implementation (``alongside``);
- ``disable``: the base operation is removed (``disables``, with a ``reason``).

Every operation ends with exactly one owner (two for an alternative), and every
base operation the extension does not claim stays with the base.

Compiling runs the extension's conversions down to its last level (claiming its
operations), then the base's whole chain on what is left, then the extension's
last conversion to LLVM. A base may itself extend another base.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from merlin.oot.repository.manifest import DEVICE_IMAGE, Conversion, Manifest, ManifestError, load
from merlin.oot.repository.provenance import digest


@dataclass(frozen=True)
class Step:
    """One conversion to run, and the repository whose code runs it."""

    root: Path
    target: str
    conversion: Conversion


@dataclass
class Composition:
    root: Path
    manifest: Manifest
    base: Composition | None = None
    owners: dict[str, list[str]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @property
    def levels(self) -> list[str]:
        """Stage levels, in the order the compile record must list them."""
        if self.base is None:
            return self.manifest.chain[1:]
        return [*(d.level for d in self.manifest.dialects), *self.base.levels]

    @property
    def dialects(self) -> dict[str, str]:
        """Dialect name per level, across the whole composition."""
        names = dict(self.base.dialects) if self.base else {}
        names.update({d.level: d.name for d in self.manifest.dialects})
        return names

    @property
    def steps(self) -> list[Step]:
        own = [Step(self.root, self.manifest.target, c) for c in self.manifest.conversions]
        if self.base is None:
            return own
        return own[:-1] + self.base.steps + own[-1:]

    @property
    def chain_text(self) -> str:
        return " -> ".join(["input", *self.levels])


def resolve(repo: Path, *, _seen: frozenset[Path] = frozenset()) -> Composition:
    """Load ``repo`` and its bases, check the pins, and resolve who owns every operation."""
    repo = repo.resolve()
    manifest = load(repo)
    comp = Composition(repo, manifest)
    own_names = [o.name for o in manifest.operations]
    if manifest.extends is None:
        for op in manifest.operations:
            if op.action != "add":
                comp.problems.append(f"operation {op.name}: a {op.action} needs a base to act on (no extends)")
            comp.owners[op.name] = [manifest.target]
        _units(comp)
        return comp
    ext = manifest.extends
    base_root = (repo / ext.path).resolve()
    if repo in base_root.parents and base_root.is_dir() and base_root not in _seen:
        try:
            comp.base = resolve(base_root, _seen=_seen | {repo})
        except ManifestError as exc:
            comp.problems.append(f"base {ext.path}: {exc}")
    else:
        comp.problems.append(f"extends.path {ext.path} must be a directory inside the repository")
    if comp.base is None:
        return comp
    base = comp.base
    if base.manifest.output == DEVICE_IMAGE:
        comp.problems.append("an extension cannot use a standalone device-image compiler as its base")
    comp.problems += [f"base {ext.target}: {p}" for p in base.problems]
    if base.manifest.target != ext.target:
        comp.problems.append(f"extends.target is {ext.target!r} but the base declares {base.manifest.target!r}")
    if base.manifest.kind != "compiler":
        comp.problems.append("a compiler can extend only a compiler repository")
    _pin(comp, base_root)
    clash = {d.level for d in manifest.dialects} & set(base.levels)
    if clash:
        comp.problems.append(f"dialect levels {sorted(clash)} are already used by the base; name them apart")
    comp.owners = {name: list(owner) for name, owner in base.owners.items()}
    for op in manifest.operations:
        if op.action == "add":
            if op.name in comp.owners:
                comp.problems.append(f"operation {op.name} already exists in the base: use replace or alternative")
            comp.owners[op.name] = [manifest.target]
        elif op.target not in base.owners:
            comp.problems.append(f"operation {op.name}: {op.action} names {op.target!r}, which the base does not have")
        elif op.action == "replace":
            comp.owners[op.target] = [manifest.target]
        elif op.action == "alternative":
            comp.owners[op.name] = [manifest.target]
            comp.owners[op.target] = [*comp.owners[op.target], manifest.target]
        elif op.action == "disable":
            del comp.owners[op.target]
    if len(set(own_names)) != len(own_names):
        comp.problems.append("operation names must be unique")
    _units(comp)
    return comp


def _units(comp: Composition) -> None:
    units = set(comp.manifest.units)
    for op in comp.manifest.operations:
        if op.unit and op.unit not in units:
            comp.problems.append(
                f"operation {op.name} runs on unit {op.unit!r}, which this repository does not declare"
            )


def _pin(comp: Composition, base_root: Path) -> None:
    """The base must be exactly what the manifest pinned: its commit and its content."""
    ext = comp.manifest.extends
    if not ext.commit:
        comp.problems.append("extends.commit is missing: pin the base's commit")
    else:
        actual = _commit(base_root)
        if actual is None:
            comp.problems.append(f"{ext.path} has no git checkout or SOURCE.json to verify its commit")
        elif actual != ext.commit:
            comp.problems.append(f"{ext.path} is at {actual[:12]}, but extends.commit pins {ext.commit[:12]}")
    if not ext.tree_sha256:
        comp.problems.append("extends.tree_sha256 is missing: pin the base's content")
    elif base_digest(base_root) != ext.tree_sha256:
        comp.problems.append(
            f"{ext.path} was modified since it was pinned (tree_sha256 differs); change the extension, not the base"
        )


def base_digest(base_root: Path) -> str | None:
    """The content of a vendored base, without build output or version-control data."""
    return digest(base_root, exclude=("build", "out", ".git", "__pycache__", "SOURCE.json"))


def _commit(base_root: Path) -> str | None:
    if (base_root / ".git").exists():
        proc = subprocess.run(["git", "-C", str(base_root), "rev-parse", "HEAD"], capture_output=True, text=True)
        return proc.stdout.strip() if proc.returncode == 0 else None
    source = base_root / "SOURCE.json"
    if source.is_file():
        import json

        return json.loads(source.read_text()).get("commit")
    return None


__all__ = ["Composition", "Step", "base_digest", "resolve"]
