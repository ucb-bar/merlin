"""Inspect the library's transformations, select optimization guidance and normalize programs.

Each optimization guide in ``lib/prompts`` starts with a frontmatter
block whose values are JSON::

    ---
    id: compute/systolic
    title: Systolic arrays
    requires: ["systolic"]
    any: []
    facts: ["Machine.array_edge"]
    sources: []
    ---

A prompt applies to a design when the design has every ``requires`` trait and, when ``any``
is non-empty, at least one of its ``any`` traits. Traits come from
:func:`merlin.contracts.hardware.traits.derive`; no prompt is selected by design name.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from merlin.contracts.hardware.traits import TRAITS, Traits

FIELDS = ("id", "title", "requires", "any", "facts", "sources")


@dataclass(frozen=True)
class Prompt:
    id: str
    title: str
    requires: tuple[str, ...]
    any: tuple[str, ...]
    facts: tuple[str, ...]
    sources: tuple[str, ...]
    body: str
    path: Path

    def applies(self, traits: Traits) -> bool:
        return set(self.requires) <= traits.present and (not self.any or bool(set(self.any) & traits.present))

    def reason(self, traits: Traits) -> str:
        if not self.applies(traits):
            missing = sorted(set(self.requires) - traits.present)
            return f"missing {missing}" if missing else f"none of {list(self.any)}"
        parts = [f"requires {list(self.requires)}"] if self.requires else []
        if self.any:
            parts.append(f"has {sorted(set(self.any) & traits.present)} of {list(self.any)}")
        return "; ".join(parts) or "applies to every design"


def parse(path: Path, root: Path) -> Prompt:
    """Read one prompt file; malformed frontmatter or an unknown trait is an error."""
    text = path.read_text()
    lines = text.splitlines()
    if not lines or lines[0] != "---" or "---" not in lines[1:]:
        raise ValueError(f"{path}: missing frontmatter")
    end = lines.index("---", 1)
    meta = {}
    for line in lines[1:end]:
        key, sep, value = line.partition(":")
        if not sep or key not in FIELDS or key in meta:
            raise ValueError(f"{path}: frontmatter line {line!r}")
        meta[key] = value.strip() if key in ("id", "title") else json.loads(value)
    if set(meta) != set(FIELDS):
        raise ValueError(f"{path}: frontmatter needs {list(FIELDS)}, has {sorted(meta)}")
    expected = path.relative_to(root).with_suffix("").as_posix()
    if meta["id"] != expected:
        raise ValueError(f"{path}: id {meta['id']!r} is not its path {expected!r}")
    for key in ("requires", "any"):
        unknown = set(meta[key]) - TRAITS
        if unknown:
            raise ValueError(f"{path}: {key} names {sorted(unknown)}, which are not traits")
    return Prompt(meta["id"], meta["title"], *(tuple(meta[k]) for k in FIELDS[2:]),
                  body="\n".join(lines[end + 1:]).strip() + "\n", path=path)


def prompt_root() -> Path:
    # setuptools maps the installed resource package to the authored lib/prompts tree.
    package = "merlin._optimization_prompts"
    try:
        return Path(str(resources.files(package)))
    except ModuleNotFoundError as exc:
        # A direct PYTHONPATH=src checkout has no setuptools mapping.
        source = Path(__file__).resolve()
        root = source.parents[2]
        if exc.name != package or source.parent != root / "src" / "merlin" or not (root / "lib/prompts").is_dir():
            raise
        return root / "lib/prompts"


def load(root: Path | None = None) -> list[Prompt]:
    root = root or prompt_root()
    return [parse(p, root) for p in sorted(root.rglob("*.md")) if p.name != "README.md"]


def select(traits: Traits, prompts: list[Prompt] | None = None) -> list[Prompt]:
    return [p for p in (load() if prompts is None else prompts) if p.applies(traits)]


def stage(selected: list[Prompt], out: Path) -> dict:
    """Copy the selected prompts into ``out`` and return the record of what was copied."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    import hashlib

    files = {}
    for prompt in selected:
        target = out / f"{prompt.id}.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(prompt.path, target)
        files[prompt.id] = hashlib.sha256(target.read_bytes()).hexdigest()
    return {"schema": "merlin.prompt_selection", "prompts": files}


def transformations(design, *, strategies: str | None = None) -> dict:
    """Describe the shared pass registry and which target families the design traits admit."""
    from merlin.common.digest import hash_tree
    from merlin.compiler import target
    from merlin.contracts.hardware.traits import derive
    from merlin.oot.repository.hooks import family_requirements

    traits = derive(design)
    root = Path(target.__file__).resolve().parent
    requirements = family_requirements()

    def family(name):
        return {"family": name, "requires": list(requirements[name]),
                "eligible": traits.satisfies(requirements[name]),
                "missing_traits": sorted(set(requirements[name]) - traits.present),
                "implementation": {"module": f"{target.__name__}.{name}",
                                   "tree_sha256": hash_tree(root / name)["sha256"]}}

    if strategies is not None:
        if strategies not in requirements:
            raise ValueError(f"unknown schedule family {strategies!r}; choose from {', '.join(requirements)}")
        selected = family(strategies)
        return {"schema": "merlin.lib.schedule_strategies.v1", "design_sha256": design.sha256,
                "family": selected, "strategies": _schedule_strategies(selected["implementation"]["module"])}

    from merlin.compiler.pipeline import TRANSFORMS
    from merlin.oot.repository.hooks import GLOBAL_PIPELINE, PLACEMENT_POLICY, PLAN

    global_passes = [
        {"pass": name, "summary": transform.summary,
         "options": {key: {"type": type(default).__name__, "default": default,
                           **({"minimum": transform.minimums[key]} if key in transform.minimums else {})}
                     for key, default in transform.options.items()},
         "implementation": transform.source_record()}
        for name, transform in TRANSFORMS.items()
    ]
    return {"schema": "merlin.lib.transformations.v1", "design_sha256": design.sha256, "traits": traits.record(),
            "global_plan": PLAN, "shared_pipeline": GLOBAL_PIPELINE, "placement_policy": PLACEMENT_POLICY,
            "global_transforms": global_passes,
            "target_families": [family(name) for name in requirements]}


def _schedule_strategies(family_module: str) -> list[dict]:
    """Read current admission entry points from the reviewed source roster."""
    from importlib import import_module
    from inspect import Parameter, getdoc, isfunction, signature

    from merlin.common.digest import sha256_file
    from merlin.compiler.target.common.library_sources import library_modules

    entries = []
    for module in sorted(name for name in library_modules() if name.startswith(family_module + ".")):
        owner = import_module(module)
        for name, function in vars(owner).items():
            if not isfunction(function) or function.__module__ != module or not hasattr(function, "admission_api"):
                continue
            summary, _, details = (getdoc(function) or "").partition("\n\n")
            premise, _, _ = details.partition("\n\n")
            params = [p for p in signature(function).parameters.values()
                      if p.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)]
            entries.append({"entrypoint": f"{module}.{name}", "summary": " ".join(summary.split()),
                            "required_arguments": [p.name for p in params if p.default is Parameter.empty],
                            "optional_arguments": [p.name for p in params if p.default is not Parameter.empty],
                            "fallback": function.admission_fallback_route,
                            "implementation_sha256": sha256_file(owner.__file__),
                            "contract": " ".join(premise.split()),
                            "admission_event": function.admission_api})
    return entries


# ---- command line ------------------------------------------------------------------------------


def register(subparsers):
    prompts = subparsers.add_parser("prompts", help="select the optimization guidance that applies to a design")
    prompts.add_argument("spec", type=Path, help="design description directory (sw.py, nums.py, isa.py, app.py)")
    prompts.add_argument("--all", action="store_true", help="also list the prompts that do not apply, and why")
    prompts.add_argument("--json", action="store_true")
    prompts.add_argument("--out", type=Path, help="copy the selected prompts into this new directory")
    prompts.set_defaults(func=_prompts)
    transforms = subparsers.add_parser("transforms", help="list selectable passes and design schedule families as JSON")
    transforms.add_argument("spec", type=Path, help="design description directory")
    transforms.add_argument("--strategies", metavar="FAMILY", help="include this family's reviewed admission entry points")
    transforms.set_defaults(func=_transforms)
    normalize = subparsers.add_parser("normalize", help="apply the required exact rewrites to a bundle's programs")
    normalize.add_argument("bundle", type=Path, help="m2m.bundle directory")
    normalize.add_argument("--check", action="store_true", help="compare each result bit for bit with its prepared program")
    normalize.add_argument("--out", type=Path, help="write <program>/normalized.mlir and normalized.json here")
    normalize.set_defaults(func=_normalize)


def _prompts(args) -> int:
    from merlin.contracts import load_design
    from merlin.contracts.hardware.traits import derive

    traits = derive(load_design(args.spec))
    every = load()
    chosen = select(traits, every)
    if args.json:
        rows = [{"id": p.id, "applies": p.applies(traits), "reason": p.reason(traits)}
                for p in (every if args.all else chosen)]
        print(json.dumps({"traits": traits.record(), "prompts": rows}, indent=2))
    else:
        print(f"{traits.design}: {', '.join(sorted(traits.present))}")
        for axis, why in sorted(traits.unknown.items()):
            print(f"  unknown {axis}: {why}")
        for p in every if args.all else chosen:
            print(f"{'+' if p.applies(traits) else '-'} {p.id:40s} {p.reason(traits)}")
    if args.out:
        record = stage(chosen, args.out)
        record["traits"] = traits.record()
        (args.out / "selection.json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"wrote {len(chosen)} prompts to {args.out}", file=sys.stderr)
    return 0


def _transforms(args) -> int:
    from merlin.contracts import load_design

    try:
        record = transformations(load_design(args.spec), strategies=args.strategies)
    except (ValueError, OSError) as error:
        print(f"transformations: {error}", file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2 if args.strategies is None else None))
    return 0


def _normalize(args) -> int:
    from merlin.api import normalize

    for result in normalize(args.bundle, check=args.check):
        record = result.record()
        print(f"{result.name}: {', '.join(f'{k} {v}' for k, v in result.rewrites.items())}; "
              f"{len(result.layouts)} weight layouts{'; bit-exact' if args.check else ''}")
        if args.out:
            directory = args.out / result.name
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "normalized.mlir").write_text(result.text)
            (directory / "normalized.json").write_text(json.dumps(record, indent=2) + "\n")
    return 0


__all__ = ["Prompt", "load", "parse", "select", "stage", "transformations"]
