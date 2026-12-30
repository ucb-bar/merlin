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
    """Bind guides to the source snapshot even when another checkout is installed editable."""
    source = Path(__file__).resolve()
    root = source.parents[2]
    if source.parent == root / "src" / "merlin":
        prompts = root / "lib/prompts"
        if not prompts.is_dir():
            raise FileNotFoundError(f"missing optimization guides in source snapshot: {prompts}")
        return prompts
    return Path(str(resources.files("merlin._optimization_prompts")))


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


# ---- the catalog of library entries ------------------------------------------------------------

CATALOG_SCHEMA = "merlin.lib.catalog"
#: Proof states, strongest first: a Lean theorem over the checker, or an independent checker and a test.
PROOFS = ("lean:proved", "checked")


def catalog_path() -> Path:
    from merlin.compiler import target

    return Path(target.__file__).resolve().parents[1] / "catalog.json"


def catalog() -> dict[str, dict]:
    """Every library entry by id: required traits, call, checker, proof, test and when to use it."""
    document = json.loads(catalog_path().read_text())
    if document.get("schema") != CATALOG_SCHEMA:
        raise ValueError(f"{catalog_path()} is not {CATALOG_SCHEMA}")
    return {entry["id"]: entry for entry in document["entries"]}


def offered(entries: dict[str, dict] | None = None) -> dict[str, dict]:
    """The entries a compiler author is given: each names a ``transfer`` test, which runs it unchanged on
    more than one design. The others serve reference builds until they have such a test."""
    return {key: row for key, row in (catalog() if entries is None else entries).items() if "transfer" in row}


def offered_sources() -> set[Path]:
    """The library files that the offered entries import, package files included."""
    import ast

    from merlin.compiler import target

    root, depth = Path(target.__file__).resolve().parent, target.__name__.count(".") + 1
    found, names = set(), [row["call"].partition(":")[0] for row in offered().values()]
    while names:
        name = names.pop()
        path = root.joinpath(*name.split(".")[depth:])
        file = next((f for f in (path.with_suffix(".py"), path / "__init__.py") if f.is_file()), None)
        if not f"{name}.".startswith(f"{target.__name__}.") or file is None or file in found:
            continue
        found.add(file)
        names.append(name.rpartition(".")[0])
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                names += [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
            elif isinstance(node, ast.Import):
                names += [alias.name for alias in node.names]
    return found


def observation_routes(entries=None):
    """Index the maintained transformation catalog by observed optimization mechanism."""
    routes = {}
    for entry in (catalog() if entries is None else entries).values():
        if evidence := entry.get("cca"):
            for family in evidence["observations"]:
                routes.setdefault(family, []).append(entry["id"])
    return routes


def resolve(reference: str):
    """The object a ``module:qualified.name`` reference names."""
    from importlib import import_module

    module, _, name = reference.partition(":")
    found = import_module(module)
    for part in name.split("."):
        found = getattr(found, part)
    return found


def entry_sources(entry: dict) -> tuple[dict[str, str], dict[str, str]]:
    """``({module: sha256}, checker)`` for an entry: the modules an edited copy may start from and
    ``{callable, module, sha256}`` of the checker that judges the copy's output."""
    from importlib import import_module

    from merlin.common.digest import sha256_file

    if entry["family"] == "global":
        from merlin.compiler.pipeline import TRANSFORMS

        modules = TRANSFORMS[entry["id"]].implementation
    else:
        modules = (entry["call"].partition(":")[0],)
    checker = entry["checker"].partition(":")[0]
    return ({module: sha256_file(import_module(module).__file__) for module in modules},
            {"callable": entry["checker"], "module": checker, "sha256": sha256_file(import_module(checker).__file__)})


def test_line(entry: dict) -> str | None:
    """``file:line: text`` of the first line in the entry's test module that calls it or names it."""
    path = catalog_path().parents[2] / entry["test"].partition("::")[0]
    name = entry["call"].rpartition(".")[2].rpartition(":")[2]
    needles = (f"{name}(", f'"{entry["id"]}"')
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return None
    return next((f"{path.name}:{number}: {line.strip()}" for number, line in enumerate(lines, 1)
                 if any(needle in line for needle in needles)
                 and not line.lstrip().startswith(("from ", "import ", "def "))), None)


def _mechanisms() -> dict[str, list[str]]:
    # The guides beside this catalog in lib/, whichever checkout the installed prompts map to.
    document = json.loads((catalog_path().parents[1] / "prompts/mechanisms/catalog.json").read_text())
    linked: dict[str, list[str]] = {}
    for mechanism in document["mechanisms"]:
        for entry in mechanism["entries"]:
            linked.setdefault(entry, []).append(mechanism["id"])
    return linked


def _states(facts: dict, path: str) -> bool:
    """Whether hardware facts hold a value at ``path``, a dotted path whose ``*`` matches any name."""
    found = [facts]
    for part in path.split("."):
        found = [child for value in found if isinstance(value, dict)
                 for child in (value.values() if part == "*" else [value[part]] if part in value else [])]
    return bool(found)


def _refusal(entry: dict, traits: Traits, families: dict[str, str | None], facts: dict) -> str | None:
    if entry["family"] != "global" and families[entry["family"]]:
        return f"family {entry['family']}: {families[entry['family']]}"
    missing = sorted(set(entry["requires"]) - traits.present)
    if missing:
        return f"requires {', '.join(missing)}, which {traits.design} does not have"
    if entry["any"] and not set(entry["any"]) & traits.present:
        return f"needs one of {', '.join(entry['any'])}, and {traits.design} has none"
    if unknown := [path for path in entry.get("needs", ()) if not _states(facts, path)]:
        return f"needs the hardware facts {', '.join(unknown)}, which {traits.design} does not state"
    return None


# ---- text entries --------------------------------------------------------------------------------
# An entry with ``"interface": "mlir"`` is called as ``call(text, design) -> text`` and checked as
# ``checker(before, after, design) -> report``. A repository pass can import and call it, and Merlin can
# judge any pass derived from it from the IR on either side. This module is hidden from agents, so a pass
# imports the entry's own module, which the ``optimized`` compiler profile leaves readable.


def _text_entry(name: str) -> dict:
    entry = catalog().get(name)
    if entry is None or entry.get("interface") != "mlir":
        known = sorted(row["id"] for row in catalog().values() if row.get("interface") == "mlir")
        raise ValueError(f"{name!r} is not a library entry over MLIR text; those are {', '.join(known)}")
    return entry


def judge(name: str, before: str, after: str, design) -> dict:
    """Run a text entry's checker on what some pass did; raise :class:`ValueError` when it refuses."""
    return resolve(_text_entry(name)["checker"])(before, after, design)


BRIEF = ("id", "family", "proof", "call", "when")


def menu(entries, traits: Traits, families: dict[str, str | None], facts: dict, *, brief: bool = False) -> dict:
    """``{applicable, refused}`` catalog rows for a design, strongest proof first; a refused row says why.

    ``facts`` are the design's hardware facts, where an entry's ``needs`` are looked up.

    ``brief`` keeps only what picking an entry needs (``BRIEF``); naming it in ``strategies`` gives the rest."""
    from inspect import Parameter, signature

    from merlin.oot.repository.hooks import PLAN

    mechanisms = _mechanisms()
    applicable, refused = [], []
    for entry in sorted(entries, key=lambda row: PROOFS.index(row["proof"])):
        linked = mechanisms.get(entry["id"], [])
        if reason := _refusal(entry, traits, families, facts):
            refused.append({"id": entry["id"], "family": entry["family"], "refusal": reason, "mechanisms": linked})
            continue
        row = {"id": entry["id"], "family": entry["family"], "when": entry["when"], "effect": entry["effect"],
               "call": entry["call"], "checker": entry["checker"], "proof": entry["proof"],
               **{key: entry[key] for key in ("lean", "needs", "interface", "level") if key in entry},
               "test": entry["test"], "test_line": test_line(entry), "mechanisms": linked}
        function = resolve(entry["call"])
        if entry["family"] == "global":
            row["select"] = {"file": PLAN, "transform": {"pass": entry["id"]}}
        else:
            params = [p for p in signature(function).parameters.values()
                      if p.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)]
            row["required_arguments"] = [p.name for p in params if p.default is Parameter.empty]
            row["optional_arguments"] = [p.name for p in params if p.default is not Parameter.empty]
        if hasattr(function, "admission_api"):
            row["fallback"] = function.admission_fallback_route
        applicable.append({key: row[key] for key in BRIEF} if brief else row)
    return {"applicable": applicable, "refused": refused}


#: Below this share of the elapsed cycles, even the busiest unit mostly waits for the others.
BUSY = 0.5
#: Entries named per class of work, so a brief stays short.
SUGGESTED = 3


def diagnose(busy: dict[str, float], cycles: float, units: dict[str, list[str]]) -> tuple[str | None, str, float]:
    """(what the time goes to, the busiest unit, its share of ``cycles``) for one timed program.

    ``units`` is the engine's ``run.units``. When no unit is busy for :data:`BUSY` of the time the answer is
    ``waiting``: overlapping the units can save more than relieving the busiest one. None: that unit has no class.
    """
    unit = max(sorted(busy), key=busy.get)
    share = busy[unit] / cycles
    if share < BUSY:
        return "waiting", unit, share
    return next((work for work, names in units.items() if unit.startswith(tuple(names))), None), unit, share


def suggest(design, work: str, *, used: frozenset[str] = frozenset(), entries: dict[str, dict] | None = None) -> dict:
    """Catalog entries that relieve ``work`` on ``design``: ``{applicable, unknown}``, strongest proof first.

    ``used`` entries are left out. ``unknown`` rows would apply if the design stated a missing fact.
    ``entries`` narrows the catalog, to :func:`offered` for a compiler author.
    """
    from merlin.contracts.hardware import facts as hardware_facts
    from merlin.contracts.hardware.traits import derive
    from merlin.oot.repository.hooks import family_refusal, family_requirements

    traits, facts = derive(design), hardware_facts.derive(design).facts
    refusals = {name: family_refusal(name, design, traits) for name in family_requirements()}
    chosen = [row for row in (catalog() if entries is None else entries).values()
              if work in row["relieves"] and row["id"] not in used]
    chosen.sort(key=lambda row: (PROOFS.index(row["proof"]), row.get("interface") != "mlir"))
    found = {"applicable": [], "unknown": []}
    for row in chosen:
        reason = _refusal(row, traits, refusals, facts)
        if reason is None:
            found["applicable"].append(row)
        elif _refusal({**row, "needs": []}, traits, refusals, facts) is None:
            found["unknown"].append({**row, "refusal": reason})
    return found


def transformations(design, *, strategies: str | None = None) -> dict:
    """Describe the shared passes, the target families the design admits and the catalog's entries.

    ``strategies`` narrows the answer to a family, a subpackage or module of one, or one entry
    (by catalog id, global passes included, or function name). An ineligible family lists no
    entry points, only why. Without it, catalog rows are brief; naming an entry gives it in full."""
    from merlin.common.digest import hash_tree
    from merlin.compiler import target
    from merlin.contracts.hardware import facts as hardware_facts
    from merlin.contracts.hardware.traits import derive
    from merlin.oot.repository.hooks import family_refusal, family_requirements

    traits, facts = derive(design), hardware_facts.derive(design).facts
    root = Path(target.__file__).resolve().parent
    requirements = family_requirements()
    refusals = {name: family_refusal(name, design, traits) for name in requirements}
    entries = catalog()

    def family(name):
        return {"family": name, "requires": list(requirements[name]), "eligible": refusals[name] is None,
                "missing_traits": sorted(set(requirements[name]) - traits.present), "refusal": refusals[name],
                "implementation": {"module": f"{target.__name__}.{name}",
                                   "tree_sha256": hash_tree(root / name)["sha256"]}}

    if strategies is not None and entries.get(strategies, {}).get("family") == "global":
        return {"schema": "merlin.lib.global_pass", "design_sha256": design.sha256, "query": strategies,
                "catalog": menu([entries[strategies]], traits, refusals, facts)}
    if strategies is not None:
        name, prefix, entry = _scope(strategies, requirements, entries)
        selected = family(name)
        if entry:
            prefix = entries[entry]["call"].replace(":", ".")
        chosen = [row for row in entries.values() if row["family"] == name
                  and (prefix is None or (row["call"].replace(":", ".") + ".").startswith(prefix + "."))]
        found = [] if selected["refusal"] else [
            row for row in _schedule_strategies(selected["implementation"]["module"])
            if prefix is None or (row["entrypoint"] + ".").startswith(prefix + ".")]
        return {"schema": "merlin.lib.schedule_strategies", "design_sha256": design.sha256, "query": strategies,
                "family": selected, "strategies": found, "catalog": menu(chosen, traits, refusals, facts)}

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
    return {"schema": "merlin.lib.transformations", "design_sha256": design.sha256, "traits": traits.record(),
            "global_plan": PLAN, "shared_pipeline": GLOBAL_PIPELINE, "placement_policy": PLACEMENT_POLICY,
            "global_transforms": global_passes,
            "target_families": [family(name) for name in requirements],
            "catalog": {**menu(entries.values(), traits, refusals, facts, brief=True),
                        "details": "transformations_list(strategies=<entry id>) gives an entry's checker, test, arguments and effect"}}


def _scope(query: str, requirements, entries) -> tuple[str, str | None, str | None]:
    """``(family, module or entry-point prefix, catalog id)`` a strategies name selects.

    Accepted: a family; a subpackage or module by its dotted path or any trailing part of it;
    a catalog id; an entry point's function name. Unknown names raise with the nearest ones."""
    from difflib import get_close_matches

    from merlin.compiler import target
    from merlin.compiler.target.common.library_sources import library_modules

    names: dict[str, set] = {}
    for name in requirements:
        names.setdefault(name, set()).add((name, None, None))
    base = target.__name__ + "."
    for module in library_modules():
        if not module.startswith(base):
            continue
        parts = module[len(base):].split(".")
        for start in range(len(parts)):
            names.setdefault(".".join(parts[start:]), set()).add((parts[0], module, None))
        names.setdefault(module, set()).add((parts[0], module, None))
    for row in _schedule_strategies(target.__name__):
        module, _, function = row["entrypoint"].rpartition(".")
        names.setdefault(function, set()).add((module[len(base):].split(".")[0], row["entrypoint"], None))
    for entry in entries.values():
        if entry["family"] != "global":
            names.setdefault(entry["id"], set()).add((entry["family"], None, entry["id"]))
            function = entry["call"].rpartition(":")[2]
            names[function] = {(entry["family"], None, entry["id"])}
    if query in entries and entries[query]["family"] != "global":
        return entries[query]["family"], None, query
    found = names.get(query, set())
    if len(found) == 1:
        return next(iter(found))
    if found:
        options = sorted(prefix or entry for _, prefix, entry in found)
        raise ValueError(f"{query!r} names several library modules ({', '.join(options)}); pass one of them")
    nearest = get_close_matches(query, names, n=5, cutoff=0.6)
    raise ValueError(f"unknown family, subpackage, module or entry {query!r}; "
                     + (f"nearest: {', '.join(nearest)}" if nearest else f"families: {', '.join(requirements)}"))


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
    prompts.add_argument("spec", type=Path, help="design directory or its spec/ subdirectory (sw.py, nums.py, isa.py, app.py)")
    prompts.add_argument("--all", action="store_true", help="also list the prompts that do not apply, and why")
    prompts.add_argument("--json", action="store_true")
    prompts.add_argument("--out", type=Path, help="copy the selected prompts into this new directory")
    prompts.set_defaults(func=_prompts)
    transforms = subparsers.add_parser("transforms", help="list selectable passes, schedule families and the "
                                                          "catalog entries that apply to a design, as JSON")
    transforms.add_argument("spec", type=Path, help="design directory or its spec/ subdirectory")
    transforms.add_argument("--strategies", metavar="NAME", help="narrow to a family, subpackage, module or entry "
                                                                 "and list its reviewed admission entry points")
    transforms.set_defaults(func=_transforms)
    normalize = subparsers.add_parser("normalize", help="apply the required exact rewrites to a bundle's programs")
    normalize.add_argument("bundle", type=Path, help="m2m.bundle directory")
    normalize.add_argument("--check", action="store_true", help="compare each result bit for bit with its prepared program")
    normalize.add_argument("--out", type=Path, help="write <program>/normalized.mlir and normalized.json here")
    normalize.set_defaults(func=_normalize)


def load_spec(path: Path):
    """The design at ``path``, which may be a design directory or its ``spec/`` subdirectory."""
    import os

    from merlin.contracts import load_design

    path = Path(path)
    if not (path / "sw.py").is_file() and (path / "spec" / "sw.py").is_file():
        path = path / "spec"
    try:
        return load_design(path)
    except ValueError as error:
        hint = os.environ.get("MERLIN_OOT_DESIGN")
        raise ValueError(f"{path} is not a design ({error}); pass a design directory or its spec/ subdirectory"
                         + (f", for this run {hint}" if hint else "")) from error


def _prompts(args) -> int:
    from merlin.contracts.hardware.traits import derive

    traits = derive(load_spec(args.spec))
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
    try:
        record = transformations(load_spec(args.spec), strategies=args.strategies)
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


__all__ = ["Prompt", "catalog", "diagnose", "entry_sources", "judge", "load", "load_spec", "menu", "offered", "offered_sources", "parse",
           "resolve", "select", "stage", "suggest", "test_line", "transformations"]
