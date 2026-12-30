"""The hooks between a target repository and Merlin: what the repository declares, and what Merlin does with it.

Each hook is one file at a fixed place in the repository, with a schema. ``merlin oot check``
validates all of them; nothing outside these files is read by Merlin.

======================================  ===========================  ==========================================
repository declares                     schema                       Merlin
======================================  ===========================  ==========================================
``merlin-oot.json`` ``input``           ``merlin.prepared`` or       what the compiler receives: the prepared
                                        ``merlin_iface``             program, or the placed interface program
``merlin-oot.json`` ``accepts``         program classes or dispatch  the probe draws exactly these; ``merlin oot
                                        forms (:mod:`.forms`)        lower`` refuses a dispatch of another form
``global-opt/plan.json``                ``merlin.plan``              Merlin's library transforms (global
                                                                     optimization) and the choice among legal
                                                                     alternatives per contraction (fusion), when
                                                                     Merlin lowers a model for this repository
``dialect/transforms/pipeline.json``    ``merlin.oot.pipeline``   target passes, run after the declared dialect
                                                                     conversion and reported in ``compile.json``
``global-opt/quantization/schemes.json`` ``merlin.oot.quantization`` the recipes the compiler consumes; a bundle
                                                                     whose recipe is outside them is refused
                                                                     before lowering
``global-opt/heuristics/knobs.json``    ``merlin.oot.knobs``      declared knobs with domain, default and the
                                                                     facts they rest on; values are checked,
                                                                     handed to the driver and must be reported
``merlin-oot.json`` ``families``        library family names         checked against the design's traits
``{context}`` in ``compiler.compile``   ``merlin.oot.context``    written by Merlin for every compile: input
                                                                     form, knob values, quantization recipe
======================================  ===========================  ==========================================

For a separate global pass order and fusion policy, use ``global-opt/pipeline.json``
and ``global-opt/fusion/policy.json`` in place of the combined plan.

Who decides what follows ``docs/05-lower-a-program/README.md``: anything that decides what the program
computes (numerics, legality, normalization) is fixed by model2MLIR and Merlin; the
repository chooses among exact alternatives (plan), implements its own passes, and
states its costs (knobs). A plan cannot make an illegal region legal; a scheme cannot
change a recipe, only accept or refuse it.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from string import ascii_letters, ascii_lowercase
from typing import Any

from xdsl.utils.exceptions import ParseError, VerifyException

from merlin.common.digest import canonical_sha256, is_sha256, sha256_file
from merlin.common.text import identifier
from merlin.oot.repository.manifest import DEVICE_IMAGE, PLACED, PLACED_INPUTS, SHARED_COMMANDS, Manifest
from merlin.oot.repository.manifest import load as load_manifest

PLAN = "global-opt/plan.json"
GLOBAL_PIPELINE = "global-opt/pipeline.json"
PLACEMENT_POLICY = "global-opt/fusion/policy.json"
GLOBAL_PIPELINE_SCHEMA = "merlin.oot.global_pipeline"
PLACEMENT_POLICY_SCHEMA = "merlin.oot.placement"
PASS_PROVENANCE = "pass-provenance.json"
SCHEMES = "global-opt/quantization/schemes.json"
KNOBS = "global-opt/heuristics/knobs.json"
PIPELINE_SCHEMA = "merlin.oot.pipeline"
SCHEMES_SCHEMA = "merlin.oot.quantization"
KNOBS_SCHEMA = "merlin.oot.knobs"
CONTEXT_SCHEMA = "merlin.oot.context"
LOWERING_SCHEMA = "merlin.oot.lowering"

#: Recipe fields a scheme declaration may constrain. ``dynamic`` and ``epilogue`` change what the
#: compiler must implement, so a recipe that uses one the schemes do not declare is refused.
SCHEME_FIELDS = ("activation", "weight", "accumulator_dtype", "bias_domain", "families", "epilogue", "dynamic")
SCHEME_REQUIRED = ("recipes", "activation", "weight", "accumulator_dtype")
RECIPE_FEATURES = ("dynamic", "epilogue")
KNOB_TYPES = {"int": int, "float": (int, float), "bool": bool, "str": str}


def _name(value: str) -> bool:
    return identifier(value, first=ascii_lowercase)


class HookRefusal(ValueError):
    """Merlin will not hand this input to the repository: the reasons are in ``problems``."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Pass:
    name: str
    module: str | None = None
    summary: str = ""
    after: str = "input"
    source: str | None = None
    source_sha256: str | None = None
    derived_from: dict[str, str] | None = None
    transform: str | None = None
    library: str | None = None

    @property
    def entry(self) -> str | None:
        """The library entry this pass runs or is an edited copy of."""
        return self.library or (self.derived_from["entry"] if self.derived_from else None)


@dataclass(frozen=True)
class Knob:
    name: str
    type: str
    default: Any
    facts: tuple[str, ...]
    values: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    summary: str = ""

    def admits(self, value: Any) -> bool:
        kind = KNOB_TYPES[self.type]
        if not isinstance(value, kind) or (self.type != "bool" and isinstance(value, bool)):
            return False
        if self.values and value not in self.values:
            return False
        return not ((self.minimum is not None and value < self.minimum)
                    or (self.maximum is not None and value > self.maximum))


@dataclass
class Hooks:
    root: Path
    manifest: Manifest
    passes: tuple[Pass, ...] = ()
    plan: dict[str, Any] | None = None
    schemes: dict[str, Any] | None = None
    knobs: tuple[Knob, ...] = ()
    values: dict[str, Any] = field(default_factory=dict)
    problems: list[tuple[str, str]] = field(default_factory=list)  # (code, message): errors
    warnings: list[tuple[str, str]] = field(default_factory=list)

    def knob_values(self) -> dict[str, Any]:
        """Every declared knob's value: the selected one, else its default."""
        return {k.name: self.values.get(k.name, k.default) for k in self.knobs}


def _read(path: Path, hooks: Hooks, code: str) -> Any:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as exc:
        hooks.problems.append((code, f"{path.relative_to(hooks.root)} is not valid JSON: {exc}"))
        return None


def load(repo: Path, manifest: Manifest) -> Hooks:
    """Read and validate every hook of a compiler repository; problems are collected, not raised."""
    hooks = Hooks(repo, manifest)
    _pipeline(hooks)
    _plan(hooks)
    _schemes(hooks)
    _knobs(hooks)
    return hooks


def _pipeline(hooks: Hooks) -> None:
    path = hooks.root / hooks.manifest.pipeline
    raw = _read(path, hooks, "pipeline")
    if raw is None:
        if not path.is_file():
            hooks.problems.append(("pipeline", f"the pass pipeline {hooks.manifest.pipeline} is missing"))
        return
    if (not isinstance(raw, dict) or raw.get("schema") != PIPELINE_SCHEMA
            or set(raw) - {"schema", "passes"} or not isinstance(raw.get("passes", []), list)):
        hooks.problems.append(("pipeline", f"{hooks.manifest.pipeline} is {{schema: {PIPELINE_SCHEMA}, passes}}"))
        return
    xdsl = hooks.manifest.flavor == "xdsl"
    allowed = {"name", "module", "summary", "derived_from"} if xdsl else {"name", "summary"}
    staged = hooks.manifest.staged_pipeline
    stages = {dialect.level for dialect in hooks.manifest.dialects}
    # The generated xDSL driver also records the final LLVM dialect before assembly.
    if xdsl and not hooks.manifest.extends and hooks.manifest.chain[-1] == "llvm":
        stages.add("llvm")
    if staged:
        allowed.add("after")
        if xdsl:
            allowed |= {"transform", "library"}
    passes = []
    rows = raw.get("passes", [])
    if staged and xdsl:
        from merlin.oot.repository.pass_registry import entries

        try:
            rows = entries(path, rows)
        except (OSError, ValueError) as exc:
            hooks.problems.append(("pipeline", str(exc)))
            return
    for i, entry in enumerate(rows):
        where = f"{hooks.manifest.pipeline} passes[{i}]"
        required = {"name"}
        if staged:
            required.add("after")
        if (not isinstance(entry, dict) or set(entry) - allowed or not required <= set(entry)
                or xdsl and len(entry.keys() & {"module", "transform", "library"}) != 1
                or "module" not in entry and "derived_from" in entry):
            keys = "{" + ", ".join(sorted(allowed)) + "}"
            hooks.problems.append(("pipeline", f"{where}: an entry is {keys}"))
            continue
        after = entry.get("after", "input")
        if staged and (not isinstance(after, str) or after not in stages):
            hooks.problems.append(("pipeline", f"{where}: after must name a target dialect level: {sorted(stages)}"))
            continue
        source = source_sha256 = derived_from = None
        transform = entry.get("transform")
        if "transform" in entry:
            from merlin.compiler.schedule.transform import is_sequence_file

            directory = path.parent / "passes"
            if not isinstance(transform, str) or not is_sequence_file(transform):
                hooks.problems.append(("pipeline", f"{where}: transform must name one .mlir file in passes/"))
                continue
            location = directory / transform
            resolved = location.resolve()
            if (not location.is_file() or not resolved.is_relative_to(directory.resolve())
                    or not resolved.is_relative_to(hooks.root.resolve())):
                hooks.problems.append(("pipeline", f"{where}: missing local Transform sequence {transform}"))
                continue
            source = location.relative_to(hooks.root).as_posix()
            source_sha256 = sha256_file(location)
        elif "library" in entry:
            if problem := _library_pass(entry["library"], after):
                hooks.problems.append(("pipeline", f"{where}: {problem}"))
                continue
        elif xdsl:
            module = str(entry["module"])
            directory = path.parent / "passes" if staged else hooks.root / "global-opt/passes"
            location = directory / f"{module}.py"
            if not location.is_file():
                location = directory / module / "__init__.py"
            if (not identifier(module, first=ascii_letters + "_") or not location.is_file()
                    or not location.resolve().is_relative_to(hooks.root.resolve())):
                expected = directory.relative_to(hooks.root) / f"{module}.py"
                hooks.problems.append(("pipeline", f"{where}: {expected} is missing"))
            elif not _defines_run(location):
                hooks.problems.append(("pipeline", f"{where}: {location.relative_to(hooks.root)} requires "
                                                 "run(text) or run_with_context(text, context)"))
            else:
                source = location.relative_to(hooks.root).as_posix()
                source_sha256 = sha256_file(location)
            if "derived_from" in entry:
                derived_from = entry["derived_from"]
                if problem := _library_source(derived_from):
                    hooks.problems.append(("pipeline", f"{where}: {problem}"))
                    derived_from = None
        passes.append(Pass(str(entry["name"]), entry.get("module"), str(entry.get("summary", "")), after,
                           source, source_sha256, derived_from, transform, entry.get("library")))
    names = [p.name for p in passes]
    if len(set(names)) != len(names):
        hooks.problems.append(("pipeline", f"{hooks.manifest.pipeline}: pass names must be unique"))
    conversions = {c.pass_name for c in hooks.manifest.conversions}
    if conversions & set(names):
        reused = sorted(conversions & set(names))
        hooks.problems.append(("pipeline", f"pipeline passes may not reuse conversion pass names: {reused}"))
    hooks.passes = tuple(passes)


#: Compiler profiles whose author gets no library pass: calling, copying and selecting one are all refused.
WITHOUT_LIBRARY = ("framework", "dispatch", "planner")


def _library_excluded() -> str:
    if os.environ.get("MERLIN_COMPILER_PROFILE") not in WITHOUT_LIBRARY:
        return ""
    return "this run has no library passes: write the pass as a module or transform in dialect/transforms/passes/"


def _library_pass(name: Any, after: str) -> str:
    """The problem with running library entry ``name`` after level ``after``, or ""."""
    from merlin.library import catalog

    if problem := _library_excluded():
        return problem
    entry = catalog().get(name) if isinstance(name, str) else None
    if entry is None or entry.get("interface") != "mlir":
        known = sorted(row["id"] for row in catalog().values() if row.get("interface") == "mlir")
        return f"library names {name!r}; a pipeline can run {', '.join(known)}"
    if entry.get("level", after) != after:
        return f"{name} rewrites the {entry['level']} level, so it runs after {entry['level']}, not {after}"
    return ""


def _library_source(value: Any) -> str:
    """The problem with a ``derived_from`` declaration, or "" when it pins a current catalog entry's
    module and the digest of that entry's checker."""
    from merlin.library import catalog, entry_sources

    if problem := _library_excluded():
        return problem
    if (not isinstance(value, dict) or set(value) != {"entry", "module", "sha256", "checker"}
            or not all(isinstance(field, str) for field in value.values())):
        return "derived_from is {entry, module, sha256, checker}"
    entry = catalog().get(value["entry"])
    if entry is None:
        return f"derived_from names {value['entry']!r}, which is not a library catalog entry"
    modules, checker = entry_sources(entry)
    if modules.get(value["module"]) != value["sha256"]:
        return (f"derived_from must pin a current library implementation of {entry['id']}: "
                f"module one of {sorted(modules)} with its sha256")
    if value["checker"] != checker["sha256"]:
        return f"derived_from must pin the sha256 of {entry['id']}'s checker {checker['callable']}"
    return ""


def _defines_run(source: Path) -> bool:
    try:
        module = ast.parse(source.read_text(), filename=str(source))
    except (OSError, SyntaxError):
        return False
    return any(isinstance(node, ast.FunctionDef) and node.name in {"run", "run_with_context", "steps"}
               for node in module.body)


def without_pass(repo: Path, name: str) -> None:
    """Remove the declared pass ``name`` from the repository at ``repo``: a target pass or a global transform."""
    manifest = load_manifest(repo)
    declared = []
    if manifest.staged_pipeline and manifest.flavor == "xdsl":
        from merlin.oot.repository.pass_registry import registrations

        for path, entry in registrations(repo / manifest.pipeline):
            if entry["name"] == name:
                path.unlink()
                return
    for relative, rows, key in ((manifest.pipeline, "passes", "name"), (GLOBAL_PIPELINE, "passes", "pass"),
                                (PLAN, "transforms", "pass")):
        path = repo / relative
        if not path.is_file():
            continue
        raw = json.loads(path.read_text())
        names = [row.get(key) for row in raw.get(rows, [])]
        declared += names
        if name in names:
            raw[rows] = [row for row in raw[rows] if row.get(key) != name]
            path.write_text(json.dumps(raw, indent=2) + "\n")
            return
    raise ValueError(f"no pass {name!r} is declared; the repository declares {', '.join(map(str, declared)) or 'none'}")


def used_entries(repo: Path) -> frozenset[str]:
    """The library entries a repository already uses: global transforms, library passes and edited copies."""
    try:
        hooks = load(repo, load_manifest(repo))
    except (OSError, ValueError):  # an unfinished repository uses nothing yet
        return frozenset()
    return frozenset([*(row["pass"] for row in (hooks.plan or {}).get("transforms", [])),
                      *(entry.entry for entry in hooks.passes if entry.entry)])


def staged_pass_names(hooks: Hooks, through: str | None = None) -> list[str]:
    """Report conversion and pass names through the selected target dialect."""
    names = [entry.name for entry in hooks.passes if entry.after == "input"]
    for conversion in hooks.manifest.conversions:
        names.append(conversion.pass_name)
        names.extend(entry.name for entry in hooks.passes if entry.after == conversion.target)
        if conversion.target == through:
            break
    return names


def _plan(hooks: Hooks) -> None:
    combined = (hooks.root / PLAN).exists()
    split = any((hooks.root / name).exists() for name in (GLOBAL_PIPELINE, PLACEMENT_POLICY))
    if hooks.manifest.input not in PLACED_INPUTS:
        if combined or split:
            hooks.warnings.append(("plan", f"shared passes and placement are unused for {hooks.manifest.input}"))
        return
    if combined and split:
        hooks.problems.append(("plan", f"found both {PLAN} and the split pipeline and placement policy"))
        return
    if not (combined or split):
        hooks.problems.append(("plan", f"{PLAN} is missing: provide a combined plan or a split pipeline and policy"))
        return
    from merlin.compiler.pipeline import PlanError, load_plan
    from merlin.compiler.placement import PlacementError, _validate

    source = PLAN if combined else f"{GLOBAL_PIPELINE} and {PLACEMENT_POLICY}"
    if combined:
        raw = _read(hooks.root / PLAN, hooks, "plan")
    else:
        pipeline = _plan_part(hooks, GLOBAL_PIPELINE, GLOBAL_PIPELINE_SCHEMA, "passes")
        policy = _plan_part(hooks, PLACEMENT_POLICY, PLACEMENT_POLICY_SCHEMA, "placement")
        if pipeline is None or policy is None:
            return
        raw = {"schema": "merlin.plan", "transforms": pipeline["passes"], "placement": policy["placement"]}
        if "why" in policy:
            raw["why"] = policy["why"]

    if raw is None:
        if not any(code == "plan" for code, _ in hooks.problems):
            hooks.problems.append(("plan", f"{source} must be an object"))
        return
    try:
        hooks.plan = load_plan(raw)
    except (PlanError, TypeError, AttributeError) as exc:
        hooks.problems.append(("plan", f"{source}: {exc}"))
        return
    units = {hooks.manifest.target, *hooks.manifest.units}
    named = hooks.plan["placement"].get("units", [])
    if isinstance(named, list) and set(named) - units:
        hooks.problems.append(("plan", (f"{source} places work on {sorted(set(named) - units)}, which this "
                                        f"repository does not have (target and units: {sorted(units)})")))
        return
    try:
        _validate(hooks.plan["placement"], sorted(units))
    except (PlacementError, TypeError) as exc:
        hooks.problems.append(("plan", f"{source}: {exc}"))


def _plan_part(hooks: Hooks, path: str, schema: str, field: str) -> dict | None:
    file = hooks.root / path
    if not file.is_file():
        hooks.problems.append(("plan", f"{path} is missing from the split plan"))
        return None
    part = _read(file, hooks, "plan")
    required = {"schema", field}
    optional = {"why"} if field == "placement" else set()
    if (not isinstance(part, dict) or part.get("schema") != schema
            or not required <= part.keys() or part.keys() - required - optional):
        hooks.problems.append(("plan", f"{path} must declare {schema} with {field}"))
        return None
    return part


def production_plan_problem(plan):
    """Input-bound overrides may be replay artifacts, but cannot drive a released compiler."""
    from merlin.compiler.placement import PlacementError, _validate

    placement = plan.get("placement", {})
    if not isinstance(placement, dict):
        return "a reusable compiler plan requires a placement object"
    automatic = placement.get("automatic", {})
    if not isinstance(automatic, dict):
        return "a reusable compiler plan requires automatic placement to be an object"
    pinned = sorted(key for key in ("selections", "covers", "tile_reuse", "cost_models") if automatic.get(key))
    if placement.get("sites"):
        pinned.append("sites")
    if pinned:
        return "store input-bound choices with experiment receipts and publish a reusable compiler policy: " + ", ".join(pinned)
    try:
        _validate(placement, placement.get("units", []))
    except (PlacementError, TypeError, ValueError) as exc:
        return f"invalid placement policy: {exc}"
    return ""


def _leaves(declared: Any, where: str, problems: list[str]) -> None:
    """A scheme declaration is nested objects whose leaves are non-empty lists of allowed values."""
    if isinstance(declared, dict):
        for key, value in declared.items():
            _leaves(value, f"{where}.{key}", problems)
    elif not isinstance(declared, list) or not declared or any(isinstance(v, (dict, list)) for v in declared):
        problems.append(f"{where}: give the allowed values as a non-empty list")


def load_schemes(repo: Path, backend: Manifest) -> dict[str, Any]:
    """Read and validate the numerical contracts without loading compiler passes."""
    configuration = Hooks(repo, backend)
    _schemes(configuration)
    if configuration.problems:
        raise HookRefusal([message for _, message in configuration.problems])
    return configuration.schemes


def _schemes(hooks: Hooks) -> None:
    path = hooks.root / SCHEMES
    raw = _read(path, hooks, "quantization")
    if raw is None:
        if not path.is_file():
            hooks.problems.append(("quantization", f"{SCHEMES} is missing: declare the recipes this compiler consumes"))
        return
    problems: list[str] = []
    from . import scheme_contracts

    if isinstance(raw, dict) and raw.get("schema") in scheme_contracts.SCHEMAS:
        problems.extend(scheme_contracts.validate(raw))
    elif not isinstance(raw, dict) or raw.get("schema") != SCHEMES_SCHEMA:
        problems.append(f"schema must be {SCHEMES_SCHEMA}")
    else:
        unknown = set(raw) - {"schema", "summary", *SCHEME_FIELDS, "recipes"}
        if unknown:
            problems.append(f"unknown fields {sorted(unknown)}; a scheme constrains {SCHEME_FIELDS}")
        missing = [k for k in SCHEME_REQUIRED if k not in raw]
        if missing:
            problems.append(f"missing {missing}")
        for key in ("recipes", *SCHEME_FIELDS):
            if key in raw:
                _leaves(raw[key], key, problems)
    hooks.problems.extend(("quantization", f"{SCHEMES}: {p}") for p in problems)
    if not problems:
        hooks.schemes = raw


def load_knobs(repo: Path, manifest: Manifest) -> Hooks:
    """Validate the declared parameter domain without reading author-selected pass paths."""
    hooks = Hooks(repo, manifest)
    _knobs(hooks)
    return hooks


def _knobs(hooks: Hooks) -> None:
    path = hooks.root / KNOBS
    raw = _read(path, hooks, "knobs")
    if raw is None:
        if not path.is_file():
            hooks.problems.append(("knobs", f"{KNOBS} is missing: declare the knobs (an empty list is fine)"))
        return
    hooks.knobs, hooks.values = parse_knobs(raw, hooks.problems)


def parse_knobs(raw, problems):
    """Validate one registry before using its declarations or merging independent edits."""
    if (not isinstance(raw, dict) or raw.get("schema") != KNOBS_SCHEMA
            or not isinstance(raw.get("knobs"), list) or set(raw) - {"schema", "knobs", "values"}):
        problems.append(("knobs", f"{KNOBS} is {{schema: {KNOBS_SCHEMA}, knobs, values}}"))
        return (), {}
    knobs = []
    for i, entry in enumerate(raw.get("knobs", [])):
        where = f"{KNOBS} knobs[{i}]"
        allowed = {"name", "type", "default", "facts", "values", "min", "max", "summary"}
        needed = {"name", "type", "default", "facts"}
        if not isinstance(entry, dict) or set(entry) - allowed or not needed <= set(entry):
            problems.append(("knobs", f"{where}: a knob is "
                                            "{name, type, default, facts[, values, min, max, summary]}"))
            continue
        if (not isinstance(entry["name"], str) or not _name(entry["name"])
                or not isinstance(entry["type"], str) or entry["type"] not in KNOB_TYPES):
            problems.append(("knobs", f"{where}: name is lower_snake_case and type one of {sorted(KNOB_TYPES)}"))
            continue
        if not isinstance(entry.get("values", []), list) or any(
            key in entry and type(entry[key]) not in (int, float) for key in ("min", "max")
        ):
            problems.append(("knobs", f"{where}: expected a list of values and numeric bounds"))
            continue
        facts = entry["facts"]
        if not isinstance(facts, list) or not facts or not all(isinstance(f, str) and f.strip() for f in facts):
            problems.append(("knobs", (f"{where} ({entry['name']}): facts must name what the value rests "
                                             "on (design fields, RTL facts, measurements)")))
            continue
        knob = Knob(entry["name"], entry["type"], entry["default"], tuple(facts), tuple(entry.get("values", ())),
                    entry.get("min"), entry.get("max"), str(entry.get("summary", "")))
        if not knob.admits(knob.default):
            problems.append(("knobs", f"{where} ({knob.name}): the default {knob.default!r} is outside "
                                            "its domain"))
            continue
        knobs.append(knob)
    names = [k.name for k in knobs]
    if len(set(names)) != len(names):
        problems.append(("knobs", f"{KNOBS}: knob names must be unique"))
    values = raw.get("values", {})
    if not isinstance(values, dict):
        problems.append(("knobs", f"{KNOBS}: values maps a knob name to its selected value"))
        values = {}
    declared = {k.name: k for k in knobs}
    for name, value in values.items():
        if name not in declared:
            problems.append(("knobs", f"{KNOBS}: a value for {name!r}, which is not declared"))
        elif not declared[name].admits(value):
            problems.append(("knobs", f"{KNOBS}: {name}={value!r} is outside its domain"))
    return tuple(knobs), {k: v for k, v in values.items() if k in declared}


# ---- library families --------------------------------------------------------------------------------


def family_requirements() -> dict[str, tuple[str, ...]]:
    """Every library schedule family (``lib/transformations/target/<family>``) and the traits it requires."""
    from merlin.compiler import target

    families = {}
    for package in sorted(Path(target.__file__).resolve().parent.iterdir()):
        if not (package / "__init__.py").is_file():
            continue
        doc = ast.get_docstring(ast.parse((package / "__init__.py").read_text())) or ""
        requirements = next((line[10:-1] for line in doc.splitlines()
                             if line.startswith("Requires: ") and line.endswith(".")), "")
        families[package.name] = tuple(requirements.split(", ")) if requirements else ()
    return families


def family_refusal(family: str, design: Any, traits: Any = None) -> str | None:
    """Why ``family`` cannot schedule ``design``: the traits it lacks, else the family's own
    admission (``refusal(design)`` in the family package, such as its number formats), else None."""
    from merlin.contracts.hardware.traits import derive

    traits = traits or derive(design)
    missing = sorted(set(family_requirements()[family]) - traits.present)
    if missing:
        return f"requires {', '.join(missing)}, which {traits.design} does not have"
    return _family_admission(family, design)


def _family_admission(family: str, design: Any) -> str | None:
    from importlib import import_module

    from merlin.compiler import target

    admit = getattr(import_module(f"{target.__name__}.{family}"), "refusal", None)
    return admit(design) if admit else None


def check_families(manifest: Manifest, design: Path | None) -> tuple[list[str], list[str]]:
    """(errors, warnings) for the manifest's ``families`` against the library and, given one, the design."""
    mappings = getattr(manifest, "elementwise_mappings", ())
    if not manifest.families and not mappings:
        return [], []
    known = family_requirements()
    errors = [f"family {f!r} is not a library family ({', '.join(sorted(known))})"
              for f in manifest.families if f not in known]
    if errors:
        return errors, []
    if design is None:
        return [], ["families are not checked against a design: pass --design or set $MERLIN_OOT_DESIGN"]
    from merlin.contracts import load_design
    from merlin.contracts.hardware.traits import derive

    spec = load_design(design)
    unknown = set(mappings) - spec.software.get("elementwise_mappings", {}).keys()
    if unknown:
        errors.append(f"unknown elementwise_mappings for {spec.name}: {', '.join(sorted(unknown))}")
    if not manifest.families:
        return errors, []
    traits = derive(spec)
    for family in manifest.families:
        missing = sorted(set(known[family]) - traits.present)
        if missing:
            errors.append(f"family {family!r} requires {', '.join(missing)}, which {traits.design} does not have"
                          + (f" (undetermined: {traits.unknown})" if traits.unknown else ""))
        elif refusal := _family_admission(family, spec):
            errors.append(f"family {family!r} is ineligible for {traits.design}: {refusal}")
    return errors, []


# ---- what Merlin checks around a compile ---------------------------------------------------------------


def recipe_of(bundle: Path) -> dict[str, Any] | None:
    """``{path, sha256, recipe}`` for a bundle's quantization recipe, or None for a bundle without one."""
    reason = "bundle requires a complete quantization recipe reference (path, schema, sha256)"
    try:
        record = json.loads((Path(bundle) / "bundle.json").read_text())
        if not isinstance(record["format"], str):
            raise HookRefusal([reason])
        quantization = record.get("quantization")
        required = record["format"] == "int8"
        if not required and (quantization is None or quantization == {}):
            return None
        reference = quantization["recipe"]
        filename, schema, recorded = (reference[key] for key in ("path", "schema", "sha256"))
        if not all(isinstance(value, str) and value for value in (filename, schema, recorded)):
            raise HookRefusal([reason])
        if required and schema != "quant_recipe":
            raise HookRefusal(["int8 bundle requires a quant_recipe capture policy"])
        root = Path(bundle).resolve()
        path = (root / filename).resolve()
        if not path.is_relative_to(root):
            raise HookRefusal(["quantization recipe must be stored in the bundle"])
        reason = "cannot read quantization recipe"
        payload = path.read_bytes()
        recipe = json.loads(payload)
        if not isinstance(recipe, dict):
            raise HookRefusal(["quantization recipe must be an object"])
        if recipe.get("schema") != schema:
            raise HookRefusal(["quantization recipe differs from its recorded schema"])
        from merlin.compiler.interface.tiles import RECIPE_SET, recipe_members

        if schema == RECIPE_SET:
            try:
                recipe_members(recipe)
            except ValueError as error:
                raise HookRefusal([str(error)]) from error
        # PT2E binds the canonical policy. Typed tiles bind the serialized bytes.
        digest = actual = hashlib.sha256(payload).hexdigest()
        if schema == "quant_recipe":
            fields = {"status", "activation", "weight", "families", "accumulator_dtype", "bias_domain"}
            if missing := fields - recipe.keys():
                raise HookRefusal(["quantization recipe misses capture policy fields: " + ", ".join(sorted(missing))])
            actual = canonical_sha256({k: v for k, v in recipe.items() if k not in {"why", "recipe_sha256"}})
            if recipe.get("recipe_sha256", actual) != actual:
                raise HookRefusal(["quantization recipe differs from its embedded policy hash"])
        if recorded != actual:
            raise HookRefusal(["quantization recipe differs from its recorded hash"])
        return {"path": str(path), "sha256": digest, "recipe": recipe}
    except HookRefusal:
        raise
    except (KeyError, TypeError, AttributeError, ValueError, OSError, RuntimeError) as error:
        raise HookRefusal([reason]) from error


def _admit(declared: Any, actual: Any, where: str, problems: list[str]) -> None:
    if isinstance(declared, dict):
        if not isinstance(actual, dict):
            if actual is not None:
                problems.append(f"{where} is {actual!r}, where the schemes expect an object")
            return
        for key, allowed in declared.items():
            if key in actual:
                _admit(allowed, actual[key], f"{where}.{key}", problems)
        return
    values = actual if isinstance(actual, list) else [actual]
    outside = [v for v in values if v not in declared]
    if outside:
        problems.append(f"{where} = {actual!r}; this compiler consumes {declared}")


def admit_recipe(schemes: dict[str, Any], recipe: dict[str, Any] | None) -> list[str]:
    """Why a recipe is outside the declared schemes (empty when it is admitted). No recipe: nothing to admit."""
    if recipe is None:
        return []
    body = recipe.get("recipe", recipe)
    from merlin.compiler.interface.tiles import RECIPE_SET, recipe_members

    if body.get("schema") == RECIPE_SET:
        try:
            members = recipe_members(body)
        except ValueError as error:
            return [str(error)]
        return [f"{item['mapping']}: {problem}" for item in members for problem in admit_recipe(schemes, item)]

    from . import scheme_contracts

    if schemes.get("schema") == scheme_contracts.SCHEMA:
        if scheme_contracts.contract_digest(body) in schemes["contracts"]:
            return []
        return [f"The recipe does not match a numerical contract derived from design {schemes['design_sha256']}."]
    if schemes.get("schema") == scheme_contracts.MULTI_DESIGN:
        design = body.get("design_sha256") if isinstance(body, dict) else None
        if isinstance(design, str) and design in schemes["designs"]:
            if scheme_contracts.contract_digest(body) in schemes["designs"][design]:
                return []
            return [f"The recipe does not match a numerical contract derived from design {design}."]
        return [f"The recipe selects design {design}, and {SCHEMES} declares {', '.join(sorted(schemes['designs']))}."]
    problems: list[str] = []
    if body.get("schema") not in schemes["recipes"]:
        problems.append(f"recipe schema {body.get('schema')!r}; this compiler consumes {schemes['recipes']}")
    for key in SCHEME_FIELDS:
        if key in schemes and key in body:
            _admit(schemes[key], body[key], key, problems)
    for feature in RECIPE_FEATURES:
        if body.get(feature) and feature not in schemes:
            problems.append(f"the recipe uses {feature}, which {SCHEMES} does not declare")
    return problems


def admit_forms(accepts: tuple[str, ...], text: str) -> list[dict[str, Any]]:
    """The dispatches of a ``merlin_iface`` program whose form is not in ``accepts``."""
    from merlin.oot.repository.forms import accepts_form, forms_of

    return [row for row in forms_of(text) if not accepts_form(accepts, row["form"])]


def refused_dispatches(manifest: Manifest, text: str, *, dialects=()) -> list[dict[str, Any]]:
    from merlin.oot.repository.forms import forms_of

    return refused_forms(manifest, forms_of(text, dialects=dialects))


def refused_forms(manifest: Manifest, rows) -> list[dict[str, Any]]:
    return [row for row in rows if not _accepts_dispatch(manifest, row)]


def _accepts_dispatch(manifest: Manifest, row: dict) -> bool:
    from merlin.oot.repository.forms import accepts_form, accepts_mapping

    body = row.get("body")
    return accepts_form(manifest.accepts, row["form"]) and (
        accepts_mapping(manifest, row["form"], row.get("mapping"))
    ) and ("schedule" not in row or row["schedule"] in manifest.dispatch_schedules) and (
        body == "outlined" if manifest.outlined_dispatches else
        body is None or (body == "structured" and manifest.structured_dispatches)
    )


def check_record(hooks: Hooks, record: dict[str, Any], composition: Any = None) -> str:
    """What ``compile.json`` must say about the hooks: every pass reported at its declared stage, and
    every declared knob with the value Merlin handed the driver. Returns "" or the problem."""
    reported = [str(p) for p in record.get("passes") or []]
    for owner in _owners(hooks, composition):
        if owner.problems:
            return "; ".join(message for _, message in owner.problems)
        if owner.manifest.staged_pipeline:
            through = record.get("through") if owner is hooks else None
            names = staged_pass_names(owner, through)
            positions = [reported.index(name) for name in names if name in reported]
            if len(positions) != len(names) or positions != sorted(positions):
                return f"target passes must follow their declared dialect stages and pipeline order: {names}"
            continue
        names = [p.name for p in owner.passes]
        missing = [n for n in names if n not in reported]
        if missing:
            return f"global passes not reported in compile.json: {', '.join(missing)}"
        if [reported.index(n) for n in names] != sorted(reported.index(n) for n in names):
            return f"global passes must run in pipeline.json order: {names}"
    want = hooks.knob_values()
    if want:
        got = record.get("knobs")
        if not isinstance(got, dict):
            return f"compile.json must report knobs: {want}"
        wrong = {k: got.get(k) for k, v in want.items() if got.get(k) != v}
        if wrong:
            return f"compile.json reports knobs {wrong}; Merlin handed the driver {want}"
    return ""


def _owners(hooks: Hooks, composition: Any) -> Iterator[Hooks]:
    yield hooks
    base = getattr(composition, "base", None)
    while base is not None:
        yield load(base.root, base.manifest)
        base = base.base


def judge_library_passes(hooks: Hooks, record: dict[str, Any], composition: Any, out: Path,
                         load_spec: Any) -> tuple[str, dict[str, dict[str, Any]]]:
    """Judge every reported pass that runs a text entry or is ``derived_from`` one: ("" or the problem, verdicts by pass).

    The driver records the IR on both sides of such a pass. Merlin runs its own copy of the entry's checker
    on them with the design's facts, so an edited copy may specialize the pass but not its legality. The
    recorded IR must also connect to the stage the compile returned: consecutive judged passes meet, and
    the last one produced the stage's file. ``load_spec`` gives the design, and is called only when needed.

    Some entries work on in-process schedules, which a compile does not record. When such a pass runs at the
    ``commands`` level, its text is judged by what it computes on the design (:func:`judge_products`).
    """
    from merlin.library import catalog, judge

    entries, verdicts = catalog(), {}
    shared = {row.level for row in hooks.manifest.dialects if row.name == SHARED_COMMANDS}
    recorded = record.get("pass_ir") if isinstance(record.get("pass_ir"), dict) else {}
    stages = {stage["level"]: stage["ir"] for stage in record.get("stages") or []}
    reported = record.get("passes") or []

    def read(relative: Any) -> str:
        path = (out / str(relative)).resolve()
        if not path.is_relative_to(out.resolve()) or not path.is_file():
            raise ValueError(f"{relative} is not a file in the compile directory")
        return path.read_text()

    for owner in _owners(hooks, composition):
        for position, entry in enumerate(owner.passes):
            if not entry.entry or entry.name not in reported:
                continue
            row = entries[entry.entry]
            sides = recorded.get(entry.name)
            if row.get("interface") != "mlir":
                if entry.after not in shared or not isinstance(sides, dict) or set(sides) != {"before", "after"}:
                    verdicts[entry.name] = {"status": "not_run", "why": "the entry's checker judges in-process objects; "
                                                                        "rtl-checks --gate pass_results judges the pass by "
                                                                        "the results of the compiled program"}
                    continue
            if not isinstance(sides, dict) or set(sides) != {"before", "after"}:
                return (f"pass {entry.name} {'runs' if entry.library else 'is derived from'} {row['id']}, so compile.json must record its IR in "
                        "pass_ir; update tools/compile.py from a new scaffold"), verdicts
            try:
                before, after = read(sides["before"]), read(sides["after"])
                same_level = [p for p in owner.passes[position + 1:] if p.after == entry.after]
                if not same_level:
                    if entry.after in stages and read(stages[entry.after]) != after:
                        raise ValueError(f"its recorded output is not the {entry.after} stage the compile returned")
                elif same_level[0].name in recorded and read(recorded[same_level[0].name]["before"]) != after:
                    raise ValueError(f"its recorded output is not the input of {same_level[0].name}")
                if row.get("interface") != "mlir":
                    verdicts[entry.name] = judge_products(before, after, load_spec())
                    continue
                report = judge(row["id"], before, after, load_spec())
            except (ValueError, KeyError, TypeError, OSError, ParseError, VerifyException) as error:
                return f"pass {entry.name}: the checker of {row['id']} refuses it: {error}", verdicts
            verdicts[entry.name] = {"status": "accepted", "report": report}
    return "", verdicts


def judge_products(before: str, after: str, design: Any) -> dict[str, Any]:
    """Judge a pass over command schedules by the products they compute; raise :class:`ValueError` for a wrong one.

    Schedules this check does not cover (another kind of unit, or more than one product in a routine) are not run:
    it must accept the input before it may refuse the output.
    """
    from merlin.compiler.lower.checks import check_schedules, computes
    from merlin.compiler.target.common.loops.scf_commands import read_schedules

    checker = "merlin.compiler.lower.checks:check_schedules"
    try:
        check_schedules(None, before, design)
    except ValueError as error:
        return {"status": "not_run", "why": f"the products of its input cannot be checked: {error}", "checker": checker}
    if [*map(computes, read_schedules(before).values())] != [*map(computes, read_schedules(after).values())]:
        return {"status": "not_run", "why": "it changes which products a routine computes", "checker": checker}
    return {"status": "accepted", "checker": checker, "report": check_schedules(before, after, design)}


def pass_provenance(hooks: Hooks, record: dict[str, Any], composition: Any, input_sha256: str | None,
                    *, lowering: dict[str, Any] | None = None, lowering_source: str | None = None,
                    input_adapter: dict[str, str] | None = None,
                    verdicts: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Join global transform evidence to validated target pass declarations for the same input."""
    global_passes = {"status": "unavailable", "passes": []}
    if lowering is not None:
        interface = lowering.get("interface")
        source_sha256 = input_sha256
        if input_adapter is not None:
            source_sha256 = (input_adapter.get("placed_sha256")
                             if input_adapter.get("native_sha256") == input_sha256 else None)
        if (not is_sha256(source_sha256) or lowering.get("schema") != "merlin.lowering"
                or not isinstance(interface, dict) or interface.get("sha256") != source_sha256):
            global_passes["status"] = "input_mismatch"
        else:
            keys = ("pass", "options", "implementation", "input_sha256", "output_sha256", "status", "rewrites")
            passes = lowering.get("transforms")
            if (not isinstance(passes, list) or not is_sha256(lowering.get("plan_sha256"))
                    or any(not isinstance(row, dict) or not set(keys) <= row.keys() for row in passes)):
                global_passes["status"] = "invalid_record"
            else:
                global_passes = {"status": "matched", "source": lowering_source,
                                 "plan_sha256": lowering["plan_sha256"],
                                 "passes": [{key: row[key] for key in keys} for row in passes]}
                if input_adapter is not None:
                    global_passes["input_adapter"] = input_adapter
    reported = record.get("passes") or []
    passes = []
    for owner in _owners(hooks, composition):
        for entry in owner.passes:
            if entry.name not in reported:
                continue
            row = {"pass": entry.name, "target": owner.manifest.target, "after": entry.after,
                   "position": reported.index(entry.name), "origin": "repository"}
            if entry.source:
                row.update(source=entry.source, source_sha256=entry.source_sha256)
            if entry.transform is not None:
                row["implementation"] = "mlir_transform"
            if entry.library:
                row.update(library=entry.library, origin="library")
            if entry.derived_from:
                row["derived_from"] = entry.derived_from
                row["origin"] = ("byte_identical" if entry.source_sha256 == entry.derived_from["sha256"]
                                 else "declared_derivative")
            passes.append(row)
    passes.sort(key=lambda row: row["position"])
    return {"schema": "merlin.oot.pass_provenance", "target": hooks.manifest.target,
            "input_sha256": input_sha256, "global": global_passes, "target_reported": passes,
            "lib_passes": _lib_passes(passes, verdicts or {})}


def _lib_passes(passes: list[dict[str, Any]], verdicts: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Each reported pass that runs a catalog entry or is a copy of one: its label, the checker that judges it
    and what that checker said about this compile."""
    from merlin.library import catalog, entry_sources

    entries = catalog()
    rows = []
    for row in passes:
        if "derived_from" not in row and "library" not in row:
            continue
        entry = entries[row["library"] if "library" in row else row["derived_from"]["entry"]]
        rows.append({"pass": row["pass"], "entry": entry["id"],
                     "copy": "derivative" if row["origin"] == "declared_derivative" else "library",
                     "origin": row["origin"], "checker": entry["checker"],
                     "checker_sha256": (entry_sources(entry)[1]["sha256"] if "library" in row
                                        else row["derived_from"]["checker"]), "proof": entry["proof"],
                     "verdict": verdicts.get(row["pass"], {"status": "not_run", "why": "no compile was checked"})})
    return rows


def context(hooks: Hooks, *, designs=None, recipe: dict[str, Any] | None = None, candidates: str | None = None,
            dispatches=None, program_schedule=None) -> dict[str, Any]:
    """What Merlin hands the driver beside the program (``{context}``).

    ``design_digests`` has what the receipt of a device image says about each design. A compiler that runs in a sandbox
    cannot load the design to compute it.
    """
    digests = {}
    if designs and hooks.manifest.output == DEVICE_IMAGE:
        from merlin.contracts import load_design
        from merlin.contracts.dialects.machine import isa_digest

        for name, path in designs.items():
            design = load_design(Path(path))
            digests[name] = {"design_sha256": design.sha256, "isa_sha256": isa_digest(design)}
    return {"schema": CONTEXT_SCHEMA, "input": hooks.manifest.input, "knobs": hooks.knob_values(),
            "quantization": recipe, "dispatch_candidates": candidates, **({"designs": designs} if designs else {}),
            **({"design_digests": digests} if digests else {}),
            **({"dispatches": dispatches} if dispatches is not None else {}),
            **({"program_schedule": program_schedule} if program_schedule is not None else {})}


@contextlib.contextmanager
def context_file(repo: Path, manifest: Manifest, *, recipe: dict[str, Any] | None = None,
                 candidates: str | None = None, design: str | Path | None = None, source: Path | None = None,
                 directory: Path | None = None) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="merlin-oot-context-", dir=directory) as temporary:
        path = Path(temporary) / "context.json"
        from merlin.contracts import load_design

        selected = design or os.environ.get("MERLIN_OOT_DESIGN")
        dispatches = program_schedule = None
        if selected:
            spec = load_design(selected)
            paths = {spec.name: str(Path(selected).resolve())}
            if manifest.outlined_dispatches and source is not None:
                from merlin.compiler.schedule.program import FILENAME
                from merlin.oot.placement import PlacedProgram

                artifact = source.with_name(FILENAME)
                schedule = artifact.read_text() if artifact.is_file() else None
                placed = PlacedProgram(source.read_text(), spec, schedule=schedule)
                dispatches, program_schedule = placed.contracts(), placed.schedule.record()
        else:
            paths = {}
        settings = context(load(repo, manifest), recipe=recipe, candidates=candidates, designs=paths,
                           dispatches=dispatches, program_schedule=program_schedule)
        path.write_text(json.dumps(settings, indent=1))
        yield path


# ---- lowering a model for a repository ----------------------------------------------------------------


def lower(repo: Path, bundle: Path, designs: list[Any], out: Path, *, check_level: str = "final",
          elements: frozenset[str] = frozenset(), dialects=(), storage_type=None, keep_stages=False) -> dict[str, Any]:
    """Lower ``bundle`` the way this repository asked, and check that it can take the result.

    The recipe must be within ``schemes.json`` (else :class:`HookRefusal` before any work), the
    repository's ``plan.json`` steers ``merlin.compiler.pipeline.lower``, and every dispatch
    must have a form the manifest accepts. Writes the lowering (``interface.mlir``,
    ``placement.json``, ``lowering.json`` per program), each program's ``context.json`` and
    ``hooks.json`` (``merlin.oot.lowering``); returns that record, ``ok`` false on a refused
    dispatch.
    """
    from merlin.compiler.pipeline import digest, write
    from merlin.compiler.pipeline import lower as pipeline_lower
    from merlin.oot.repository.forms import supports_region
    from merlin.oot.repository.manifest import load as load_manifest

    manifest = load_manifest(repo)
    if manifest.input not in PLACED_INPUTS:
        raise HookRefusal([f"{repo} takes {manifest.input}; merlin oot lower produces {PLACED}"])
    hooks = load(repo, manifest)
    if hooks.problems:
        raise HookRefusal([f"{code}: {message}" for code, message in hooks.problems])
    recipe = recipe_of(bundle)
    problems = admit_recipe(hooks.schemes, recipe)
    if problems:
        raise HookRefusal(problems)
    lowered = pipeline_lower(bundle, designs, hooks.plan, check_level=check_level, keep_stages=keep_stages,
                             tile_recipe=recipe["recipe"] if recipe else None, elements=elements,
                             tile_mappings=manifest.tile_mappings, dialects=dialects, storage_type=storage_type,
                             structured=manifest.structured_dispatches,
                             outlined=manifest.outlined_dispatches,
                             supports_region=lambda region: supports_region(manifest, region))
    write(lowered, out, hooks.plan)
    from merlin.contracts import load_design, write_design

    paths = {}
    for design in designs:
        directory = out / "designs" / design.sha256
        if not directory.exists():
            write_design(design, directory)
        if load_design(directory).sha256 != design.sha256:
            raise HookRefusal(["output already contains a different design at " + str(directory)])
        paths[design.name] = str(directory.resolve())
    programs = {}
    for result in lowered:
        from merlin.oot.repository.forms import forms_of

        rows = forms_of(result.text, dialects=dialects)
        census: dict[str, int] = {}
        for row in rows:
            census[row["form"]] = census.get(row["form"], 0) + 1
        refused = refused_forms(manifest, rows)
        directory = out / result.name
        candidates = str((directory / "dispatch-search.json").resolve()) if result.dispatch_search is not None else None
        driver_context = context(hooks, recipe=recipe, designs=paths, candidates=candidates)
        if manifest.outlined_dispatches:
            from merlin.oot.placement import PlacedProgram

            placed = PlacedProgram(result.text, designs, dialects=dialects,
                                   schedule=result.program_schedule.text)
            driver_context["dispatches"] = placed.contracts()
            driver_context["program_schedule"] = placed.schedule.record()
        (directory / "context.json").write_text(json.dumps(driver_context, indent=1) + "\n")
        programs[result.name] = {"forms": census, "refused": refused,
                                 "check": result.record.get("check", {}).get("final", {}).get("ok")}
    record = {"schema": LOWERING_SCHEMA, "repo": str(repo), "target": manifest.target,
              "accepts": list(manifest.accepts),
              "plan_sha256": digest(hooks.plan), "knobs": hooks.knob_values(),
              "quantization": None if recipe is None else {"path": recipe["path"], "sha256": recipe["sha256"],
                                                           "admitted": True},
              "programs": programs, "ok": not any(p["refused"] for p in programs.values())}
    (out / "hooks.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


__all__ = [
    "CONTEXT_SCHEMA", "KNOBS", "KNOBS_SCHEMA", "PIPELINE_SCHEMA", "PLAN", "SCHEMES", "SCHEMES_SCHEMA", "HookRefusal",
    "Hooks", "Knob", "Pass", "admit_forms", "admit_recipe", "check_families", "check_record", "context",
    "family_refusal",
    "context_file", "family_requirements", "load", "load_schemes", "lower", "recipe_of",
]
