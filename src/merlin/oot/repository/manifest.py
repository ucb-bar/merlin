"""``merlin-oot.json``: what a target repository declares about itself.

::

    {"schema": "merlin.oot",
     "target": "npu",
     "flavor": "xdsl",                       # or "cpp"
     "input": "merlin.placed",            # what Merlin hands the compiler (or "merlin.prepared")
     "accepts": ["dispatch", "dispatch_bias_relu_scale"],  # dispatch forms (merlin.oot.repository.forms)
     "dialects": [                           # ordered from the input side down to the machine
       {"level": "tile", "name": "npu_tile", "path": "dialect/tile", "summary": "..."},
       {"level": "isa",  "name": "npu_isa",  "path": "dialect/isa",  "summary": "..."}],
     "conversions": [                        # exactly one per step of the chain
       {"from": "input", "to": "tile", "path": "conversion/input_to_tile", "pass": "convert-input-to-npu-tile"},
       {"from": "tile",  "to": "isa",  "path": "conversion/tile_to_isa",   "pass": "lower-npu-tile-to-isa"},
       {"from": "isa",   "to": "llvm", "path": "conversion/isa_to_llvm",   "pass": "convert-npu-isa-to-llvm"}],
     "target_pipeline": "dialect/transforms/pipeline.json",
     "compiler": {"build": [], "compile": ["{python}", "tools/compile.py", "{input}", "--out", "{out}"]}}

The chain ``input -> dialects[0] -> ... -> dialects[-1] -> llvm`` must be complete
and may not skip a level, so every program the compiler accepts passes through
every declared dialect. ``compiler.compile`` is the one command Merlin runs; it is
the same process interface for both flavors (see :mod:`merlin.oot.grading.probe`).

Optional fields:

- ``output``: ``"llvm"`` (default) or ``"device_image"``. An image compiler ends its
  IR chain at the final target dialect and publishes the image and its ABI separately.
- ``kind``: ``"compiler"`` (default; the dialect chain above) or ``"kernels"`` (a
  declared kernel library: ``kernels`` lists each kernel, no chain is required).
- ``accepts``: what the compiler takes, and what the probe draws. For ``merlin.prepared``,
  program classes (:data:`merlin.oot.grading.probe.PROGRAMS`, default ``["matmul"]``); for
  placed MLIR, dispatch forms (:mod:`merlin.oot.repository.forms`, default ``["dispatch"]``),
  and ``merlin oot lower`` refuses a dispatch of any other form.
- ``families``: the library schedule families the compiler uses
  (``lib/transformations/target/<family>``); ``merlin oot check --design`` checks the
  traits each requires.
- ``host_compilation``: ``"merlin"`` delegates standard host IR to Merlin for an
  interface-input compiler. The default ``"backend"`` accepts a complete native entry.
- ``elementwise_mappings`` restricts ``dispatch_elementwise`` to a nonempty subset of
  the design's mappings. Omit the field to implement all declared mappings.
- ``structured_dispatches``: an interface-input compiler accepts standard MLIR
  bodies for the verified window and scaled projection forms.
- ``outlined_dispatches``: pass placed MLIR functions to the compiler.
- ``extends``: inherit a base repository vendored at ``path`` (``base/<target>-mlir``),
  pinned by ``commit`` and ``tree_sha256``; see :mod:`merlin.oot.repository.composition`.
- ``units``: hardware units this repository adds (an SoC's accelerators).
- ``operations``: operations this repository owns. In a base, every operation it
  implements; in an extension, what it claims on its units
  (``add`` / ``replace`` / ``alternative`` / ``disable``). Unclaimed base operations
  stay with the base.

Any other key is refused. ``compiler.compile`` may use the placeholders ``{python}``,
``{repo}``, ``{input}``, ``{out}`` and ``{context}`` (a ``merlin.oot.context`` file
Merlin writes for every compile: :mod:`merlin.oot.repository.hooks`).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from string import Formatter, ascii_lowercase
from typing import Any

from merlin.common.text import identifier

SCHEMA = "merlin.oot"
#: The command level Merlin supplies: it defines the operations and checks what they compute.
SHARED_COMMANDS = "merlin_commands"
MANIFEST = "merlin-oot.json"
FLAVORS = ("cpp", "xdsl")
# What Merlin can hand a compiler. "merlin.prepared" is the frontend's prepared linalg-on-tensors
# (src/merlin/compiler/frontend); "merlin.placed" adds private functions for device dispatches.
PREPARED, IFACE, PLACED = "merlin.prepared", "merlin_iface", "merlin.placed"
PLACED_INPUTS = (IFACE, PLACED)
INPUTS = (PREPARED, *PLACED_INPUTS)
KEYS = {"schema", "target", "kind", "flavor", "input", "dialects", "conversions", "global_opt", "compiler", "accepts",
        "families", "tile_mappings", "elementwise_mappings", "region_mappings", "dispatch_schedules",
        "structured_dispatches", "outlined_dispatches", "extends", "units", "operations", "kernels", "summary",
        "target_pipeline", "host_compilation", "output"}
TARGET_PIPELINE = "dialect/transforms/pipeline.json"
PLACEHOLDERS = {"python", "repo", "input", "out", "context"}
INPUT, OUTPUT = "input", "llvm"
DEVICE_IMAGE = "device_image"
KINDS = ("compiler", "kernels")
ACTIONS = ("add", "replace", "alternative", "disable")


def _name(value: str) -> bool:
    return identifier(value, first=ascii_lowercase)


class ManifestError(ValueError):
    pass


def refusal(error: ManifestError) -> dict:
    return {"passed": False, "summary": "invalid compiler manifest",
            "checks": [{"name": "manifest", "passed": False, "detail": str(error)}]}


@dataclass(frozen=True)
class Dialect:
    level: str
    name: str
    path: str
    summary: str = ""


@dataclass(frozen=True)
class Conversion:
    source: str
    target: str
    path: str
    pass_name: str


@dataclass(frozen=True)
class Extends:
    target: str
    path: str
    commit: str | None = None
    tree_sha256: str | None = None
    repo: str | None = None


@dataclass(frozen=True)
class Operation:
    name: str
    action: str = "add"
    unit: str | None = None
    target: str | None = None  # the base operation a replace / alternative / disable acts on
    summary: str = ""


@dataclass(frozen=True)
class Kernel:
    name: str
    unit: str
    abi: str
    path: str


@dataclass(frozen=True)
class Manifest:
    target: str
    flavor: str
    input: str
    dialects: tuple[Dialect, ...]
    conversions: tuple[Conversion, ...]
    pipeline: str
    compile: tuple[str, ...]
    build: tuple[str, ...] = ()
    kind: str = "compiler"
    accepts: tuple[str, ...] = ("matmul",)
    families: tuple[str, ...] = ()
    extends: Extends | None = None
    units: tuple[str, ...] = ()
    operations: tuple[Operation, ...] = ()
    kernels: tuple[Kernel, ...] = ()
    tile_mappings: tuple[str, ...] = ()
    elementwise_mappings: tuple[str, ...] = ()
    region_mappings: tuple[str, ...] = ()
    dispatch_schedules: tuple[str, ...] = ()
    host_compilation: str = "backend"
    structured_dispatches: bool = False
    outlined_dispatches: bool = False
    output: str = OUTPUT
    raw: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def chain(self) -> list[str]:
        """Ordered IR chain. A device image is emitted from the last declared dialect."""
        levels = [INPUT, *(d.level for d in self.dialects)]
        return levels if self.output == DEVICE_IMAGE else [*levels, OUTPUT]

    @property
    def staged_pipeline(self) -> bool:
        return "target_pipeline" in self.raw


def load(repo: Path) -> Manifest:
    if os.environ.get("MERLIN_COMPILER_PROFILE") == "native":
        # Evaluator-owned adapter. The agent supplies only the executable compile entry point.
        if not (target := os.environ.get("MERLIN_NATIVE_TARGET")):
            raise ManifestError("the native evaluator needs a target")
        return Manifest(target, "cpp", PREPARED, (), (), "", ("./compile", "{input}", "{out}"))
    path = repo / MANIFEST
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        raise ManifestError(f"{MANIFEST} is missing") from None
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{MANIFEST} is not valid JSON: {exc}") from exc
    return parse(raw)


def parse(raw: dict[str, Any]) -> Manifest:
    def need(obj: dict, key: str, where: str) -> Any:
        if key not in obj:
            raise ManifestError(f"{where}: missing {key!r}")
        return obj[key]

    if not isinstance(raw, dict):
        raise ManifestError("the manifest must be a JSON object")
    if raw.get("schema") != SCHEMA:
        raise ManifestError(f"schema must be {SCHEMA!r}, not {raw.get('schema')!r}")
    unknown = set(raw) - KEYS
    if unknown:
        raise ManifestError(f"unknown keys {sorted(unknown)}; a manifest has {sorted(KEYS)}")
    kind = raw.get("kind", "compiler")
    if kind not in KINDS:
        raise ManifestError(f"kind {kind!r} is not one of {KINDS}")
    if kind == "kernels":
        return _kernels(raw, need)
    flavor = need(raw, "flavor", "manifest")
    if flavor not in FLAVORS:
        raise ManifestError(f"flavor {flavor!r} is not one of {FLAVORS}")
    source = need(raw, "input", "manifest")
    if source not in INPUTS:
        raise ManifestError(f"input {source!r} is not one of {INPUTS}")
    dialects = tuple(
        Dialect(
            str(need(d, "level", f"dialects[{i}]")),
            str(need(d, "name", f"dialects[{i}]")),
            str(need(d, "path", f"dialects[{i}]")),
            str(d.get("summary", "")),
        )  # fmt: skip
        for i, d in enumerate(need(raw, "dialects", "manifest"))
    )
    if not dialects:
        raise ManifestError("declare at least one dialect level")
    for d in dialects:
        if not _name(d.level) or not _name(d.name):
            raise ManifestError(f"dialect {d.name!r} / level {d.level!r}: use lower_snake_case")
        if d.level in (INPUT, OUTPUT, DEVICE_IMAGE):
            raise ManifestError(f"level name {d.level!r} is reserved")
    if len({d.level for d in dialects}) != len(dialects) or len({d.name for d in dialects}) != len(dialects):
        raise ManifestError("dialect levels and names must be unique")
    conversions = tuple(
        Conversion(
            str(need(c, "from", f"conversions[{i}]")),
            str(need(c, "to", f"conversions[{i}]")),
            str(need(c, "path", f"conversions[{i}]")),
            str(need(c, "pass", f"conversions[{i}]")),
        )  # fmt: skip
        for i, c in enumerate(need(raw, "conversions", "manifest"))
    )
    compiler = need(raw, "compiler", "manifest")
    compile_argv = tuple(str(a) for a in need(compiler, "compile", "compiler"))
    if "{input}" not in compile_argv or "{out}" not in compile_argv:
        raise ManifestError("compiler.compile must contain the placeholders {input} and {out}")
    try:
        fields = [field for arg in compile_argv for field in Formatter().parse(arg) if field[1] is not None]
    except ValueError as exc:
        raise ManifestError(f"invalid compiler.compile placeholder: {exc}") from exc
    if any(spec or conversion for _, _, spec, conversion in fields):
        raise ManifestError("compiler.compile placeholders must use {name} without formatting")
    used = {name for _, name, _, _ in fields}
    if used - PLACEHOLDERS:
        raise ManifestError(f"compiler.compile uses unknown placeholders {sorted(used - PLACEHOLDERS)}; "
                            f"known: {sorted(PLACEHOLDERS)}")
    pipeline = raw.get("target_pipeline")
    if "target_pipeline" in raw:
        if pipeline != TARGET_PIPELINE or "global_opt" in raw:
            raise ManifestError(f"target_pipeline must be {TARGET_PIPELINE!r} and cannot be combined with global_opt")
    else:
        global_opt = need(raw, "global_opt", "manifest")
        if not isinstance(global_opt, dict) or set(global_opt) != {"pipeline"}:
            raise ManifestError('global_opt is {"pipeline": path}; the other hooks have fixed paths')
        pipeline = global_opt["pipeline"]
        if not isinstance(pipeline, str) or not pipeline.strip() or Path(pipeline) == Path("."):
            raise ManifestError("global_opt.pipeline must name a file")
    for field in ("tile_mappings", "elementwise_mappings", "region_mappings"):
        mappings = raw.get(field, [])
        if (not isinstance(mappings, list)
                or any(not isinstance(m, str) or not _name(m) for m in mappings)
                or len(set(mappings)) != len(mappings)):
            raise ManifestError(f"{field} must contain distinct mapping names")
    if "elementwise_mappings" in raw and not raw["elementwise_mappings"]:
        raise ManifestError("elementwise_mappings must name at least one implemented mapping")
    schedules = raw.get("dispatch_schedules", [])
    if (not isinstance(schedules, list) or any(name != "direct_convolution" for name in schedules)
            or len(schedules) > 1 or (schedules and source not in PLACED_INPUTS)):
        raise ManifestError("dispatch_schedules can declare direct_convolution for interface input")
    host_compilation = raw.get("host_compilation", "backend")
    if host_compilation not in ("backend", "merlin") or (host_compilation == "merlin" and source not in PLACED_INPUTS):
        raise ManifestError("host_compilation must be backend, or merlin for interface input")
    output = raw.get("output", OUTPUT)
    if output not in (OUTPUT, DEVICE_IMAGE):
        raise ManifestError("output must be llvm or device_image")
    if output == DEVICE_IMAGE and (source not in PLACED_INPUTS or raw.get("extends") or host_compilation != "backend"):
        raise ManifestError("device_image output requires placed input, a standalone chain and a device-image ABI")
    structured = raw.get("structured_dispatches", False)
    if not isinstance(structured, bool) or (structured and source != IFACE):
        raise ManifestError("structured_dispatches can be enabled for interface input")
    outlined = raw.get("outlined_dispatches", source == PLACED)
    if (not isinstance(outlined, bool) or (outlined and (source not in PLACED_INPUTS or structured))
            or source == PLACED and not outlined):
        raise ManifestError("outlined_dispatches requires interface input and a single dispatch format")
    manifest = Manifest(
        target=str(need(raw, "target", "manifest")),
        flavor=flavor,
        input=source,
        dialects=dialects,
        conversions=conversions,
        pipeline=pipeline,
        compile=compile_argv,
        build=tuple(str(a) for a in compiler.get("build", ())),
        kind="compiler",
        accepts=_accepts(raw.get("accepts"), source),
        families=_families(raw.get("families", ())),
        tile_mappings=tuple(raw.get("tile_mappings", ())),
        elementwise_mappings=tuple(raw.get("elementwise_mappings", ())),
        region_mappings=tuple(raw.get("region_mappings", ())),
        dispatch_schedules=tuple(schedules),
        host_compilation=host_compilation,
        structured_dispatches=structured,
        outlined_dispatches=outlined,
        output=output,
        extends=_extends(raw.get("extends"), need),
        units=tuple(str(u["name"]) for u in raw.get("units", ())),
        operations=_operations(raw.get("operations", ()), need),
        raw=raw,
    )
    if bool(manifest.tile_mappings) != ("dispatch_tile" in manifest.accepts):
        raise ManifestError("dispatch_tile requires the supported tile_mappings")
    if manifest.elementwise_mappings and "dispatch_elementwise" not in manifest.accepts:
        raise ManifestError("elementwise_mappings requires dispatch_elementwise")
    if bool(manifest.region_mappings) != ("dispatch_region" in manifest.accepts):
        raise ManifestError("dispatch_region requires the supported region_mappings")
    for form in ("dispatch_elementwise", "dispatch_move", "dispatch_region"):
        if form in manifest.accepts and not manifest.outlined_dispatches:
            raise ManifestError(f"{form} requires outlined placed input")
    _check_chain(manifest)
    return manifest


def _accepts(items, source: str) -> tuple[str, ...]:
    """Program classes (prepared input) or dispatch forms (interface input); each must be known."""
    if items is None:
        return ("dispatch",) if source in PLACED_INPUTS else ("matmul",)
    if not isinstance(items, list) or not items or len(set(items)) != len(items):
        raise ManifestError("accepts is a non-empty list of distinct names")
    if source in PLACED_INPUTS:
        from merlin.oot.repository.forms import FormError, parse_form

        for name in items:
            try:
                parse_form(str(name))
            except FormError as exc:
                raise ManifestError(f"accepts: {exc}") from None
    else:
        from merlin.oot.grading.probe import PROGRAMS

        unknown = [n for n in items if n not in PROGRAMS]
        if unknown:
            raise ManifestError(f"accepts names program classes {unknown} that do not exist; known: {sorted(PROGRAMS)}")
    return tuple(str(a) for a in items)


def _families(items) -> tuple[str, ...]:
    if not isinstance(items, list | tuple) or not all(isinstance(f, str) and _name(f) for f in items):
        raise ManifestError("families is a list of library family names")
    return tuple(items)


def _extends(data: dict | None, need) -> Extends | None:
    if not data:
        return None
    return Extends(
        target=str(need(data, "target", "extends")),
        path=str(need(data, "path", "extends")),
        commit=data.get("commit"),
        tree_sha256=data.get("tree_sha256"),
        repo=data.get("repo"),
    )


def _operations(items, need) -> tuple[Operation, ...]:
    operations = []
    for i, op in enumerate(items):
        action = str(op.get("action", "add"))
        if action not in ACTIONS:
            raise ManifestError(f"operations[{i}]: action {action!r} is not one of {ACTIONS}")
        target = op.get("replaces") or op.get("alongside") or op.get("disables")
        if action != "add" and not target:
            key = {"replace": "replaces", "alternative": "alongside", "disable": "disables"}[action]
            raise ManifestError(f"operations[{i}]: a {action} needs {key!r}, the base operation it acts on")
        if action == "disable" and not op.get("reason"):
            raise ManifestError(f"operations[{i}]: a disable needs a reason")
        if action in ("add", "replace", "alternative") and not op.get("unit"):
            raise ManifestError(f"operations[{i}]: an {action} must name the unit that runs it")
        name = str(need(op, "name", f"operations[{i}]")) if action != "disable" else str(op.get("name", target))
        operations.append(Operation(name, action, op.get("unit"), target, str(op.get("summary", ""))))
    names = [o.name for o in operations]
    if len(set(names)) != len(names):
        raise ManifestError("operation names must be unique")
    return tuple(operations)


def _kernels(raw: dict, need) -> Manifest:
    """A kernel library: kernels on units, each with an ABI. No dialect chain."""
    kernels = tuple(
        Kernel(
            str(need(k, "name", f"kernels[{i}]")),
            str(need(k, "unit", f"kernels[{i}]")),
            str(need(k, "abi", f"kernels[{i}]")),
            str(need(k, "path", f"kernels[{i}]")),
        )  # fmt: skip
        for i, k in enumerate(need(raw, "kernels", "manifest"))
    )
    if not kernels:
        raise ManifestError("a kernels repository must list at least one kernel")
    units = tuple(str(u["name"]) for u in raw.get("units", ()))
    for k in kernels:
        if units and k.unit not in units:
            raise ManifestError(f"kernel {k.name}: unit {k.unit!r} is not declared in units")
    return Manifest(
        target=str(need(raw, "target", "manifest")),
        flavor=str(raw.get("flavor", "cpp")),
        input="",
        dialects=(),
        conversions=(),
        pipeline="",
        compile=(),
        kind="kernels",
        accepts=(),
        units=units,
        kernels=kernels,
        raw=raw,
    )


def _check_chain(m: Manifest) -> None:
    steps = list(zip(m.chain, m.chain[1:], strict=False))
    declared = [(c.source, c.target) for c in m.conversions]
    missing = [f"{a} -> {b}" for a, b in steps if (a, b) not in declared]
    extra = [f"{a} -> {b}" for a, b in declared if (a, b) not in steps]
    if missing or extra:
        detail = (f"missing {', '.join(missing)}" if missing else "") + (
            f"{'; ' if missing else ''}not on the chain {', '.join(extra)}" if extra else ""
        )
        raise ManifestError(f"conversions must be exactly {' -> '.join(m.chain)}: {detail}")
