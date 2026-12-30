"""Create a new ``merlin.oot`` repository for a target, in either flavor.

The scaffold fixes the structure and the compiler driver. A design supplies the
machine dialect and supported virtual tile operations. The design-derived
interface scaffold imports typed tiles. Physical lowering requires backend code.

    merlin oot new --target npu --flavor xdsl --levels tile,isa out/oot/npu-mlir
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from merlin.oot.repository import image_receipt, pass_registry
from merlin.oot.repository.forms import DIRECT_CONVOLUTION, accepts_form, parse_form
from merlin.oot.repository.manifest import (
    DEVICE_IMAGE,
    FLAVORS,
    PLACED,
    PLACED_INPUTS,
    SHARED_COMMANDS,
    INPUT,
    INPUTS,
    MANIFEST,
    OUTPUT,
    PREPARED,
    SCHEMA,
    TARGET_PIPELINE,
    load,
    parse,
)


def _camel(*words: str) -> str:
    return "".join(part.capitalize() for w in words for part in w.split("_"))


COMPILE = ["{python}", "tools/compile.py", "{input}", "--out", "{out}", "--context", "{context}"]


#: Levels that Merlin defines and checks itself. A design gets one when the planner admits it: today one of three does.
SHARED_LEVELS = {"commands": SHARED_COMMANDS}


def manifest_for(
    target: str, flavor: str, levels: list[str], *, base: dict | None = None, unit: str | None = None,
    input: str = PREPARED,
    output: str = OUTPUT,
) -> dict:
    chain = [INPUT, *levels]
    if output == OUTPUT:
        chain.append(OUTPUT)
    names = {level: SHARED_LEVELS.get(level) or f"{target}_{level}" for level in levels}
    conversions = []
    for a, b in zip(chain, chain[1:], strict=False):
        verb = "convert" if a == INPUT or b == OUTPUT else "lower"
        src = "input" if a == INPUT else names[a].replace("_", "-")
        dst = "llvm" if b == OUTPUT else names[b].replace("_", "-")
        conversions.append({"from": a, "to": b, "path": f"conversion/{a}_to_{b}", "pass": f"{verb}-{src}-to-{dst}"})
    if flavor == "xdsl":
        compiler = {"build": [], "compile": list(COMPILE)}
    else:
        compiler = {
            "build": ["sh", "-c", "cmake -G Ninja -S . -B build -DMLIR_DIR=$MLIR_DIR && cmake --build build"],
            "compile": list(COMPILE),
        }
    raw = {
        "schema": SCHEMA,
        "target": target,
        "kind": "compiler",
        "flavor": flavor,
        "input": input,
        "dialects": [
            {
                "level": level,
                "name": names[level],
                "path": f"dialect/{level}",
                "summary": "TODO: what this level models",
            }
            for level in levels
        ],
        "conversions": conversions,
        "target_pipeline": TARGET_PIPELINE,
        "compiler": compiler,
    }
    if input in PLACED_INPUTS:
        raw["accepts"] = ["dispatch"]
    if output != OUTPUT:
        raw["output"] = output
    if base is not None:
        unit = unit or f"{target}_unit"
        # The base must handle what the extension leaves.
        raw["accepts"] = ["dispatch", "dispatch_bias"] if input in PLACED_INPUTS else ["matmul", "matmul_bias"]
        raw["extends"] = base
        raw["units"] = [{"name": unit, "summary": "TODO: the hardware unit this SoC adds"}]
        raw["operations"] = [
            {"name": f"{target}.matmul_i8", "action": "add", "unit": unit,
             "summary": "int8 x int8 -> i32 matrix products, claimed for the unit; everything else stays with the base"}
        ]  # fmt: skip
    return raw


def legal_tile_mappings(design, *, exclude_hw_ctrl=None):
    """Typed mappings permitted by the selected instruction policy."""
    from merlin.contracts.dialects.virtual import virtual_tile_signatures
    from merlin.contracts.isa.policy import forbidden, instruction_uses, restrictions

    blocked = (set(forbidden(design)) if exclude_hw_ctrl is None else
               {r.instruction for r in restrictions(design, exclude_hw_ctrl=exclude_hw_ctrl)})
    return sorted(name for name in virtual_tile_signatures(design)
                  if blocked.isdisjoint(instruction_uses(design, name)))


def create(
    dest: Path,
    *,
    target: str,
    flavor: str,
    levels: list[str] | None,
    base: Path | None = None,
    base_commit: str | None = None,
    unit: str | None = None,
    design: Path | None = None,
    input: str = PREPARED,
    accepts: tuple[str, ...] = (),
    dispatch_schedules: tuple[str, ...] = (),
    author_lowering: bool = False,
    host_compilation: str | None = None,
    outlined_dispatches: bool = False,
    tile_mappings: tuple[str, ...] | None = None,
    exclude_hw_ctrl: bool | None = None,
    split_pipeline: bool = False,
    output: str = OUTPUT,
    output_tile_only: bool = False,
    library_passes: bool = False,
) -> list[Path]:
    """Write a new repository at ``dest`` (which must not exist). Returns the files written.

    Pass ``levels=None`` to declare only levels generated from ``design``. With
    explicit levels, any level without generated definitions is a starter stub.
    Pass ``author_lowering=True`` to leave all conversion entry points unimplemented.
    Fresh xDSL interface compilers use the common host lowering unless explicitly overridden.
    Pass ``tile_mappings`` to admit only a backend-supported subset of the design's
    legal tile mappings. The dialect still describes the design's full vocabulary.
    Select ``output="device_image"`` to end the chain at the target ISA and
    provide a device encoder instead of a conversion to LLVM.
    ``library_passes`` starts a commands compiler with the checked library passes in its pipeline.
    ``output_tile_only`` starts a dense commands compiler with one output tile
    per block, for an untuned scheduling comparator.

    With ``base``, the new repository extends that repository: the base is copied to
    ``base/<base target>-mlir/`` and pinned by commit (its git HEAD, or ``base_commit``)
    and content digest, and the manifest declares one unit and one claimed operation.
    """
    if flavor not in FLAVORS:
        raise ValueError(f"flavor {flavor!r} is not one of {FLAVORS}")
    if input not in INPUTS:
        raise ValueError(f"input {input!r} is not one of {INPUTS}")
    if split_pipeline and input not in PLACED_INPUTS:
        raise ValueError("a shared pipeline and placement policy require placed input")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"{dest} is not empty")
    if levels is None and design is None:
        raise ValueError("automatic dialect levels require a design")
    if levels and "commands" in levels:
        host_compilation, outlined_dispatches = "merlin", True
    if output_tile_only and (not levels or "commands" not in levels or design is None or author_lowering or base):
        raise ValueError("output_tile_only requires a standalone, generated commands compiler")
    if author_lowering and base is not None:
        raise ValueError("author-lowering scaffolds cannot inherit a compiler")
    if output == DEVICE_IMAGE and (input not in PLACED_INPUTS or base is not None or flavor != "xdsl"):
        raise ValueError("the device image scaffold requires a standalone xDSL compiler with placed input")
    generated = {}
    schemes = SCHEMES
    if design is not None:
        from merlin.contracts import load_design
        from merlin.contracts.dialects.machine import machine_files
        from .scheme_contracts import design_schemes

        spec = load_design(design)
        if spec.name != target or flavor != "xdsl" or (levels is not None and "isa" not in levels):
            raise ValueError("the design needs a matching target and an xDSL isa level")
        schemes = design_schemes(spec)
        generated = machine_files(spec)
        if levels is None:
            levels = ["tile", "isa"] if "dialect/tile/tile.py" in generated else ["isa"]
        if "tile" not in levels:
            generated = {p: text for p, text in generated.items() if not p.startswith(("dialect/tile/", "tests/tile/")) and p != "tools/run_tile.py"}
        elif "dialect/tile/tile.py" in generated:
            generated["dialect/tile/__init__.py"] = f"from .tile import Tile as {_camel(target, 'tile')}\n"
        generated["dialect/isa/__init__.py"] = f"from .machine import Machine as {_camel(target, 'isa')}\n"
    base_manifest = None
    pin = None
    if base is not None:
        base_manifest = load(base)
        if base_manifest.flavor != flavor:
            raise ValueError(f"the base is a {base_manifest.flavor} repository; an extension must use the same flavor")
        pin = vendor(base, dest, commit=base_commit)
    raw = manifest_for(target, flavor, levels, base=pin, unit=unit, input=input, output=output)
    if "commands" in levels and design is not None and not (author_lowering or accepts or output_tile_only):
        accepts, dispatch_schedules = command_forms(spec), dispatch_schedules or (DIRECT_CONVOLUTION,)
    if accepts:
        raw["accepts"] = list(accepts)
    if host_compilation is None:
        host_compilation = ("merlin" if output == OUTPUT and author_lowering
                            and input in PLACED_INPUTS and flavor == "xdsl" else "backend")
    if host_compilation != "backend":
        if flavor != "xdsl":
            raise ValueError("the generated host graph driver requires xDSL")
        raw["host_compilation"] = host_compilation
    if dispatch_schedules:
        raw["dispatch_schedules"] = list(dispatch_schedules)
    if outlined_dispatches:
        raw["outlined_dispatches"] = True
    if input in PLACED_INPUTS and "dialect/tile/tile.py" in generated:
        mappings = legal_tile_mappings(spec, exclude_hw_ctrl=exclude_hw_ctrl)
        if tile_mappings is not None:
            if (not tile_mappings or len(set(tile_mappings)) != len(tile_mappings)
                    or not set(tile_mappings) <= set(mappings)):
                raise ValueError("tile_mappings must select distinct legal design mappings")
            mappings = sorted(tile_mappings)
        if mappings:
            raw_dispatch = _raw_products(spec, mappings)
            if not accepts and base is None and not raw_dispatch:
                # The implicit raw product has an INT32 exit. A tile may use an
                # integer encoding while producing a different numerical type.
                raw["accepts"] = []
            if "dispatch_tile" not in raw["accepts"]:
                raw["accepts"].append("dispatch_tile")
            raw["tile_mappings"] = mappings
            if base is None and levels[0] == "tile" and not author_lowering:
                generated.update(_tile_import(spec, mappings, raw_dispatch))
    elif tile_mappings is not None:
        raise ValueError("tile_mappings requires a generated tile dialect and placed compiler input")
    if design is not None and author_lowering and raw.get("outlined_dispatches", input == PLACED):
        from .forms import legal_regions

        if rows := legal_regions(spec):
            raw["accepts"].append("dispatch_region")
            raw["region_mappings"] = rows
    if "commands" in levels:
        if design is None or levels != ["commands", "isa"] or input not in PLACED_INPUTS or output != OUTPUT:
            raise ValueError("the commands level comes with a design, placed input and the levels commands, isa")
        if not author_lowering:
            from merlin.compiler.lower.device_commands import admit, admit_form

            admit(spec)
            if unsupported := [form for form in raw["accepts"] if not accepts_form(command_forms(spec), form)]:
                raise ValueError(f"generated commands compiler cannot lower {', '.join(sorted(unsupported))}")
            for form in raw["accepts"]:
                admit_form(spec, parse_form(form))
            generated.update(_command_lowering(spec, output_tile_only=output_tile_only))
    for dialect in raw["dialects"]:
        if dialect["level"] == "commands":
            dialect["summary"] = "Counted loops over loads, products and stores, defined and checked by Merlin."
        if dialect["level"] == "isa" and "dialect/isa/machine.py" in generated:
            dialect["summary"] = "Instruction encodings, operand constraints and verifier rules derived from isa.py."
        if dialect["level"] == "tile" and "dialect/tile/tile.py" in generated:
            dialect["summary"] = "Typed tile computations with executable semantics derived from the design contract."
    manifest = parse(raw)  # the scaffold's own manifest must be valid
    files: dict[str, str] = {
        MANIFEST: json.dumps(raw, indent=2) + "\n",
        "README.md": _readme(raw, split_pipeline=split_pipeline),
        ".gitignore": "build/\nout/\n__pycache__/\n*.egg-info/\n",
        TARGET_PIPELINE: _json({"schema": "merlin.oot.pipeline", "passes": [
            {"name": name.replace("_", "-"), "after": "commands", "library": f"dense.{name}"}
            for name in (DEFAULT_PASSES if library_passes and "commands" in levels else ())]}),
        "global-opt/fusion/README.md": FUSION,
        "dialect/transforms/README.md": PASSES,
        "global-opt/heuristics/README.md": HEURISTICS,
        "global-opt/heuristics/knobs.json": _json({"schema": "merlin.oot.knobs", "knobs": [], "values": {}}),
        "global-opt/quantization/README.md": QUANTIZATION,
        "global-opt/quantization/schemes.json": _json(schemes),
        "experiment/README.md": EXPERIMENT,
        "tests/README.md": TESTS,
    }
    if manifest.host_compilation == "merlin":
        files["README.md"] += (
            "\n## Host compilation\n\n"
            "For placed input, return the emitted routine names from `device_symbols(context)`. "
            "Merlin builds the typed calls, lowers standard host operations and links the entry. "
            "Use a custom host graph for a different ABI or grouped dispatches.\n"
        )
    if manifest.output == DEVICE_IMAGE:
        files["README.md"] += (
            "\n## Device image\n\n"
            "Implement `emit_image(machine, context)` in the final conversion. Return the binary bytes, "
            "the ABI object, and the encoding metadata, which `tools/_image.py` describes. The generated driver "
            "writes `program.bin` and its receipt. Provide the execution adapter in `runtime/device-image.json`.\n"
        )
    if manifest.outlined_dispatches:
        files["README.md"] += (
            "\n## Placed input\n\n"
            "The host calls private tensor functions marked with `merlin.placement`. "
            "Read their standard MLIR bodies and lower the selected computations through the target dialects. "
            "Preserve the live operands and results when connecting the device routines to the host.\n"
            "\nThe compile context's `dispatches` lists the verified window geometry, projections and retained "
            "operands in entry order. Return one defined LLVM function name per stringified "
            "dispatch index. Merlin verifies the host graph against the program schedule.\n"
        )
    if manifest.output == OUTPUT and design is not None and (host := spec.software.get("host")):
        flags = ",".join(f"+{name}" for name in host["extensions"])
        files["runtime/host.json"] = _json({"object_flags": [f"-mattr={flags}"]})
    if design is not None:
        files["global-opt/quantization/README.md"] = DERIVED_QUANTIZATION
        files["tests/README.md"] += (
            "\nRun the generated machine checks with `python -m pytest tests/machine`. "
            "Set `MACHINE_OPT` to the native machine verifier to cross-check encodings.\n"
            "\nGenerate the mathematical witnesses and replay tests with "
            "`merlin design capsules SPEC --oot .`. The index is written to `tests/capsules/README.md`.\n"
        )
    if input in PLACED_INPUTS:
        plan = deepcopy(PLAN)
        if raw.get("dispatch_schedules"):  # a gathered product would copy every window on the host first
            plan["placement"]["automatic"]["fusion"] = {"prefer": list(raw["dispatch_schedules"])}
        if split_pipeline:
            from .hooks import GLOBAL_PIPELINE, GLOBAL_PIPELINE_SCHEMA, PLACEMENT_POLICY, PLACEMENT_POLICY_SCHEMA

            files[GLOBAL_PIPELINE] = _json({"schema": GLOBAL_PIPELINE_SCHEMA, "passes": plan["transforms"]})
            files[PLACEMENT_POLICY] = _json({"schema": PLACEMENT_POLICY_SCHEMA, "placement": plan["placement"],
                                             "why": plan["why"]})
        else:
            files["global-opt/plan.json"] = _json(plan)
    if split_pipeline:
        for name in ("global-opt/fusion/README.md", "dialect/transforms/README.md"):
            files[name] = files[name].replace("`../plan.json`", "`policy.json`").replace(
                "`global-opt/plan.json`", "`global-opt/pipeline.json` and `global-opt/fusion/policy.json`",
            )
    files.update(_xdsl(target, manifest) if flavor == "xdsl" else _cpp(target, manifest, base_manifest, pin))
    if generated:
        files["pyproject.toml"] += (
            f'\n[tool.setuptools.package-data]\n"{target}_mlir.dialect.isa" = ["machine.json"]\n'
        )
    files.update(generated)
    written = []
    for rel, text in files.items():
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        written.append(path)
    return written


#: The dispatch forms a generated commands compiler lowers, as products and as convolutions.
COMMAND_FORMS = ("dispatch", "dispatch_bias", "dispatch_scales", "dispatch_relu_scales", "dispatch_bias_scales", "dispatch_bias_relu_scales")


def command_forms(design):
    """The dispatch forms a generated commands compiler lowers for ``design``."""
    from merlin.contracts.numerics.elementwise import whole_tensors_only

    return (*COMMAND_FORMS, *(("dispatch_elementwise",) if whole_tensors_only(design) else ()))


#: Library passes a commands compiler starts with, in order. Merlin checks the program after each one.
DEFAULT_PASSES = ("reuse_operands", "reuse_array", "widen_loads", "overlap_loads")

#: The library files a generated ``commands`` compiler reads while it compiles, under ``lib/transformations``.
#: A run with ``compiler_profile: planner`` can read these and no other library file.
PLANNER_SOURCES = tuple(f"target/{name}.py" for name in (
    "__init__",
    *(f"common/{name}" for name in (
        "__init__", "library_sources", "loops/__init__", "loops/completion_events", "loops/configuration",
        "loops/scf_commands", "pipeline/__init__", "pipeline/fusion_contracts", "pipeline/program_contracts",
        "pipeline/program_limits", "pipeline/row_contracts", "pipeline/selected_contracts",
        "pipeline/spill_contracts", "pipeline/storage_contracts", "storage/__init__", "storage/spills",
        "storage/temporaries")),
    *(f"systolic/{name}" for name in (
        "__init__", "planning", "dense/__init__", "dense/compact", "dense/contracts", "dense/products",
        "dense/source", "dense/windows", "elementwise/__init__", "elementwise/fusion", "elementwise/pools",
        "elementwise/sums",
        "elementwise/row_softmax_checks")),
))


def _command_lowering(spec, *, output_tile_only=False):
    """Conversions from a placed program to device LLVM through the shared ``commands`` level."""
    machine = "from ...dialect.isa import machine\n"
    design = f'load_design(Path(context["designs"][{spec.name!r}]))'
    policy = ", output_tile_only=True" if output_tile_only else ""
    return {
        "dialect/commands/__init__.py": COMMANDS_LEVEL,
        "conversion/input_to_commands/__init__.py": f'''"""Cut each matrix product into blocks that fit the unit's memories (``merlin_commands``)."""

from pathlib import Path

from merlin.compiler.target.systolic.dense.products import plan_dispatches
from merlin.contracts import load_design

PASS = "convert-input-to-merlin-commands"


def convert_with_context(text: str, context: dict) -> str:
    return plan_dispatches(text, {design}, context["dispatches"]{policy})
''',
        "conversion/commands_to_isa/__init__.py": f'''"""Replace each command with the {spec.name}_isa operations the design describes for it."""

from pathlib import Path

from merlin.compiler.lower.machine_level import to_machine
from merlin.contracts import load_design

{machine}
PASS = "lower-merlin-commands-to-{spec.name}-isa"


def convert_with_context(text: str, context: dict) -> str:
    return to_machine(text, {design}, machine)
''',
        "conversion/isa_to_llvm/__init__.py": f'''"""Emit the encoded instructions, and connect the host program to the device routines."""

from merlin.compiler.lower.machine_level import encode_issues, lower_scalar

{machine}
PASS = "convert-{spec.name}-isa-to-llvm"


def convert(text: str) -> str:
    return lower_scalar(*encode_issues(text, machine))


def device_symbols(context: dict) -> dict[str, str]:
    return {{str(row["index"]): f"{spec.name}_device_{{row['index']}}" for row in context["dispatches"]}}
''',
    }


def _raw_products(spec, mappings):
    from merlin.contracts.dialects.virtual import virtual_tile_signatures
    from merlin.contracts.numerics.arithmetic import bounded_signed_dot

    signatures = virtual_tile_signatures(spec)
    return tuple(name for name in mappings
                 if signatures[name].element == "i8" and signatures[name].result == "i32"
                 and not signatures[name].transposed and bounded_signed_dot(spec, name, 1))


def _tile_import(spec, mappings, raw_dispatch):
    from merlin.compiler.interface.tiles import contract_digest
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    contracts = {name: contract_digest(spec, name) for name in mappings}
    signatures = virtual_tile_signatures(spec)
    seeded_mappings = [name for name, signature in signatures.items() if signature.seeded]
    resident_weights = []
    for name in mappings:
        row = spec.software["mappings"][name]
        roles = {stage["role"] for stage in row["stages"]}
        if (row["weight_slots"] and "load_weights" in roles) or "rhs" in row.get("retained_inputs", ()):
            resident_weights.append(name)
    path = "conversion/input_to_tile"
    return {
        f"{path}/importer.py": Path(__file__).with_name("tile_import.py").read_text(),
        f"{path}/__init__.py": f'''"""Preserve verified Merlin tile computations in the target's virtual dialect."""

from ...dialect.tile.tile import Tile
from .importer import import_tiles

CONTRACTS = {contracts!r}
RESIDENT_WEIGHTS = {tuple(resident_weights)!r}
SEEDED_MAPPINGS = {tuple(seeded_mappings)!r}
RAW_DISPATCH_MAPPINGS = {raw_dispatch!r}


def convert(text: str) -> str:
    return import_tiles(text, tile=Tile, target={spec.name!r}, design_sha256={spec.sha256!r},
                        contracts=CONTRACTS, resident_weights=RESIDENT_WEIGHTS, seeded_mappings=SEEDED_MAPPINGS,
                        raw_dispatch_mappings=RAW_DISPATCH_MAPPINGS)
''',
    }


def vendor(base: Path, dest: Path, *, commit: str | None = None) -> dict:
    """Copy ``base`` to ``dest/base/<target>-mlir`` and return the ``extends`` pin for it."""
    import shutil
    import subprocess

    from merlin.oot.repository.composition import base_digest

    target = load(base).target
    path = f"base/{target}-mlir"
    if commit is None and (base / ".git").exists():
        proc = subprocess.run(["git", "-C", str(base), "rev-parse", "HEAD"], capture_output=True, text=True)
        commit = proc.stdout.strip() or None
    if commit is None:
        raise ValueError(f"cannot pin {base}: it is not a git checkout; pass the commit it was taken from")
    repo = None
    if (base / ".git").exists():
        proc = subprocess.run(["git", "-C", str(base), "remote", "get-url", "origin"], capture_output=True, text=True)
        repo = proc.stdout.strip() or None
    copy = dest / path
    shutil.copytree(base, copy, ignore=shutil.ignore_patterns(".git", "build", "out", "__pycache__"))
    (copy / "SOURCE.json").write_text(json.dumps({"commit": commit, "repo": repo or str(base)}, indent=2) + "\n")
    return {
        "target": target,
        "path": path,
        "commit": commit,
        "tree_sha256": base_digest(copy),
        "repo": repo or str(base),
    }


# ---- shared text ------------------------------------------------------------------------------

def _json(value: dict) -> str:
    return json.dumps(value, indent=2) + "\n"


# The recipes a fresh compiler claims: static symmetric int8 with an int32 accumulator. Narrow or widen
# it to what the compiler implements; Merlin refuses a bundle whose recipe falls outside it.
SCHEMES = {
    "schema": "merlin.oot.quantization",
    "recipes": ["quant_recipe"],
    "activation": {"dtype": ["int8"], "granularity": ["tensor"], "mode": ["static"], "symmetric": [True]},
    "weight": {"dtype": ["int8"], "granularity": ["tensor", "channel"], "mode": ["static"], "symmetric": [True]},
    "accumulator_dtype": ["int32"],
    "bias_domain": ["accumulator", "float"],
    "families": ["contraction"],
}
PLAN = {"schema": "merlin.plan", "transforms": [],
        "placement": {"prefer": "largest", "automatic": {"priority": "device_first", "unmatched": "default"}},
        "why": "scaffold default: no library transforms; each site takes its largest legal region"}

FUSION = """# Fusion

Which operations a dispatch absorbs is not decided here. Merlin decides what is legal
(from the design description) and `../plan.json` chooses among the legal alternatives
(`placement`: `prefer`, per-site `sites`, `shared_operands`). The manifest's `accepts`
lists the dispatch forms this compiler lowers (`dispatch`, `dispatch_bias_relu_scale`,
...); Merlin refuses to hand it any other form. Without a form that scales,
the device returns i32 and the host scales, clamps and narrows every element. `scale` has
one factor. `scales` has one per group of output columns, given in the contract as
`{"columns": c, "values": [...]}`. List `dispatch_bias_scales` and `dispatch_bias_relu_scales`
with the `direct_convolution` schedule to finish convolutions on the device.
A direct window must read the original image through the dispatch ABI. Materializing
a patch on the host and loading its address fails the direct-window proof.
A raw rank-three contraction needs `dispatch_batched` even with a singleton batch.
Accept a form only once the lowering and its numerical witnesses are ready.

On prepared input, read the dispatch_search member of MERLIN_DISPATCH_CANDIDATES.
It lists local exact covers, representative comparison classes, SSA boundaries, and
readout refusals. The device-first queue prefers more covered device operations
and then fewer dispatches. Recheck discovery after changing the input. For interface input,
merlin lower --auto-dispatch writes dispatch-search.json and a replayable selected-plan.json.
Use --dispatch-runner to measure alternative placements on a whole program.

A prepared experiment can retain its input-bound catalog below experiment/dispatch/.
Use merlin oot dispatch REPO NAME --design SPEC --publish BUNDLE to create it.
Run the same command without --publish to list choices. Supply --choice and
--out to replay a choice, or --runner and --out to compare checked alternatives.
The catalog records the source bundle and design hashes. Use the saved plan only
on that input. Apply a fresh search when a graph rewrite changes the legal regions.

Keep the production decision in `global-opt/plan.json`. Set
`placement.automatic.fusion.prefer` to an ordered list of supported modes and
use `min_products`, `max_products` and `min_reused_weight_bytes` to constrain grouping.
`max_concat_bytes` caps logical input packing per group before bufferization.
Merlin applies those rules to newly discovered regions on each input. Publish
input-bound replay receipts as experiment evidence. Use `merlin oot dispatch
--policy PLAN --rv64-runner` to qualify the reusable plan before release.

This directory documents how the compiler lowers each accepted form: where the bias is
preloaded, how the `relu` and `scale` epilogue map onto the unit's output path, and what
it does with `resident` operands. Nothing here may depend on a model, case or test name.
"""
PASSES = """# Target dialect transformations

Declare each pass in `pipeline.json` with `name` and `after`. The `after` value
names the dialect level whose IR the pass consumes. For example, a `tile` pass
runs after `input_to_tile` and before `tile_to_isa`. Passes at the same level run
in list order. For xDSL, supply a `module` in `passes/` that exposes `run(text)`,
a `transform` filename in `passes/` with an upstream MLIR named sequence, or
`library` with the id of a library entry over program text, which needs no file here.
An xDSL pass can also register in its own package. Put `run(text)` or
`run_with_context(text, context)` in `passes/<module>/__init__.py`. Place
`{"name": "my-pass", "after": "isa", "order": 10}` in the adjacent `pass.json`
using a level from this compiler. These passes follow the explicit list at each
level, sorted by order then module. Register a pass only once.
For an alternative xDSL conversion, add `rules/<name>.py` under that conversion.
Its `try_convert(text, context)` returns the entire next IR or `None` to decline.
Rules run in module name order until one accepts. If all decline, the original
conversion runs. Never drop unmatched operations or suppress compiler errors.
For C++, register the pass in the driver's optimizer. The compile receipt
records the executed pass and conversion names in order.

Merlin runs the shared transformations, fusion and dispatch selection specified
by `global-opt/plan.json` before giving the placed program to the target compiler.
"""
HEURISTICS = """# Heuristics

Cost models and selection rules (tile sizes, loop orders, placement) and the
facts they come from (design description, RTL facts, measurements). Each rule
states its inputs; none may select behavior by model or case name.

Every tunable value is a knob in `knobs.json` (`merlin.oot.knobs`): `name`, `type`
(`int`, `float`, `bool`, `str`), `default`, `facts` (what the value rests on), optional
`values` or `min`/`max`, and the selected `values`. Merlin checks each value against its
domain, hands the resolved values to the driver in `{context}`, and requires the driver
to report them in `compile.json` `knobs`.
"""
DERIVED_QUANTIZATION = """# Quantization

Merlin derives [the admissible numerical contracts](schemes.json) from operand formats,
reduction order, tile mappings, readout bindings and workload quantization policies.
Each entry pins the arithmetic, including the paired ranges and the order of
rounding and saturation. Capture-only settings such as calibration count and
observer epsilon may vary because the compiler consumes explicit scales.

When a bundle contains a recipe, Merlin compares it with these contracts before
handing the recipe to the OOT compiler. Admission checks input compatibility.
The compiler must also implement the corresponding lowering. Run `merlin design
capsules SPEC --oot .` to produce TorchAO and numerical witnesses for supported mappings.
"""
QUANTIZATION = """# Quantization

## Source
Which inputs were quantized and how: the model2MLIR bundle, its `recipe.json`
(path and sha256), and the torchao version recorded in the bundle. The recipe is
chosen by model2MLIR, never here.

`schemes.json` (`merlin.oot.quantization`) lists the recipes this compiler
consumes, as allowed values per recipe field (`activation`, `weight`,
`accumulator_dtype`, `bias_domain`, `families`, `epilogue`, `dynamic`). Merlin
refuses a bundle whose recipe is outside them before lowering or qualifying, and
hands an admitted recipe to the driver in `{context}` (`quantization`).

## Scheme
Activations and weights: dtype, granularity (tensor / channel / block), symmetric
or not, observer, value range, calibration samples, bias handling.

## How this compiler consumes it
Where scales and zero points are read, where requantization happens, its rounding
and saturation, and which combinations the compiler refuses.

## Limits
Schemes this compiler does not support yet.
"""
EXPERIMENT = """# Experiment records

Merlin writes this directory for every version of the compiler: `REPORT.md` (what
happened) and `reproduce.json` (every input needed to repeat the run: repository
commits, task, grader, level and tools, model, effort, budget). Do not edit it.
"""
TESTS = """# Tests

Add a test for each implemented conversion using input IR and expected output IR.
Run end-to-end compilation tests once the full conversion chain is implemented.
"""


def _readme(raw: dict, *, split_pipeline=False) -> str:
    levels = "\n".join(f"| `{d['level']}` | `{d['name']}` | {d['summary']} |" for d in raw["dialects"])
    chain = " -> ".join([INPUT, *(d["level"] for d in raw["dialects"]), raw.get("output", OUTPUT)])
    fusion = ""
    if raw["input"] in PLACED_INPUTS:
        fusion = (
            " Merlin reads the shared pass order from `global-opt/pipeline.json` and the placement policy from"
            " `global-opt/fusion/policy.json`." if split_pipeline else
            " Merlin reads transform and fusion selections from `global-opt/plan.json` for this interface input."
        )
    virtual = ""
    if raw.get("tile_mappings") and "extends" not in raw and raw["dialects"][0]["level"] == "tile":
        virtual = """
The generated [tile importer](conversion/input_to_tile/__init__.py) checks the
design and mapping hashes and translates bound tile computations
operations to the generated virtual dialect. Run
`merlin oot compile . INTERFACE --through tile --out DIR` for the virtual IR
receipt. Run `python tools/run_tile.py --help` for the raw buffer options.
Residency metadata records a request for a later stage. Tile-to-ISA, scheduling
and code generation need a physical backend.
"""
    return f"""# {raw["target"]}-mlir

Merlin out-of-tree compiler starter for {raw["target"]} ({raw["flavor"]} flavor, `merlin.oot`).

## Dialect levels

| level | dialect | models |
| --- | --- | --- |
{levels}

## Conversion chain

`{chain}`

The generated driver calls each step in `conversion/<from>_to_<to>/`. The starter
provides conversion entry points. The backend author or agent implements and tests
the rewrites before running end-to-end compilation.
{virtual}

## Global optimization

The OOT driver reads [its target dialect pipeline](dialect/transforms/pipeline.json). Merlin reads
[heuristic knobs](global-opt/heuristics/knobs.json) and [quantization schemes](global-opt/quantization/schemes.json).{fusion}
See `docs/07-out-of-tree-compilers/README.md` in the Merlin checkout for the integration contract.

## Build and compile

The [OOT manifest](merlin-oot.json) records the build and compile commands.
"""


# ---- xdsl -------------------------------------------------------------------------------------

REPO_HELPER = '''"""Make a repository importable as ``<target>_mlir`` without installing it.

``dialect/``, ``conversion/`` and ``global-opt/`` become ``<target>_mlir.dialect``,
``.conversion`` and ``.global_opt``, the same names ``pyproject.toml`` installs. A
composed repository installs its base the same way, under the base's own name.
"""

import importlib
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def install(root=ROOT, target=None):
    import json

    root = Path(root)
    target = target or json.loads((root / "merlin-oot.json").read_text())["target"]
    package = f"{{target}}_mlir"
    if package in sys.modules:
        return package
    top = types.ModuleType(package)
    top.__path__ = []
    sys.modules[package] = top
    for name, directory in (("dialect", "dialect"), ("conversion", "conversion"), ("global_opt", "global-opt")):
        module = types.ModuleType(f"{{package}}.{{name}}")
        module.__path__ = [str(root / directory)]
        sys.modules[module.__name__] = module
        setattr(top, name, module)
    return package
'''

XDSL_DRIVER = '''"""The compiler driver Merlin runs: ``compile.py INPUT --out DIR``.

It runs each conversion, then the passes declared for its output dialect.
For a composed compiler it runs the base chain before the final conversion.
The final IR at each dialect level goes to ``DIR/ir/`` and the execution order
to ``DIR/compile.json``. Conversions expose ``convert(text)`` and passes
expose ``run(text)``.

When the last conversion also exposes ``emit(text: str, out: Path) -> str | None``,
its code generation, the driver calls it on the final IR and records the file it
wrote in ``out`` as the ``artifact`` (a RISC-V object or assembly defining ``forward``
with the ``merlin.c`` C signature), which ``merlin oot run`` links and executes.
An optional ``finalize(input, out, record)`` on that conversion binds backend-specific
evidence to the completed stage chain before the compile record is written.
For placed inputs with ``host_compilation: merlin``, implement ``device_symbols(context)``
in the final LLVM conversion. Return a dictionary mapping every stringified dispatch
index to a distinct emitted function. Merlin constructs the host calls, layout
adapters and specialization evidence from the checked placement and schedule.
For device routines, derive temporary sizes from the IR. Use caller-owned buffers
or bounded local storage. Heap calls depend on external allocator state, which
whole-program verification cannot assume is private. End device use before
releasing or reusing a buffer. Shared static scratch requires serialized calls.
Custom ABIs and grouped calls use ``host_graph_with_context(source, device_llvm, context)``
instead, returning host MLIR, specialized bindings and optional program bindings and groups.
Use ``--through tile`` to produce only the checked virtual tile stage.
"""

import argparse
import copy
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo  # noqa: E402


def plan(root: Path) -> list:
    """(kind, package, entry) in run order, across this repository and its bases."""
    manifest = json.loads((root / "merlin-oot.json").read_text())
    package = _repo.install(root, manifest["target"])
    staged = "target_pipeline" in manifest
    pipeline = manifest["target_pipeline"] if staged else manifest["global_opt"]["pipeline"]
    namespace = "dialect.transforms.passes" if staged else "global_opt.passes"
    passes = []
    import _passes

    rows = json.loads((root / pipeline).read_text())["passes"]
    for entry in _passes.entries(root / pipeline, rows) if staged else rows:
        execution = {"level": entry.get("after")}
        if "transform" in entry:
            execution["sequence_path"] = (root / pipeline).parent / "passes" / entry["transform"]
        passes.append(("pass", f"{package}.{namespace}", entry | execution))
    base = manifest.get("extends")
    steps = [] if staged else list(passes)
    for entry in manifest["conversions"]:
        if base and entry["to"] == "llvm":
            steps.extend(plan(root / base["path"]))
        rules = list(_passes.conversion_rules(root / entry["path"]))
        steps.append(("conversion", package, entry | {"rules": rules}))
        if staged:
            steps.extend(step for step in passes if step[2]["after"] == entry["to"])
    return steps


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=Path, help="merlin.oot.context: knobs, quantization recipe")
    parser.add_argument("--through", choices=("tile", "commands"), help="stop before instruction lowering")
    parser.add_argument("--resume-commands", help="continue from this checked command digest")
    args = parser.parse_args()
    manifest = json.loads((_repo.ROOT / "merlin-oot.json").read_text())
    if args.through == "tile" and (manifest.get("extends") or not manifest.get("tile_mappings")
                         or manifest["dialects"][0]["level"] != args.through):
        parser.error("--through tile requires a non-composed compiler with a typed input-to-tile stage")
    context = json.loads(args.context.read_text()) if args.context else {}
    steps = plan(_repo.ROOT)
    source = args.input.read_bytes()
    text = source.decode("utf-8")
    (args.out / "ir").mkdir(parents=True, exist_ok=True)
    passes, stages, pass_ir, left_out, unchanged = [], [], {}, {}, {}
    selected_rules = {}
    shared = {row["level"] for row in manifest["dialects"] if row["name"] == "merlin_commands"}
    if args.through == "commands" and (manifest.get("extends") or "commands" not in shared):
        parser.error("--through commands requires a shared command stage")
    design = context.get("designs", {}).get(manifest["target"])
    start = 0
    if args.resume_commands:
        import hashlib

        saved = json.loads((args.out / "compile.json").read_text())
        if args.through or saved.get("through") != "commands" or "commands" not in shared:
            parser.error("expected a stopped command compilation")
        stages, passes = saved["stages"], saved["passes"]
        selected_rules = saved.get("conversion_rules", {})
        start = len(passes)
        checkpoint = (args.out / stages[-1]["ir"]).resolve()
        if not checkpoint.is_relative_to(args.out.resolve()) or not 0 < start < len(steps):
            parser.error("invalid command checkpoint")
        data = checkpoint.read_bytes()
        if hashlib.sha256(data).hexdigest() != args.resume_commands:
            parser.error("command checkpoint changed")
        text = data.decode()
        pass_ir, left_out, unchanged = (saved.get(key, {}) for key in ("pass_ir", "left_out", "unchanged"))
    for index, (kind, package, entry) in enumerate(steps[start:], start=start + 1):
        if kind == "pass":
            before, refused = text, {}
            if "sequence_path" in entry:
                from merlin.compiler.schedule.transform import apply_sequence

                text = apply_sequence(text, entry["sequence_path"])
            elif "library" in entry:
                from merlin.compiler.target.common.entries import apply

                text = apply(entry["library"], text, design, why := {})
                if why:
                    unchanged[entry["name"]] = why
            else:
                from merlin.compiler.lower.target_pass import rewrite

                text = rewrite(importlib.import_module(f"{package}.{entry['module']}"), text, context, design, refused)
            if entry["level"] in shared:
                from merlin.compiler.lower.target_pass import keep_checked

                text = keep_checked(before, text, design, refused)
            if refused:
                left_out[entry["name"]] = refused
            if "library" in entry or "derived_from" in entry or entry["level"] in shared:  # Merlin checks both sides
                pass_ir[entry["name"]] = sides = {}
                for side, ir_text in (("before", before), ("after", text)):
                    sides[side] = f"ir/{index}-{side}.mlir"
                    (args.out / sides[side]).write_text(ir_text)
            passes.append(entry["name"])
            level = entry["level"]
        else:
            module = importlib.import_module(f"{package}.conversion.{Path(entry['path']).name}")
            for rule in entry["rules"]:
                alternative = importlib.import_module(f"{module.__name__}.rules.{rule}")
                result = alternative.try_convert(text, copy.deepcopy(context))
                if result is None:
                    continue
                if not isinstance(result, str) or not result.strip():
                    raise ValueError(f"{rule}.try_convert must return nonempty IR or None")
                text = result
                selected_rules[str(index)] = f"{entry['path']}/rules/{rule}.py"
                break
            else:
                convert_with_context = getattr(module, "convert_with_context", None)
                text = module.convert(text) if convert_with_context is None else convert_with_context(text, context)
            passes.append(entry["pass"])
            level = entry["to"]
        if level is None or (index < len(steps) and steps[index][0] == "pass"
                             and steps[index][2]["level"] == level):
            continue
        ir = f"ir/{index}-{level}.mlir"
        (args.out / ir).write_text(text)
        if level != "llvm" or index == len(steps):
            stages.append({"level": level, "ir": ir})
        if level == args.through:
            break
    if (manifest.get("output") == "device_image" and not args.through
            and manifest["target"] not in context.get("design_digests", {})):
        parser.error(f"--context has no design_digests of {manifest['target']}, which a device image needs: "
                     "give Merlin --design, or lower the program again")
    record = {"schema": "merlin.oot.compile", "stages": stages, "passes": passes,
              "knobs": context.get("knobs", {})}
    if selected_rules:
        record["conversion_rules"] = selected_rules
    if pass_ir:
        record["pass_ir"] = pass_ir
    if left_out:
        record["left_out"] = left_out  # what each pass wanted and Merlin refused, by routine
    if unchanged:
        record["unchanged"] = unchanged  # why a library pass, or a step of it, found nothing to do, by routine
    if args.through:
        record["through"] = args.through
        record["physical_residency_claimed"] = False
    elif manifest.get("output") == "device_image":
        import _image

        code, abi, metadata = module.emit_image(text, context)
        record.update(_image.publish(args.out, source, context["design_digests"][manifest["target"]],
                                     code=code, abi=abi, metadata=metadata))
    else:
        emit = getattr(module, "emit", None)  # the last step is this repository's conversion to LLVM
        artifact = emit(text, args.out) if emit is not None else None
        if artifact:
            record["artifact"] = artifact
        record["abi"] = "merlin.c"
        symbols = getattr(module, "device_symbols", None)
        if manifest.get("host_compilation") == "merlin" and symbols is not None:
            if hasattr(module, "host_graph") or hasattr(module, "host_graph_with_context"):
                raise ValueError("choose one host binding hook")
            record["device_symbols"] = symbols(context)
        elif manifest.get("host_compilation") == "merlin":
            graph = "host.graph.mlir"
            with_context = getattr(module, "host_graph_with_context", None)
            input_text = source.decode("utf-8")
            host = module.host_graph(input_text, text) if with_context is None else with_context(input_text, text, context)
            if isinstance(host, tuple):
                host, bindings, *optional = host
                if len(optional) > 2:
                    raise ValueError("host graph hook returned too many binding fields")
                record["dispatch_lowerings"] = bindings
                if optional:
                    record["program_bindings"] = optional[0]
                if len(optional) == 2:
                    record["dispatch_groups"] = optional[1]
            (args.out / graph).write_text(host)
            record["host_graph"] = graph
        finalize = getattr(module, "finalize", None)
        if finalize is not None:
            finalize(args.input, args.out, record)
    (args.out / "compile.json").write_text(json.dumps(record, indent=2) + "\\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

COMMANDS_LEVEL = '''"""The shared command level: counted loops over loads, products and stores.

Each device routine is one named module. Passes with ``"after": "commands"`` in
``dialect/transforms/pipeline.json`` rewrite its text:

    {"name": "wide-loads", "after": "commands", "library": "dense.widen_loads"}   a library pass
    {"name": "my-order", "after": "commands", "module": "my_order"}               passes/my_order.py: run(text)

Merlin replays every pass's result against the design, however the pass was written: each product
computed once, each tile within its memory, each transfer within the data mover's limits. A routine
that fails stays as it was before the pass, and ``left_out`` in ``compile.json`` says why. ``unchanged``
there says why a library pass found nothing to do.

A module can define ``steps(schedule)`` instead: the changes it wants, which Merlin makes one by one and
keeps when they are proved to issue the same commands (``merlin.compiler.schedule.commands.steps``).
"""
'''

# Final-stage instructions for backend authors.
CODEGEN = """ Return final LLVM dialect defining the merlin.c bare-pointer forward entry.
Merlin translates, links and executes it. For custom machine code implement emit(text, out)
to return the path of an object or assembly file inside out."""


def _xdsl(target: str, manifest) -> dict[str, str]:
    pkg = f"{target}_mlir"
    files = {
        "tools/_repo.py": REPO_HELPER.format(pkg=pkg),
        "tools/compile.py": XDSL_DRIVER,
        "tools/_passes.py": Path(pass_registry.__file__).read_text(),
        "global-opt/__init__.py": '"""Global optimization above the dialect levels."""\n',
        "dialect/transforms/__init__.py": '"""Target dialect transformations."""\n',
        "dialect/transforms/passes/__init__.py": '"""Target passes: Python run(text) or named MLIR Transform sequences."""\n',
        "dialect/__init__.py": '"""Dialect levels, from the input side down to the machine."""\n',
        "conversion/__init__.py": '"""One module per step of the conversion chain."""\n',
        "pyproject.toml": _pyproject(target, manifest),
        "tools/package/__init__.py": f'"""The installed root package of {target}-mlir."""\n',
    }
    if manifest.output == DEVICE_IMAGE:
        files["tools/_image.py"] = Path(image_receipt.__file__).read_text()
    for d in manifest.dialects:
        cls = _camel(d.name)
        files[f"{d.path}/__init__.py"] = f'''"""The `{d.name}` dialect: level `{d.level}`.

Declare this level's operations with xDSL IRDL (`@irdl_op_definition`) and add
them to the dialect below. Ops of this level print as `{d.name}.<op>`.
"""

from xdsl.ir import Dialect

{cls} = Dialect("{d.name}", [], [])
'''
    for c in manifest.conversions:
        last = c.target == OUTPUT
        host = '''

def host_graph(source: str, device_llvm: str) -> str | tuple[str, dict[str, str]]:
    """Return host MLIR, optionally with the checked dispatch bindings."""
    raise NotImplementedError("provide the host graph with typed device calls")
''' if last and manifest.host_compilation == "merlin" else ""
        if host and manifest.outlined_dispatches:
            host = '''

def device_symbols(context: dict) -> dict[str, str]:
    """Return the names defined by convert. Inputs precede outputs in the device ABI."""
    return {str(row["index"]): f"device_{row['index']}" for row in context["dispatches"]}
'''
        codegen = (" Return final LLVM dialect defining the device routines."
                   if host else CODEGEN) if last else ""
        if manifest.output == DEVICE_IMAGE and c == manifest.conversions[-1]:
            host = '''

def emit_image(machine: str, context: dict) -> tuple[bytes, dict, dict]:
    """Encode the final IR and return bytes, ABI, and format/mapping metadata."""
    raise NotImplementedError("provide the target device image encoder")
'''
        files[f"{c.path}/__init__.py"] = f'''"""Conversion `{c.pass_name}`: {c.source} -> {c.target}.

Parse the incoming IR, rewrite it into the `{c.target}` level, and print it.{codegen}
"""
PASS = "{c.pass_name}"


def convert(text: str) -> str:
    raise NotImplementedError("{c.pass_name} is not implemented yet")
''' + host
    return files


def _pyproject(target: str, manifest) -> str:
    pkg = f"{target}_mlir"
    dirs = {pkg: "tools/package", f"{pkg}.dialect": "dialect", f"{pkg}.conversion": "conversion",
            f"{pkg}.global_opt": "global-opt"}  # fmt: skip
    for d in manifest.dialects:
        dirs[f"{pkg}.dialect.{d.level}"] = d.path
    for c in manifest.conversions:
        dirs[f"{pkg}.conversion.{Path(c.path).name}"] = c.path
    dirs[f"{pkg}.dialect.transforms"] = "dialect/transforms"
    dirs[f"{pkg}.dialect.transforms.passes"] = "dialect/transforms/passes"
    mapping = "\n".join(f'"{k}" = "{v}"' for k, v in dirs.items())
    return f"""[project]
name = "{target}-mlir"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = ["xdsl"]

[tool.setuptools]
packages = [{", ".join(f'"{k}"' for k in dirs)}]

[tool.setuptools.package-dir]
{mapping}
"""


# ---- cpp --------------------------------------------------------------------------------------


def _cpp(target: str, manifest, base=None, pin=None) -> dict[str, str]:
    T = _camel(target)
    files: dict[str, str] = {}
    subdirs = [d.path for d in manifest.dialects] + [c.path for c in manifest.conversions] + [f"tools/{target}-opt"]
    base_cmake = ""
    if base is not None:
        # The base builds as part of this project; its dialects and passes are linked into <target>-opt.
        b = pin["path"]
        base_cmake = (
            f"add_subdirectory({b} EXCLUDE_FROM_ALL)\n"
            f"include_directories(${{PROJECT_SOURCE_DIR}}/{b} ${{PROJECT_BINARY_DIR}}/{b})\n"
        )
    files["CMakeLists.txt"] = (
        f"""cmake_minimum_required(VERSION 3.20)
project({target}-mlir LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MLIR REQUIRED CONFIG)
list(APPEND CMAKE_MODULE_PATH "${{MLIR_CMAKE_DIR}}" "${{LLVM_CMAKE_DIR}}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)
include_directories(${{LLVM_INCLUDE_DIRS}} ${{MLIR_INCLUDE_DIRS}} ${{PROJECT_SOURCE_DIR}} ${{PROJECT_BINARY_DIR}})
add_definitions(${{LLVM_DEFINITIONS}})
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${{PROJECT_BINARY_DIR}}/bin)

"""
        + base_cmake
        + "".join(f"add_subdirectory({s})\n" for s in subdirs)
    )
    libs = []
    for d in manifest.dialects:
        cls = _camel(d.name)
        ns = f"::{target}::{d.level}"
        files[f"{d.path}/{cls}Dialect.td"] = f"""#ifndef {cls.upper()}_DIALECT_TD
#define {cls.upper()}_DIALECT_TD

include "mlir/IR/OpBase.td"

def {cls}_Dialect : Dialect {{
  let name = "{d.name}";
  let cppNamespace = "{ns}";
  let summary = "{target} level `{d.level}`";
}}

class {cls}_Op<string mnemonic, list<Trait> traits = []> : Op<{cls}_Dialect, mnemonic, traits>;

#endif
"""
        files[f"{d.path}/{cls}Ops.td"] = f"""#ifndef {cls.upper()}_OPS_TD
#define {cls.upper()}_OPS_TD

include "{d.path}/{cls}Dialect.td"

// Declare this level's operations here, for example:
//   def {cls}_ExampleOp : {cls}_Op<"example"> {{ let arguments = (ins ...); let results = (outs ...); }}

#endif
"""
        inc = f"{d.path}/{cls}"
        files[f"{d.path}/{cls}Dialect.h"] = f"""#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"

#include "{inc}Dialect.h.inc"
#define GET_OP_CLASSES
#include "{inc}Ops.h.inc"
"""
        files[f"{d.path}/{cls}Dialect.cpp"] = f"""#include "{inc}Dialect.h"

using namespace mlir;

#include "{inc}Dialect.cpp.inc"
#define GET_OP_CLASSES
#include "{inc}Ops.cpp.inc"

void {ns}::{cls}Dialect::initialize() {{
  addOperations<
#define GET_OP_LIST
#include "{inc}Ops.cpp.inc"
      >();
}}
"""
        files[f"{d.path}/CMakeLists.txt"] = f"""set(LLVM_TARGET_DEFINITIONS {cls}Ops.td)
mlir_tablegen({cls}Ops.h.inc -gen-op-decls)
mlir_tablegen({cls}Ops.cpp.inc -gen-op-defs)
mlir_tablegen({cls}Dialect.h.inc -gen-dialect-decls -dialect={d.name})
mlir_tablegen({cls}Dialect.cpp.inc -gen-dialect-defs -dialect={d.name})
add_public_tablegen_target({cls}IncGen)

add_mlir_dialect_library(MLIR{cls} {cls}Dialect.cpp DEPENDS {cls}IncGen LINK_LIBS PUBLIC MLIRIR MLIRBytecodeOpInterface)
"""
        libs.append(f"MLIR{cls}")
    names = {d.level: d for d in manifest.dialects}
    registrations = []
    for c in manifest.conversions:
        stem = _camel(c.source, "to", c.target)
        produced = names.get(c.target)
        include = (
            f'#include "{produced.path}/{_camel(produced.name)}Dialect.h"\n'
            if produced
            else '#include "mlir/Dialect/LLVMIR/LLVMDialect.h"\n'
        )
        dialect = (
            f"::{target}::{produced.level}::{_camel(produced.name)}Dialect" if produced else "mlir::LLVM::LLVMDialect"
        )
        files[f"{c.path}/{stem}.cpp"] = f"""// Conversion `{c.pass_name}`: {c.source} -> {c.target}.
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
{include}
namespace {{
struct {stem}Pass : public mlir::PassWrapper<{stem}Pass, mlir::OperationPass<mlir::ModuleOp>> {{
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID({stem}Pass)
  llvm::StringRef getArgument() const final {{ return "{c.pass_name}"; }}
  llvm::StringRef getDescription() const final {{ return "{c.source} -> {c.target}"; }}
  void getDependentDialects(mlir::DialectRegistry &registry) const override {{ registry.insert<{dialect}>(); }}
  void runOnOperation() override {{
    getOperation().emitError("{c.pass_name} is not implemented yet");
    signalPassFailure();
  }}
}};
}} // namespace

namespace {target} {{
void register{stem}Pass() {{ mlir::PassRegistration<{stem}Pass>(); }}
}} // namespace {target}
"""
        extra = "MLIRLLVMDialect" if not produced else f"MLIR{_camel(produced.name)}"
        files[f"{c.path}/CMakeLists.txt"] = (
            f"add_mlir_library({T}{stem} {stem}.cpp LINK_LIBS PUBLIC MLIRIR MLIRPass {extra})\n"
        )
        libs.append(f"{T}{stem}")
        registrations.append(stem)
    includes = "".join(f'#include "{d.path}/{_camel(d.name)}Dialect.h"\n' for d in manifest.dialects)
    dialects = ", ".join(f"::{target}::{d.level}::{_camel(d.name)}Dialect" for d in manifest.dialects)
    base_decls = base_calls = ""
    own_calls = "".join(f"  {target}::register{st}Pass();\n" for st in registrations)
    if base is not None:
        bt = base.target
        stems = [_camel(c.source, "to", c.target) for c in base.conversions]
        includes += "".join(f'#include "{d.path}/{_camel(d.name)}Dialect.h"\n' for d in base.dialects)
        dialects += "".join(f", ::{bt}::{d.level}::{_camel(d.name)}Dialect" for d in base.dialects)
        libs += [f"MLIR{_camel(d.name)}" for d in base.dialects] + [f"{_camel(bt)}{stem}" for stem in stems]
        base_decls = f"namespace {bt} {{\n" + "".join(f"void register{st}Pass();\n" for st in stems) + "}\n"
        base_calls = "".join(f"  {bt}::register{st}Pass();\n" for st in stems)
    files[f"tools/{target}-opt/{target}-opt.cpp"] = f"""// {target}-opt: parse, verify and run this repository's passes.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
{includes}
namespace {target} {{
{"".join(f"void register{s}Pass();" + chr(10) for s in registrations)}}}
{base_decls}
int main(int argc, char **argv) {{
{own_calls}{base_calls}  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect, mlir::LLVM::LLVMDialect,
                  mlir::linalg::LinalgDialect, mlir::memref::MemRefDialect, mlir::scf::SCFDialect,
                  mlir::tensor::TensorDialect, {dialects}>();
  return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "{target} optimizer\\n", registry));
}}
"""
    files[f"tools/{target}-opt/CMakeLists.txt"] = f"""add_llvm_executable({target}-opt {target}-opt.cpp)
target_link_libraries({target}-opt PRIVATE MLIROptLib MLIRArithDialect MLIRFuncDialect MLIRLLVMDialect
  MLIRLinalgDialect MLIRMemRefDialect MLIRSCFDialect MLIRTensorDialect {" ".join(libs)})
"""
    files["tools/compile.py"] = CPP_DRIVER.format(target=target)
    return files


CPP_DRIVER = '''"""The compiler driver Merlin runs: ``compile.py INPUT --out DIR``.

It runs ``build/bin/{target}-opt`` for each conversion and the passes declared
for the resulting dialect. For a composed compiler it runs the base chain
before the final conversion. The final IR at each dialect level goes to
``DIR/ir/`` and the pass order to ``DIR/compile.json``.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPT = ROOT / "build" / "bin" / "{target}-opt"


def plan(root: Path) -> list:
    manifest = json.loads((root / "merlin-oot.json").read_text())
    staged = "target_pipeline" in manifest
    pipeline = manifest["target_pipeline"] if staged else manifest["global_opt"]["pipeline"]
    passes = [("pass", entry["name"], entry.get("after"))
              for entry in json.loads((root / pipeline).read_text())["passes"]]
    base = manifest.get("extends")
    steps = [] if staged else list(passes)
    for entry in manifest["conversions"]:
        if base and entry["to"] == "llvm":
            steps.extend(plan(root / base["path"]))
        steps.append(("conversion", entry["pass"], entry["to"]))
        if staged:
            steps.extend(step for step in passes if step[2] == entry["to"])
    return steps


def opt(text: str, name: str) -> str:
    proc = subprocess.run([str(OPT), f"--{{name}}", "--mlir-print-op-generic"],
                          input=text, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(proc.returncode)
    return proc.stdout


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=Path, help="merlin.oot.context: knobs, quantization recipe")
    args = parser.parse_args()
    context = json.loads(args.context.read_text()) if args.context else {{}}
    steps = plan(ROOT)
    text = args.input.read_text()
    (args.out / "ir").mkdir(parents=True, exist_ok=True)
    passes, stages = [], []
    for index, (kind, name, level) in enumerate(steps, start=1):
        text = opt(text, name)
        passes.append(name)
        if level is not None and (index == len(steps) or steps[index][0] != "pass"
                                  or steps[index][2] != level):
            ir = f"ir/{{index}}-{{level}}.mlir"
            (args.out / ir).write_text(text)
            if level != "llvm" or index == len(steps):
                stages.append({{"level": level, "ir": ir}})
    record = {{"schema": "merlin.oot.compile", "stages": stages, "passes": passes,
              "knobs": context.get("knobs", {{}}), "abi": "merlin.c"}}
    (args.out / "compile.json").write_text(json.dumps(record, indent=2) + "\\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

__all__ = ["create", "manifest_for", "vendor"]
