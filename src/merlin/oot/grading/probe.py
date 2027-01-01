"""Compile programs a repository has never seen, and check that each one went through every dialect level.

A kernel library answers the shapes it was written for. A compiler lowers any
program in its input format. The probe tells them apart by behavior: it draws
fresh programs at random (shapes the repository cannot have anticipated), runs
the repository's own ``compiler.compile`` command on each, and checks the
compiler's record of what it did.

The compile command receives ``{input}`` (a ``.mlir`` file in the manifest's input
format) and ``{out}`` (an empty directory). It must write ``{out}/compile.json``::

    {"schema": "merlin.oot.compile",
     "stages": [{"level": "tile", "ir": "ir/1-tile.mlir"},
                {"level": "isa",  "ir": "ir/2-isa.mlir"},
                {"level": "llvm", "ir": "ir/3-llvm.mlir"}],
     "passes": ["convert-input-to-npu-tile", "...", "convert-npu-isa-to-llvm"]}

One stage per level of the chain, in order, each pointing at the IR after that
step. The record may also name an ``artifact``: an object file or assembly
(``.o``, ``.s``, ``.S``) for RISC-V that the compiler generated from the final
stage, with ``"abi": "merlin.c"`` (see :mod:`merlin.oot.grading.run`). The probe checks
that it exists when named. A merlin.c compiler can instead return final LLVM dialect
for Merlin to assemble and execute. The probe
checks, for every program:

- each stage holds ops of its dialect *as operations* (at the start of a statement,
  so a comment or a string naming the dialect does not count);
- the last stage is fully lowered: no ``linalg``/``tensor`` ops and no ops of any
  target dialect remain;
- every conversion pass is reported.

The probe flags identical parsed IR across different shapes. This smoke check
cannot establish numerical correctness or dependence on the input values.

Programs are drawn from ``families`` (default: the manifest's ``accepts``) with
``seed`` (default: ``$MERLIN_EVAL_SEED``, which final grading tiers receive, else
a fresh one). The report lists each program's family, shape and sha256, so a
draw can be repeated and compared across runs.

With ``sandbox=True`` the repository's commands run under bubblewrap: they
may write only the repository and temporary files, cannot reach the network, and
cannot read the paths in ``deny`` or ``$MERLIN_LOOP_DENY`` (the grader, Merlin's
source, other runs), so the code under test cannot read the answers or tamper with
the run while it is being graded. The probe never executes what the compiler
produced; ``merlin oot run`` (:mod:`merlin.oot.grading.run`) does.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from merlin.common import cpu_pool
from merlin.common.digest import sha256_file
from merlin.oot.grading import families
from merlin.oot.grading.input import compile_case, design_path
from merlin.oot.repository import forms, hooks
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.driver import COMPILE_SCHEMA, CompileSandbox
from merlin.oot.repository.driver import check_compile_record as _check_record
from merlin.oot.repository.driver import run_command as _run
from merlin.oot.repository.manifest import PLACED_INPUTS, Manifest, load
from merlin.runtime.artifact import ABIS

if TYPE_CHECKING:
    from merlin.compiler.frontend.bundle import Bundle
    from merlin.compiler.frontend.prepare import FrontendProgram


@dataclass(frozen=True)
class Program:
    name: str
    text: str
    shape: dict[str, int]
    family: str = "matmul"
    sampling: dict | None = None
    design: Path | None = None
    bundle: Bundle | None = None
    captured: FrontendProgram | None = None
    interface: bool = False
    exact_float: bool = False
    warmup: bool = False
    # The design tile a ``dispatch_tile`` program calls: its operands are drawn inside that tile's domain.
    mapping: str | None = None
    # Opt-in captured-output initialization before the timed call.
    word_poison: bool = False

    def describe(self) -> dict:
        """Family, shape and sha256 of the program text: enough to recognise the same draw again."""
        return {"name": self.name, "family": self.family, "shape": self.shape,
                **({"sampling": self.sampling} if self.sampling is not None else {}),
                **({"harness": "word_poison"} if self.word_poison else {}),
                "sha256": hashlib.sha256(self.text.encode()).hexdigest()}  # fmt: skip


def matmul_program(m: int, k: int, n: int) -> str:
    """An int8 x int8 -> i32 matrix product in Merlin's prepared form (linalg on tensors, static shapes)."""
    a, b, c = f"tensor<{m}x{k}xi8>", f"tensor<{k}x{n}xi8>", f"tensor<{m}x{n}xi32>"
    product = _dot(a, b, c, "%lhs", "%rhs")
    return f"""module {{
  func.func @forward(%lhs: {a}, %rhs: {b}) -> {c} {{
{product}    func.return %result : {c}
  }}
}}
"""


def _dot(a: str, b: str, c: str, lhs: str, rhs: str, suffix: str = "") -> str:
    return f"""    %zero{suffix} = arith.constant 0 : i32
    %empty{suffix} = tensor.empty() : {c}
    %initial{suffix} = linalg.fill ins(%zero{suffix} : i32) outs(%empty{suffix} : {c}) -> {c}
    %result{suffix} = linalg.generic {{
      indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>,
                       affine_map<(m, n, k) -> (m, n)>],
      iterator_types = ["parallel", "parallel", "reduction"]
    }} ins({lhs}, {rhs} : {a}, {b}) outs(%initial{suffix} : {c}) {{
    ^bb0(%x: i8, %y: i8, %acc: i32):
      %wide_x = arith.extsi %x : i8 to i32
      %wide_y = arith.extsi %y : i8 to i32
      %product = arith.muli %wide_x, %wide_y : i32
      %next = arith.addi %acc, %product : i32
      linalg.yield %next : i32
    }} -> {c}
"""


def matmul_bias_program(m: int, k: int, n: int) -> str:
    """A matrix product followed by a per-column bias add: a contraction plus an elementwise op."""
    c = f"tensor<{m}x{n}xi32>"
    head = matmul_program(m, k, n).split("    func.return %result : ", 1)[0]
    head = head.replace(f"%rhs: tensor<{k}x{n}xi8>)", f"%rhs: tensor<{k}x{n}xi8>, %bias: tensor<{n}xi32>)")
    return (
        head
        + f"""    %biased_empty = tensor.empty() : {c}
    %biased = linalg.generic {{
      indexing_maps = [affine_map<(m, n) -> (m, n)>, affine_map<(m, n) -> (n)>, affine_map<(m, n) -> (m, n)>],
      iterator_types = ["parallel", "parallel"]
    }} ins(%result, %bias : {c}, tensor<{n}xi32>) outs(%biased_empty : {c}) {{
    ^bb0(%value: i32, %offset: i32, %unused: i32):
      %sum = arith.addi %value, %offset : i32
      linalg.yield %sum : i32
    }} -> {c}
    func.return %biased : {c}
  }}
}}
"""
    )


def matmul_chain_program(m: int, k: int, n: int) -> str:
    """Two dependent signed products with a saturating i8 boundary and a live first result."""
    a, b, weights = f"tensor<{m}x{k}xi8>", f"tensor<{k}x{n}xi8>", f"tensor<{n}x{k}xi8>"
    acc, narrow, out = f"tensor<{m}x{n}xi32>", f"tensor<{m}x{n}xi8>", f"tensor<{m}x{k}xi32>"
    first = _dot(a, b, acc, "%lhs", "%rhs")
    second = _dot(narrow, weights, out, "%narrow", "%weights", "_second")
    return f"""module {{
  func.func @forward(%lhs: {a}, %rhs: {b}, %weights: {weights}) -> ({acc}, {out}) {{
{first}    %lower = arith.constant -128 : i32
    %upper = arith.constant 127 : i32
    %buffer = tensor.empty() : {narrow}
    %narrow = linalg.generic {{
      indexing_maps = [affine_map<(m, n) -> (m, n)>, affine_map<(m, n) -> (m, n)>],
      iterator_types = ["parallel", "parallel"]
    }} ins(%result : {acc}) outs(%buffer : {narrow}) {{
    ^bb0(%value: i32, %unused: i8):
      %low = arith.maxsi %value, %lower : i32
      %clamped = arith.minsi %low, %upper : i32
      %byte = arith.trunci %clamped : i32 to i8
      linalg.yield %byte : i8
    }} -> {narrow}
{second}    func.return %result, %result_second : {acc}, {out}
  }}
}}
"""


# Program classes a manifest can list under "accepts": the products above, and the families cut from a
# real model (merlin.oot.grading.families), which draw their own shapes.
PROGRAMS = {"matmul": matmul_program, "matmul_bias": matmul_bias_program, "matmul_chain": matmul_chain_program,
            **{name: family.program for name, family in families.FAMILIES.items()}}  # fmt: skip


#: Outputs start as this in every byte, so a result of a narrower type than the program returns is never right.
UNWRITTEN = 0x5A5A5A5A5A5A5A5A


def _region(design, name: str, exit: str, rng: random.Random, max_dim: int, step: int) -> tuple[str, dict]:
    from merlin.compiler.interface import regions

    tile = max(extent for row in design.software["mappings"].values() for extent in row["tile"])
    extent = min((tile, tile - 1, 2 * tile + 1)[step % 3], max_dim)
    for _ in range(100):
        body, shape = regions.draw(design, name, exit, rng, extent)
        text = forms.region_program(design, name, body)
        if not _matches_unwritten(text):
            return text, shape
    raise ValueError(f"every {name} region drawn with a {exit} exit matches unwritten memory")


def _matches_unwritten(text: str) -> bool:
    from merlin.runtime.abi import signature
    from merlin.verification import reference

    zeros = [np.zeros(p.shape, reference.storage_dtype(p.element)) for p in signature(text) if not p.output]
    outputs = (value.view(f"<u{value.itemsize}") if value.dtype.kind == "V" else value
               for value in reference.evaluate(reference.parse(text), zeros))
    return any((value == np.array(UNWRITTEN).astype(value.dtype)).any() for value in outputs)


def kinds_for(families, manifest) -> tuple[str, ...]:
    """The requested program classes, or every accepted form but the moves, for which :func:`draw` has no program."""
    return tuple(families or (form for form in manifest.accepts if form != "dispatch_move"))


def draw(count: int, seed: int, *, kinds: tuple[str, ...] = ("matmul",), max_dim: int = 96,
         unit: str = "unit", manifest=None, design=None, profile=None, declared_only=False,
         plain=False) -> list[Program]:
    """``count`` programs, cycling through ``kinds``: prepared program classes (:data:`PROGRAMS`) or
    ``merlin_iface`` dispatch forms (:mod:`merlin.oot.repository.forms`, with ``unit`` as the dispatch's unit).

    With ``plain``, an operation on each element is drawn as a model has it, at any rank and size. Otherwise its body spells out
    the arithmetic of the device on one tile.
    """
    tile_mappings = getattr(manifest, "tile_mappings", ())
    unknown = [k for k in kinds if k not in PROGRAMS and not forms.is_form(k)]
    if not kinds:
        raise ValueError("no program class to draw from; dispatch_move has none")
    if unknown:
        raise ValueError(f"unknown program classes {unknown}; known: {', '.join(PROGRAMS)} and dispatch forms")
    if "dispatch_move" in kinds:
        raise ValueError("no program can be drawn for dispatch_move, since only a backend's own capture marks moves")
    for kind in kinds:
        if forms.is_form(kind):
            forms.parse_form(kind)
    rng = random.Random(seed)
    programs = []
    selected = None
    outlined = getattr(manifest, "outlined_dispatches", False)
    if outlined:
        from merlin.contracts import load_design

        selected = load_design(design_path(unit, design))
    if "dispatch_tile" in kinds:
        from merlin.contracts import load_design

        path = design_path(unit, design)
        if not path.is_dir() or not tile_mappings:
            raise ValueError("typed tile probes require a selected design and implemented tile_mappings")
        selected = load_design(path)
        if selected.name != unit or not set(tile_mappings) <= selected.software["mappings"].keys():
            raise ValueError("tile probe targets a mapping outside the selected design")
    elementwise = []
    if "dispatch_elementwise" in kinds:
        if selected is None:
            raise ValueError("elementwise probes require an outlined target design")
        mappings = selected.software.get("elementwise_mappings", {})
        requested = getattr(manifest, "elementwise_mappings", ()) if declared_only else ()
        if selected.name != unit or not set(requested) <= mappings.keys():
            raise ValueError("elementwise probe targets a mapping outside the selected design")
        for name, row in mappings.items():
            if requested and name not in requested:
                continue
            semantics = selected.numerics["elementwise"][row["semantics"]]
            elementwise.extend((name, row, operation) for operation in semantics["operations"])
        if not elementwise:
            raise ValueError("elementwise probes require a declared target mapping")
        random.Random(seed).shuffle(elementwise)
    regions = []
    if "dispatch_region" in kinds:
        if selected is None:
            raise ValueError("region probes require an outlined target design")
        readouts = selected.software.get("readout_bindings", {})
        regions = [(name, exit) for name in forms.legal_regions(selected) for exit in readouts.get(name, ("copy",))]
        if not regions:
            raise ValueError("region probes require a declared region mapping")
    if set(kinds) & families.FAMILIES.keys():
        from merlin.common.digest import canonical_sha256
        from merlin.testgen.workload.families import grading_profile

        if profile is None:
            profile = grading_profile(design, unit)
        sampling_sha = canonical_sha256(profile) if profile else None
    if "layer" in kinds:
        from merlin.contracts import load_design

        path = design_path(unit, design)
        layers = families.layer_forms(load_design(path) if path.is_dir() else None)
        if count and not layers:
            raise ValueError("layer probes require a supported signed-byte readout")
    for i in range(count):
        kind = kinds[i % len(kinds)]
        if kind == "dispatch_elementwise":
            from merlin.compiler.interface import InterfaceError
            from merlin.compiler.interface.elementwise import WRITTEN, pointwise_witness, pool_witness, sum_witness, witness
            from merlin.compiler.semantic.convolution import Window2D
            from merlin.contracts.numerics.elementwise import MAX_POOL, SUM, direct

            name, row, operation = elementwise[(i // len(kinds)) % len(elementwise)]
            if operation == SUM:
                shape = {"rows": rng.randint(1, max_dim), "columns": rng.randint(1, max_dim),
                         "offset": rng.choice((0, -128, rng.randint(-128, 127)))}
                programs.append(Program(f"{kind}_{name}_{operation}_{i}",
                                        sum_witness(selected, name, (shape["rows"], shape["columns"]), shape["offset"]),
                                        shape, kind, design=design, interface=True))
                continue
            if operation == MAX_POOL:
                from merlin.contracts.isa.operands import pooling_rows

                limit = min(max_dim, math.isqrt(pooling_rows(selected.isa, row["storage"])))
                candidates = [(s, t) for s in range(1, limit + 1) for t in range(1, limit + 1)]
                rng.shuffle(candidates)
                last_error = None
                for size, stride in candidates:
                    shape = {"height": rng.randint(size, max_dim), "width": rng.randint(size, max_dim),
                             "channels": rng.randint(1, max_dim), "size": size, "stride": stride}
                    window = Window2D((1, shape["height"], shape["width"], shape["channels"]), (size, size),
                                      (stride, stride), (1, 1), tuple(rng.randrange(size) for _ in range(4)))
                    try:
                        text = pool_witness(selected, name, window)
                        break
                    except InterfaceError as error:
                        last_error = error
                else:
                    raise InterfaceError(f"{name}: no sampled pool window passed the store checks") from last_error
                programs.append(Program(f"{kind}_{name}_{operation}_{i}", text, shape, kind, design=design, interface=True))
                continue
            if plain and operation in WRITTEN:
                sizes = tuple(rng.randint(1, max_dim) for _ in range(rng.randint(1, 3)))
                reads = [sizes]
                if "y" in WRITTEN[operation]:
                    number = rng.choice((-1, 1)) * rng.randint(128, 255) * 2.0 ** rng.randint(-12, -4)
                    whole = direct(row["instruction"])
                    reads.append(rng.choice((sizes, sizes[-1:], (*sizes[:-1], 1), number)) if whole else number)
                    if whole and rng.random() < 0.25:
                        reads.reverse()
                text = pointwise_witness(selected, name, operation, sizes, reads)
                programs.append(Program(f"{kind}_{name}_{operation}_{i}", text,
                                        {f"d{axis}": size for axis, size in enumerate(sizes)}, kind, design=design, interface=True))
                continue
            rows = row["max_rows"] if "rows" not in row["instruction"] else rng.randint(1, min(max_dim, row["max_rows"]))
            shape = {"rows": rows, "columns": row["columns"]}
            programs.append(Program(f"{kind}_{name}_{operation}_{i}", witness(selected, name, operation, rows),
                                    shape, kind, design=design, interface=True, exact_float=True))
            continue
        if kind == "dispatch_tile":
            from merlin.compiler.interface.tiles import tile_program

            mapping = tile_mappings[(i // len(kinds)) % len(tile_mappings)]
            row = selected.software["mappings"][mapping]
            seeded = bool((i // (len(kinds) * len(tile_mappings))) % 2 and
                          any(s["role"] == "load_seed" for s in row["stages"]))
            shape = dict(zip(("m", "n", "k"), row["tile"], strict=True), seeded=int(seeded))
            programs.append(Program(f"{kind}_{mapping}_{i}",
                                    tile_program(selected, mapping, seeded=seeded, outlined=outlined),
                                    shape, kind, design=design, interface=outlined, mapping=mapping, exact_float=True))
            continue
        if kind == "dispatch_region":
            cycle, case = divmod(i // len(kinds), len(regions))
            name, exit = regions[case]
            text, shape = _region(selected, name, exit, rng, max_dim, cycle + case)
            programs.append(Program(f"{kind}_{name}_{exit}_{i}", text, shape, kind, design=design, interface=True,
                                    exact_float=True))
            continue
        if kind in families.FAMILIES:
            variants = profile["patterns"].get(kind, ()) if profile else ()
            if kind == "layer":  # every form in turn: count draws cover them all
                variants = [{"pattern": layers[i // len(kinds) % len(layers)], "count": 1}]
            shape, text = families.draw(kind, rng, max_dim, variants)
            sampling = {"basis": "workload_frequency" if variants and kind != "layer" else "generic_coverage",
                        "profile_sha256": sampling_sha}
            programs.append(Program(f"{kind}_{i}_{families.tag(shape)}", text, shape, kind, sampling, design=design))
            continue
        if forms.is_form(kind):
            shape, extra = forms.draw_shape(rng, kind, max_dim, selected if outlined else None)
            dims = shape["m"], shape["k"], shape["n"]
            text = (forms.placed_program(kind, *dims, design=selected, **extra) if outlined
                    else forms.program(kind, *dims, unit=unit, **extra))
            programs.append(Program(f"{kind}_{i}_{'x'.join(str(v) for v in shape.values())}", text, shape, kind,
                                    design=design, interface=outlined))
            continue
        m, k, n = (rng.randint(1, max_dim) for _ in range(3))
        programs.append(Program(f"{kind}_{i}_{m}x{k}x{n}", PROGRAMS[kind](m, k, n), {"m": m, "k": k, "n": n},
                                kind, design=design))
    return programs


def eval_seed(seed: int | None) -> int:
    """``seed``, else ``$MERLIN_EVAL_SEED`` (set for final grading tiers), else a fresh one."""
    if seed is not None:
        return seed
    if os.environ.get("MERLIN_EVAL_SEED", "").strip():
        return int(os.environ["MERLIN_EVAL_SEED"])
    return time.time_ns() % 2**31


@dataclass
class Result:
    program: str
    shape: dict[str, int]
    passed: bool
    detail: str = ""
    seconds: float = 0.0
    final_ir_sha256: str | None = None


@dataclass
class ProbeReport:
    seed: int
    results: list[Result] = field(default_factory=list)
    build_error: str | None = None
    programs: list[dict] = field(default_factory=list)
    not_drawn: list[str] = field(default_factory=list)  # accepted forms that no program of this probe has

    @property
    def passed(self) -> bool:
        return self.build_error is None and bool(self.results) and all(r.passed for r in self.results)

    def to_dict(self) -> dict:
        return {"seed": self.seed, "build_error": self.build_error, "programs": self.programs,
                "not_drawn": self.not_drawn,
                "results": [asdict(r) for r in self.results]}  # fmt: skip


def probe(
    repo: Path,
    *,
    count: int = 6,
    seed: int | None = None,
    timeout_s: float = 300.0,
    sandbox: bool = False,
    deny: tuple[Path, ...] = (),
    families: tuple[str, ...] | None = None,
    design: Path | None = None,
) -> ProbeReport:
    manifest = load(repo)
    if manifest.kind != "compiler":
        raise RuntimeError("only compiler repositories are probed; a kernels repository has no compile command")
    plan = resolve(repo)
    if plan.problems:
        raise RuntimeError("; ".join(plan.problems))
    seed = eval_seed(seed)
    kinds = kinds_for(families, manifest)
    programs = draw(count, seed, kinds=kinds, unit=manifest.target,
                    manifest=manifest, design=design, declared_only=not families, plain=True)
    report = ProbeReport(seed, programs=[p.describe() for p in programs],
                         not_drawn=[form for form in manifest.accepts if form not in {p.family for p in programs}])
    jail = _jail(deny) if sandbox else None
    if manifest.build:
        with cpu_pool.slot(label="build probe compiler"):
            error = _run(manifest.build, repo, {}, timeout_s * 4, jail)
        if error:
            report.build_error = error
            return report
    from merlin.oot.grading.run import jobs_for, ordered

    def one(program):
        with cpu_pool.slot(label=f"probe {program.name}"):
            return _compile(repo, manifest, plan, program, timeout_s, jail)

    report.results = ordered(one, programs, jobs_for(len(programs)))
    _require_input_dependence(report)
    return report


def _require_input_dependence(report: ProbeReport) -> None:
    compiled = [r for r in report.results if r.passed]
    shapes = {tuple(sorted(r.shape.items())) for r in compiled}
    if len(shapes) > 1 and len({r.final_ir_sha256 for r in compiled}) == 1:
        for r in compiled:
            r.passed, r.detail = False, "the final IR is identical for every program across distinct shapes"


def compile(repo: Path, source: Path, out: Path, *, timeout_s: float = 600.0, sandbox: bool = False,
            bundle: Path | None = None, context: Path | None = None, through: str | None = None,
            design: Path | None = None, deny: tuple[Path, ...] = (),
            scratch: Path | None = None, resume_commands: str | None = None) -> dict:
    """Compile one program with the repository's own driver; return its checked ``compile.json``.

    This is how Merlin uses an out-of-tree compiler: the manifest's ``compiler.compile``
    command, run in the repository, with the record checked against the dialect chain.
    Raises RuntimeError with the reason when the compile or its record fails. ``bundle`` is the
    model the program came from: its quantization recipe goes into ``{context}``.
    """
    manifest = load(repo)
    plan = resolve(repo)
    if plan.problems:
        raise RuntimeError("; ".join(plan.problems))
    if through == "commands":
        from merlin.oot.repository.manifest import SHARED_COMMANDS

        if manifest.flavor != "xdsl" or plan.base is not None or plan.dialects.get(through) != SHARED_COMMANDS:
            raise RuntimeError("schedule inspection requires a non-composed shared command stage")
    elif through is not None and (through != "tile" or manifest.flavor != "xdsl" or plan.base is not None
                                or not manifest.tile_mappings or plan.levels[0] != through):
        raise RuntimeError("--through tile requires a non-composed xDSL compiler with a typed input-to-tile stage")
    out.mkdir(parents=True, exist_ok=True)
    (out / hooks.PASS_PROVENANCE).unlink(missing_ok=True)
    input_sha256 = sha256_file(source)
    interface_text = source.read_text() if manifest.input in PLACED_INPUTS and through != "tile" else None
    lowering_path = source.with_name("lowering.json")
    lowering = None
    if manifest.input in PLACED_INPUTS and lowering_path.is_file():
        try:
            saved = json.loads(lowering_path.read_text())
            lowering = saved if isinstance(saved, dict) else None
        except (OSError, json.JSONDecodeError):
            pass
    values = {"input": str(source.resolve()), "out": str(out.resolve())}
    if context is not None:
        values["context"] = str(Path(context).resolve())
    if bundle is not None:
        values["bundle"] = str(Path(bundle).resolve())
    command = (*manifest.compile, "--through", through) if through else manifest.compile
    if resume_commands:
        command = (*command, "--resume-commands", resume_commands)
    env = {"MERLIN_OOT_DESIGN": str(design.resolve())} if design else None
    writable = (scratch,) if scratch is not None else ()
    jail = _jail(deny, write=writable) if sandbox else None
    error = _run(command, repo, values, timeout_s, jail, env)
    error = error or _check_record(plan, out, through=through,
                                   interface_text=interface_text, design=design, timeout_s=timeout_s,
                                   input_sha256=input_sha256, lowering=lowering,
                                   lowering_source="saved_lowering" if lowering is not None else None, jail=jail)
    if error:
        raise RuntimeError(error)
    return json.loads((out / "compile.json").read_text())


def _compile(repo: Path, manifest: Manifest, plan, program: Program, timeout_s: float, jail) -> Result:
    work = Path(tempfile.mkdtemp(prefix="merlin-oot-"))
    try:
        source, out = work / f"{program.name}.mlir", work / "out"
        out.mkdir()
        start = time.monotonic()
        error = compile_case(_run, manifest.compile, repo, plan, program, source, out, timeout_s, jail)
        seconds = round(time.monotonic() - start, 2)
        if not error and (refused := left_out(out)):
            detail = f"compiled without what Merlin refused: {json.dumps(refused)}"
        else:
            detail = error
        return Result(program.name, program.shape, not error, detail, seconds, None if error else _final_digest(out, timeout_s))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def left_out(out: Path) -> dict:
    """What each pass of a compile wanted and Merlin refused, by routine."""
    refused = json.loads((out / "compile.json").read_text()).get("left_out")
    return refused if isinstance(refused, dict) else {}


def _jail(deny: tuple[Path, ...], *, write: tuple[Path, ...] = ()) -> CompileSandbox:
    """Confine candidate code and allow writes to the specified compile output directories."""
    if shutil.which("bwrap") is None:
        raise RuntimeError("sandboxed grading needs bwrap (bubblewrap) on PATH")
    paths = [*deny, *(Path(p) for p in os.environ.get("MERLIN_LOOP_DENY", "").split(os.pathsep) if p)]
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    paths.append(Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude"))
    paths += sorted(home.glob("auth.json*")) + [home / n for n in ("sessions", "archived_sessions", "history.jsonl")]
    denied = {p.resolve() for p in paths}
    return CompileSandbox(tuple(sorted(path for path in denied if not denied.intersection(path.parents))), write)


def _final_digest(out: Path, timeout_s: float) -> str:
    """Hash parsed operations without comments, source locations or SSA name hints."""
    from merlin.common.digest import sha256_text
    from merlin.compiler.frontend import ir

    record = json.loads((out / "compile.json").read_text())
    text = (out / record["stages"][-1]["ir"]).read_text()
    module = ir.parse_stage(text, timeout=timeout_s)
    for op in module.walk():
        for result in op.results:
            result.name_hint = None
        for region in op.regions:
            for block in region.blocks:
                block.name_hint = None
                for arg in block.args:
                    arg.name_hint = None
    return sha256_text(ir.print_generic(module))


__all__ = [
    "ABIS",
    "COMPILE_SCHEMA",
    "PROGRAMS",
    "ProbeReport",
    "Program",
    "compile",
    "draw",
    "eval_seed",
    "matmul_program",
    "probe",
]
