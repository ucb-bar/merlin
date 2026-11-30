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
     "passes": ["convert-input-to-gemmini-tile", "...", "convert-gemmini-isa-to-llvm"]}

One stage per level of the chain, in order, each pointing at the IR after that
step. The record may also name an ``artifact``: an object file or assembly
(``.o``, ``.s``, ``.S``) for RISC-V that the compiler generated from the final
stage, with ``"abi": "merlin.c"`` (see :mod:`merlin.oot.grading.run`). The probe checks
that it exists when named; ``merlin oot run`` links and executes it. The probe
checks, for every program:

- each stage holds ops of its dialect *as operations* (at the start of a statement,
  so a comment or a string naming the dialect does not count);
- the last stage is fully lowered: no ``linalg``/``tensor`` ops and no ops of any
  target dialect remain;
- every conversion pass is reported.

Across programs, the final IR must differ between programs of different shapes:
a "compiler" that ignores its input and emits one fixed kernel fails.

Programs are drawn from ``families`` (default: the manifest's ``accepts``) with
``seed`` (default: ``$MERLIN_EVAL_SEED``, which final grading tiers receive, else
a fresh one). The report lists each program's family, shape and sha256, so a
draw can be repeated and compared across runs.

With ``sandbox=True`` the repository's commands run under ``codex sandbox``: they
may write only the repository and temporary files, cannot reach the network, and
cannot read the paths in ``deny`` or ``$MERLIN_LOOP_DENY`` (the grader, Merlin's
source, other runs), so the code under test cannot read the answers or tamper with
the run while it is being graded. The probe never executes what the compiler
produced; ``merlin oot run`` (:mod:`merlin.oot.grading.run`) does.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from merlin.common import cpu_pool
from merlin.oot.grading import families
from merlin.oot.repository import forms
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import OUTPUT, Manifest, load

COMPILE_SCHEMA = "merlin.oot.compile"


@dataclass(frozen=True)
class Program:
    name: str
    text: str
    shape: dict[str, int]
    family: str = "matmul"
    sampling: dict | None = None

    def describe(self) -> dict:
        """Family, shape and sha256 of the program text: enough to recognise the same draw again."""
        return {"name": self.name, "family": self.family, "shape": self.shape,
                **({"sampling": self.sampling} if self.sampling is not None else {}),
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


def draw(count: int, seed: int, *, kinds: tuple[str, ...] = ("matmul",), max_dim: int = 96,
         unit: str = "unit", manifest=None, design=None, profile=None) -> list[Program]:
    """``count`` programs, cycling through ``kinds``: prepared program classes (:data:`PROGRAMS`) or
    ``merlin_iface`` dispatch forms (:mod:`merlin.oot.repository.forms`, with ``unit`` as the dispatch's unit)."""
    tile_mappings = getattr(manifest, "tile_mappings", ())
    unknown = [k for k in kinds if k not in PROGRAMS and not forms.is_form(k)]
    if unknown or not kinds:
        raise ValueError(f"unknown program classes {unknown}; known: {', '.join(PROGRAMS)} and dispatch forms")
    for kind in kinds:
        if forms.is_form(kind):
            forms.parse_form(kind)
    rng = random.Random(seed)
    programs = []
    selected = None
    if "dispatch_tile" in kinds:
        from merlin.contracts import load_design

        path = design or os.environ.get("MERLIN_OOT_DESIGN")
        if not path or not tile_mappings:
            raise ValueError("typed tile probes require a selected design and implemented tile_mappings")
        selected = load_design(path)
        if selected.name != unit or not set(tile_mappings) <= selected.software["mappings"].keys():
            raise ValueError("tile probe targets a mapping outside the selected design")
    if set(kinds) & families.FAMILIES.keys():
        from merlin.common.digest import canonical_sha256
        from merlin.testgen.workload.families import grading_profile

        if profile is None:
            profile = grading_profile(design, unit)
        sampling_sha = canonical_sha256(profile) if profile else None
    for i in range(count):
        kind = kinds[i % len(kinds)]
        if kind == "dispatch_tile":
            from merlin.compiler.interface.tiles import tile_program

            mapping = tile_mappings[(i // len(kinds)) % len(tile_mappings)]
            row = selected.software["mappings"][mapping]
            seeded = bool((i // (len(kinds) * len(tile_mappings))) % 2 and
                          any(s["role"] == "load_seed" for s in row["stages"]))
            shape = dict(zip(("m", "n", "k"), row["tile"], strict=True), seeded=int(seeded))
            programs.append(Program(f"{kind}_{mapping}_{i}", tile_program(selected, mapping, seeded=seeded),
                                    shape, kind))
            continue
        if kind in families.FAMILIES:
            variants = profile["patterns"][kind] if profile else ()
            shape, text = families.draw(kind, rng, max_dim, variants)
            sampling = {"basis": "workload_frequency" if variants else "generic_coverage",
                        "profile_sha256": sampling_sha}
            programs.append(Program(f"{kind}_{i}_{families.tag(shape)}", text, shape, kind, sampling))
            continue
        if forms.is_form(kind):
            shape, extra = forms.draw_shape(rng, kind, max_dim)
            text = forms.program(kind, shape["m"], shape["k"], shape["n"], unit=unit, **extra)
            programs.append(Program(f"{kind}_{i}_{'x'.join(str(v) for v in shape.values())}", text, shape, kind))
            continue
        m, k, n = (rng.randint(1, max_dim) for _ in range(3))
        programs.append(Program(f"{kind}_{i}_{m}x{k}x{n}", PROGRAMS[kind](m, k, n), {"m": m, "k": k, "n": n}, kind))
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

    @property
    def passed(self) -> bool:
        return self.build_error is None and bool(self.results) and all(r.passed for r in self.results)

    def to_dict(self) -> dict:
        return {"seed": self.seed, "build_error": self.build_error, "programs": self.programs,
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
) -> ProbeReport:
    manifest = load(repo)
    if manifest.kind != "compiler":
        raise RuntimeError("only compiler repositories are probed; a kernels repository has no compile command")
    plan = resolve(repo)
    seed = eval_seed(seed)
    programs = draw(count, seed, kinds=tuple(families or manifest.accepts), unit=manifest.target,
                    manifest=manifest)
    report = ProbeReport(seed, programs=[p.describe() for p in programs])
    jail = _jail(deny) if sandbox else None
    if manifest.build:
        error = _run(manifest.build, repo, {}, timeout_s * 4, jail)
        if error:
            report.build_error = error
            return report
    for program in programs:
        report.results.append(_compile(repo, manifest, plan, program, timeout_s, jail))
    _require_input_dependence(report)
    return report


def _require_input_dependence(report: ProbeReport) -> None:
    compiled = [r for r in report.results if r.passed]
    shapes = {tuple(r.shape.values()) for r in compiled}
    if len(shapes) > 1 and len({r.final_ir_sha256 for r in compiled}) == 1:
        for r in compiled:
            r.passed, r.detail = False, "the final IR is identical for every program: the output ignores the input"


def compile(repo: Path, source: Path, out: Path, *, timeout_s: float = 600.0, sandbox: bool = False,
            bundle: Path | None = None, context: Path | None = None) -> dict:
    """Compile one program with the repository's own driver; return its checked ``compile.json``.

    This is how Merlin uses an out-of-tree compiler: the manifest's ``compiler.compile``
    command, run in the repository, with the record checked against the dialect chain.
    Raises RuntimeError with the reason when the compile or its record fails. ``bundle`` is the
    model the program came from: its quantization recipe goes into ``{context}``.
    """
    manifest = load(repo)
    plan = resolve(repo)
    out.mkdir(parents=True, exist_ok=True)
    values = {"input": str(source.resolve()), "out": str(out.resolve())}
    if context is not None:
        values["context"] = str(Path(context).resolve())
    if bundle is not None:
        values["bundle"] = str(Path(bundle).resolve())
    error = _run(manifest.compile, repo, values, timeout_s, _jail(()) if sandbox else None)
    error = error or _check_record(plan, out)
    if error:
        raise RuntimeError(error)
    return json.loads((out / "compile.json").read_text())


def _compile(repo: Path, manifest: Manifest, plan, program: Program, timeout_s: float, jail) -> Result:
    work = Path(tempfile.mkdtemp(prefix="merlin-oot-probe-"))
    try:
        source, out = work / f"{program.name}.mlir", work / "out"
        source.write_text(program.text)
        out.mkdir()
        start = time.monotonic()
        error = _run(manifest.compile, repo, {"input": str(source), "out": str(out)}, timeout_s, jail)
        seconds = round(time.monotonic() - start, 2)
        detail = error or _check_record(plan, out)
        return Result(
            program.name, program.shape, detail == "", detail, seconds, _final_digest(out) if not detail else None
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _jail(deny: tuple[Path, ...]) -> list[str]:
    """The ``codex sandbox`` prefix for running code under test: repository and /tmp writable, hidden paths denied."""
    if shutil.which("codex") is None:
        raise RuntimeError("sandboxed grading needs the codex CLI on PATH")
    paths = [*deny, *(Path(p) for p in os.environ.get("MERLIN_LOOP_DENY", "").split(os.pathsep) if p)]
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    paths += sorted(home.glob("auth.json*")) + [home / n for n in ("sessions", "archived_sessions", "history.jsonl")]
    entries = ", ".join(f'{json.dumps(str(p.resolve()))}="deny"' for p in dict.fromkeys(paths))
    profile = f'{{extends=":workspace", filesystem={{{entries}}}, network={{enabled=false}}}}'
    return [
        "codex",
        "sandbox",
        "-c",
        f"permissions.merlin-grade={profile}",
        "-c",
        'default_permissions="merlin-grade"',
        "--",
    ]


def _final_digest(out: Path) -> str | None:
    record = json.loads((out / "compile.json").read_text())
    return hashlib.sha256((out / record["stages"][-1]["ir"]).read_bytes()).hexdigest()


@contextlib.contextmanager
def _compile_env(values, env):
    """Hand the OOT driver legal regions for this input without importing Merlin inside the sandbox."""
    environment = cpu_pool.child_env({**os.environ, **(env or {})})
    design = environment.get("MERLIN_OOT_DESIGN")
    environment.pop("MERLIN_DISPATCH_CANDIDATES", None)
    if not design or "input" not in values:
        yield environment
        return
    from merlin.compiler.discovery import discover
    from merlin.compiler.placement import place
    from merlin.contracts import load_design

    source = Path(values["input"]).read_bytes()
    unit = load_design(Path(design))
    text = source.decode()
    candidates = discover(unit, text)
    # Both views refer to exactly the operations handed to the prepared-input driver.
    candidates["dispatch_search"] = place(text, [unit], {"automatic": {}}).search
    candidates["input_sha256"] = hashlib.sha256(source).hexdigest()
    with tempfile.TemporaryDirectory(prefix="merlin-dispatch-") as temporary:
        path = Path(temporary) / "candidates.json"
        path.write_text(json.dumps(candidates))
        environment["MERLIN_DISPATCH_CANDIDATES"] = str(path)
        yield environment


@contextlib.contextmanager
def _context(argv, repo: Path, values: dict, environment: dict):
    """``values`` plus ``context``: the ``merlin.oot.context`` file, when the command asks for ``{context}``.

    A caller compiling part of a model passes ``bundle`` in ``values`` so the context carries its recipe."""
    if not any("{context}" in a for a in argv) or "context" in values:
        yield values
        return
    from merlin.oot.repository.hooks import context_file, recipe_of

    recipe = recipe_of(Path(values["bundle"])) if values.get("bundle") else None
    with context_file(repo, load(repo), recipe=recipe,
                      candidates=environment.get("MERLIN_DISPATCH_CANDIDATES")) as path:
        yield {**values, "context": str(path)}


def _run(
    argv: tuple[str, ...], repo: Path, values: dict[str, str], timeout_s: float, jail=None, env: dict | None = None
) -> str:
    """Run a manifest command (with ``env`` added to the environment); return "" on success, else why it failed."""
    values = {"python": sys.executable, "repo": str(repo), **values}
    try:
        with _compile_env(values, env) as environment, _context(argv, repo, values, environment) as values:
            command = [*(jail or []), *(a.format(**values) if "{" in a else a for a in argv)]
            proc = subprocess.run(
                command, cwd=repo, capture_output=True, text=True, timeout=timeout_s, env=environment
            )
    except subprocess.TimeoutExpired:
        return f"timed out after {timeout_s:.0f}s"
    except OSError as exc:
        return f"could not start {command[0]}: {exc}"
    if proc.returncode != 0:
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        errors = [line.strip() for line in lines if "error" in line.lower()]
        return f"exit {proc.returncode}: " + " | ".join(errors[-2:] or lines[-3:])
    return ""


def _check_record(plan, out: Path) -> str:
    """Check compile.json against the (possibly composed) chain of ``plan``, a composition.Composition."""
    try:
        record = json.loads((out / "compile.json").read_text())
    except FileNotFoundError:
        return "no compile.json written"
    except json.JSONDecodeError as exc:
        return f"compile.json is not JSON: {exc}"
    if record.get("schema") != COMPILE_SCHEMA:
        return f"compile.json schema is not {COMPILE_SCHEMA}"
    stages = record.get("stages") or []
    want = plan.levels
    got = [s.get("level") for s in stages]
    if got != want:
        return f"stages {got} do not follow the chain {want}"
    names = plan.dialects
    for stage in stages:
        path = out / str(stage.get("ir", ""))
        if not path.is_file() or not path.read_text().strip():
            return f"stage {stage['level']}: IR file {stage.get('ir')!r} is missing or empty"
        prefix = "llvm." if stage["level"] == OUTPUT else names[stage["level"]] + "."
        if not _has_ops(path.read_text(), prefix):
            return f"stage {stage['level']}: {stage['ir']} holds no {prefix}* operations, so this level was skipped"
    final = (out / str(stages[-1]["ir"])).read_text()
    leftover = [p for p in ("linalg.", "tensor.", "merlin_iface.", *(n + "." for n in names.values()))
                if _has_ops(final, p)]
    if leftover:
        return f"the final stage is not fully lowered: it still holds {', '.join(x + '*' for x in leftover)} operations"
    reported = record.get("passes") or []
    missing = [s.conversion.pass_name for s in plan.steps if s.conversion.pass_name not in reported]
    if missing:
        return f"passes not reported in compile.json: {', '.join(missing)}"
    from merlin.oot.repository.hooks import check_record
    from merlin.oot.repository.hooks import load as load_hooks

    return check_record(load_hooks(plan.root, plan.manifest), record, plan) or _check_artifact(record, out)


ARTIFACT_SUFFIXES = (".o", ".s", ".S")
ABIS = ("merlin.c",)


def _check_artifact(record: dict, out: Path) -> str:
    """The optional ``artifact`` must be an object or assembly file in ``out`` with a known ``abi``."""
    if "artifact" not in record:
        return ""
    artifact = record.get("artifact")
    if not isinstance(artifact, str) or Path(artifact).suffix not in ARTIFACT_SUFFIXES:
        return f"artifact {artifact!r} is not an object or assembly file ({', '.join(ARTIFACT_SUFFIXES)})"
    path = (out / artifact).resolve()
    if not path.is_relative_to(out.resolve()) or not path.is_file() or path.stat().st_size == 0:
        return f"artifact {artifact!r} is missing, empty or outside the output directory"
    if record.get("abi") not in ABIS:
        return f"artifact abi {record.get('abi')!r} is not one of {', '.join(ABIS)}"
    return ""


def _has_ops(text: str, prefix: str) -> bool:
    """Whether ``text`` holds an operation of ``prefix`` at the start of a statement (not in a comment or string)."""
    op = re.escape(prefix) + r"\w"
    return re.search(rf'^\s*(?:%[^=\n]*=\s*)?(?:"{op}|{op})', text, re.M) is not None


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
