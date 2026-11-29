"""Execute what a compiler produced and check its numbers: ``merlin oot run``.

``check`` and ``probe`` confirm that a repository lowers fresh programs through
every level; neither executes the output, so a well-formed but wrong instruction
stream passes them. A cheap tier may eliminate; it may never certify. This module
runs each compiled program on an engine (Spike, or the cycle-accurate Verilator
simulation of the SoC) and compares every output element with Merlin's reference.

The C ABI ``merlin.c.v1``. The compiler's ``compile.json`` names an ``artifact``
(an object file or assembly for RV64GC, ``lp64d``, ``medany``) that defines::

    void forward(<one const pointer per argument>, <one pointer per result>);

in the order of the program's ``func.func @forward`` signature. Every array is
row-major with the tensor's static shape and element type (``i8`` is ``int8_t``,
``i32`` is ``int32_t``) and 64-byte aligned. For the probe's families::

    matmul:      void forward(const int8_t *lhs, const int8_t *rhs, int32_t *out);
    matmul_bias: void forward(const int8_t *lhs, const int8_t *rhs, const int32_t *bias, int32_t *out);

``forward`` returns once its outputs are in memory (an accelerator must be fenced
first). It runs bare metal in machine mode, with the FPU, vector unit and RoCC
accelerators enabled.

For each program drawn (as the probe draws them), ``run``:

1. compiles it with the repository's driver, sandboxed when asked; the command sees
   ``RISCV`` and the RISC-V GCC toolchain on ``PATH``;
2. computes the expected outputs with ``merlin.verification.reference`` on seeded
   random inputs;
3. writes a harness that embeds inputs and expected outputs, reads ``mcycle`` around
   one call to ``forward``, compares every element, prints the result and exits
   through ``tohost``, and links it with riscv-tests' ``crt.S``, ``syscalls.c`` and
   ``test.ld``;
4. runs the ELF on the engine with a time limit.

Engines live in :mod:`merlin.oot.engines`, each with a fidelity (functional,
approximate, rtl, fpga) that the verdict reports beside the cycle counts. Before any
work the engine's build is checked against its pin (:mod:`merlin.oot.engines.pins`);
a mismatch is a grader error unless ``unpinned``, and the verdict records the result
as ``metrics.engine_build``.

The ELFs are self-checking, so the same files run on FireSim with ``fpga-run-elf``.
Tools come from the chipyard checkout ``$MERLIN_EXT_CHIPYARD`` (environment or
``.env``): the toolchain in ``$RISCV`` or its ``.conda-env/riscv-tools``, and Spike
from there, with ``--extension=<target>`` when ``lib<target>.so`` is installed beside
it. The Verilator simulator is ``$MERLIN_<TARGET>_VERILATOR``, else
``sims/verilator/simulator-chipyard.harness-<Target>RocketConfig``; the gsim emulator is
``$MERLIN_<TARGET>_GSIM`` (or ``$MERLIN_GSIM_EMU_<TARGET>``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from merlin.common.paths import env as config_env
from merlin.common.paths import target_env_name
from merlin.oot import engines
from merlin.oot.composition import resolve
from merlin.oot.engines import MARKER, Job, ToolsMissing, pins, read_result
from merlin.oot.manifest import load
from merlin.oot.probe import ABIS, Program, _check_record, _jail, _run, draw, eval_seed
from merlin.verification import reference

ABI = ABIS[0]
ENGINES = engines.names()
CTYPES = {"i8": "int8_t", "i16": "int16_t", "i32": "int32_t", "i64": "int64_t"}
GCC = "riscv64-unknown-elf-gcc"
CFLAGS = (
    "-march=rv64gc", "-mabi=lp64d", "-mcmodel=medany", "-static", "-nostdlib", "-nostartfiles", "-O2", "-std=gnu99",
    "-fno-common", "-fno-builtin-printf", "-fno-tree-loop-distribute-patterns", "-DPREALLOCATE=1",
    "-Wl,--no-warn-rwx-segments",
)  # fmt: skip


# ---- the ABI and the harness ------------------------------------------------------------------


@dataclass(frozen=True)
class Param:
    """One pointer parameter of ``forward``: an argument, or a result written through ``out``."""

    name: str
    element: str
    shape: tuple[int, ...]
    output: bool = False

    @property
    def ctype(self) -> str:
        if self.element not in CTYPES:
            raise ValueError(f"{self.name}: element type {self.element} has no merlin.c.v1 mapping")
        return CTYPES[self.element]

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    def declaration(self) -> str:
        return f"{'' if self.output else 'const '}{self.ctype} *{self.name}"


def signature(text: str) -> list[Param]:
    """The parameters of ``forward`` under ``merlin.c.v1``: the function's arguments, then its results."""
    module = reference.parse(text)
    func = next(op for op in module.walk() if op.name == "func.func" and op.sym_name.data == "forward")
    kind = func.function_type
    params = [
        Param(arg.name_hint or f"arg{i}", str(t.element_type), tuple(int(d) for d in t.get_shape()))
        for i, (arg, t) in enumerate(zip(func.body.blocks[0].args, kind.inputs.data, strict=True))
    ]
    outputs = kind.outputs.data
    for i, t in enumerate(outputs):
        name = "out" if len(outputs) == 1 else f"out{i}"
        params.append(Param(name, str(t.element_type), tuple(int(d) for d in t.get_shape()), output=True))
    return params


def prototype(params: list[Param]) -> str:
    return f"void forward({', '.join(p.declaration() for p in params)})"


def inputs_for(params: list[Param], seed: int, index: int) -> list[np.ndarray]:
    """Seeded inputs: full-range int8, and wider integers within +-2^20 (a bias stays a bias)."""
    rng = np.random.default_rng([seed, index])
    arrays = []
    for p in params:
        if p.output:
            continue
        info = np.iinfo(reference.storage_dtype(p.element))
        low, high = max(info.min, -(2**20)), min(info.max, 2**20)
        arrays.append(rng.integers(low, high, size=p.shape, endpoint=True, dtype=info.dtype))
    return arrays


HARNESS = """/* merlin oot run: {name}. Calls forward() once, timed with mcycle, and checks every output element. */
#include <stdint.h>
#include <stdio.h>

{prototype};

{arrays}
static inline uint64_t mcycle(void) {{
  uint64_t value;
  __asm__ volatile("csrr %0, mcycle" : "=r"(value));
  return value;
}}

int main(void) {{
  uint64_t start = mcycle();
  forward({call});
  uint64_t cycles = mcycle() - start;
  __asm__ volatile("fence" ::: "memory");
  long bad = 0;
{checks}  printf("{marker} cycles=%lu mismatches=%ld\\n", (unsigned long)cycles, bad);
  return bad != 0;
}}
"""
CHECK = """  for (long i = 0; i < {size}; i++)
    if ({name}[i] != {name}_expected[i] && bad++ == 0)
      printf("{marker} first mismatch: {name}[%ld] = %ld, expected %ld\\n", i, (long){name}[i],
             (long){name}_expected[i]);
"""


def _array(ctype: str, name: str, values: np.ndarray, *, const: bool = True) -> str:
    numbers = [str(int(v)) for v in np.asarray(values).ravel()]
    rows = ",\n  ".join(", ".join(numbers[i : i + 24]) for i in range(0, len(numbers), 24))
    qualifier = "static const " if const else ""
    return f"{qualifier}{ctype} {name}[{len(numbers)}] __attribute__((aligned(64))) = {{\n  {rows}\n}};\n"


def harness(name: str, params: list[Param], inputs: list[np.ndarray], expected: list[np.ndarray]) -> str:
    """The C source that calls ``forward`` on ``inputs`` and compares its outputs with ``expected``."""
    arrays = [_array(p.ctype, p.name, x) for p, x in zip([p for p in params if not p.output], inputs, strict=True)]
    checks = []
    for p, want in zip([p for p in params if p.output], expected, strict=True):
        arrays.append(_array(p.ctype, f"{p.name}_expected", want))
        # A sentinel, not zeros, so a forward() that writes nothing cannot pass on an all-zero result.
        fill = f"{{[0 ... {p.size - 1}] = ({p.ctype})0x5a5a5a5a}}"
        arrays.append(f"{p.ctype} {p.name}[{p.size}] __attribute__((aligned(64))) = {fill};\n")
        checks.append(CHECK.format(size=p.size, name=p.name, marker=MARKER))
    return HARNESS.format(
        name=name, prototype=prototype(params), arrays="\n".join(arrays), call=", ".join(p.name for p in params),
        checks="".join(checks), marker=MARKER,
    )  # fmt: skip


# ---- tools and engines ------------------------------------------------------------------------


@dataclass(frozen=True)
class Tools:
    """Where the toolchain, riscv-tests and the engines are on this host."""

    bin: Path
    tests: Path
    chipyard: Path | None = None

    @classmethod
    def find(cls) -> Tools:
        root = config_env("MERLIN_EXT_CHIPYARD")
        chipyard = Path(root) if root else None
        bins = [Path(r) / "bin" for r in [config_env("RISCV")] if r]
        tests = []
        if chipyard is not None:
            bins.append(chipyard / ".conda-env" / "riscv-tools" / "bin")
            gemmini = chipyard / "generators" / "gemmini" / "software" / "gemmini-rocc-tests"
            tests = [chipyard / "toolchains" / "riscv-tools" / "riscv-tests", gemmini / "riscv-tests"]
        found = next((b for b in bins if (b / GCC).is_file()), None)
        common = next((t for t in tests if (t / "benchmarks" / "common" / "crt.S").is_file()), None)
        if found is None or common is None:
            raise ToolsMissing(
                f"no {GCC} or riscv-tests: set MERLIN_EXT_CHIPYARD (environment or .env) to a chipyard checkout"
            )
        return cls(found, common, chipyard)

    def compile_env(self) -> dict[str, str]:
        """What a compile command sees: ``RISCV`` and the toolchain first on ``PATH``.

        The chipyard toolchain ships an older ``llc``, so ``LLVM_BIN`` names Merlin's LLVM
        (``$MERLIN_MLIR_INSTALL/bin``) for compilers that generate code with it, unless set.
        """
        env = {"RISCV": str(self.bin.parent), "PATH": f"{self.bin}{os.pathsep}{os.environ.get('PATH', '')}"}
        mlir = config_env("MERLIN_MLIR_INSTALL")
        if not os.environ.get("LLVM_BIN") and mlir and (Path(mlir) / "bin" / "llc").exists():
            env["LLVM_BIN"] = str(Path(mlir) / "bin")
        return env

    def link(self, sources: list[Path], elf: Path) -> str:
        common = self.tests / "benchmarks" / "common"
        command = [
            str(self.bin / GCC), *CFLAGS, f"-I{self.tests / 'env'}", f"-I{common}", "-T", str(common / "test.ld"),
            *map(str, sources), str(common / "crt.S"), str(common / "syscalls.c"), "-lgcc", "-o", str(elf),
        ]  # fmt: skip
        proc = subprocess.run(command, capture_output=True, text=True)
        return "" if proc.returncode == 0 else " | ".join(proc.stderr.strip().splitlines()[-3:])

    def command(self, engine: str, elf: Path, target: str, *, isa: str | None = None) -> list[str]:
        """The command ``engine`` runs ``elf`` with; raises ToolsMissing when this host lacks it."""
        return engines.get(engine).command(self, elf, target, isa=isa)

    def simulator(self, target: str) -> Path:
        configured = config_env(target_env_name(target, "verilator"))
        default = None
        if self.chipyard is not None:
            config = "".join(w.capitalize() for w in target.split("_")) + "RocketConfig"
            default = self.chipyard / "sims" / "verilator" / f"simulator-chipyard.harness-{config}"
        sim = Path(configured) if configured else default
        if sim is None or not sim.is_file() or self.chipyard is None:
            raise ToolsMissing(f"no Verilator simulator for {target}: set {target_env_name(target, 'verilator')}")
        return sim


# ---- running programs -------------------------------------------------------------------------


@dataclass
class Outcome:
    program: str
    family: str
    shape: dict[str, int]
    passed: bool
    detail: str = ""
    cycles: int | None = None
    elf: str | None = None
    sha256: str | None = None
    seconds: float = 0.0
    # What the engine measured beyond the cycle count (see merlin.oot.engines).
    profile: dict = field(default_factory=dict)


@dataclass
class RunReport:
    engine: str
    seed: int
    programs: list[dict] = field(default_factory=list)
    results: list[Outcome] = field(default_factory=list)
    build_error: str | None = None
    out: str = ""
    # How the engine build compares with its pin (merlin.oot.engines.pins.check).
    engine_build: dict | None = None

    @property
    def passed(self) -> bool:
        return self.build_error is None and bool(self.results) and all(r.passed for r in self.results)

    def to_dict(self) -> dict:
        return {**asdict(self), "passed": self.passed}


def run(
    repo: Path,
    *,
    engine: str = "spike",
    count: int = 4,
    seed: int | None = None,
    families: tuple[str, ...] | None = None,
    sandbox: bool = False,
    out: Path | None = None,
    timeout_s: float = 300.0,
    max_dim: int = 96,
    isa: str | None = None,
    tools: Tools | None = None,
    unpinned: bool = False,
) -> RunReport:
    """Compile, link and execute ``count`` fresh programs on ``engine``; check every output element.

    Raises ToolsMissing when this host lacks the engine, and PinMismatch when its build is not
    the pinned one (unless ``unpinned``), both before any work.
    """
    runner = engines.get(engine)
    manifest = load(repo)
    plan = resolve(repo)
    tools = tools or Tools.find()
    tools.command(engine, Path("forward.elf"), manifest.target, isa=isa)  # raises ToolsMissing before any work
    engine_build = pins.check(runner, tools, manifest.target, unpinned=unpinned)
    seed = eval_seed(seed)
    programs = draw(count, seed, kinds=tuple(families or manifest.accepts), max_dim=max_dim, unit=manifest.target)
    out = (out or default_out(engine, seed)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = RunReport(engine, seed, [p.describe() for p in programs], out=str(out), engine_build=engine_build)
    jail = _jail(()) if sandbox else None
    env = tools.compile_env()
    if manifest.build:
        report.build_error = _run(manifest.build, repo, {}, timeout_s * 4, jail, env) or None
        if report.build_error:
            return report
    options = dict(tools=tools, engine=engine, target=manifest.target, timeout_s=timeout_s, jail=jail, env=env,
                   isa=isa)  # fmt: skip
    if runner.batch == 1:
        for index, program in enumerate(programs):
            start = time.monotonic()
            outcome = _one(repo, manifest.compile, plan, program, index, seed, out / program.name, **options)
            outcome.seconds = round(time.monotonic() - start, 2)
            report.results.append(outcome)
        return report
    # A batching engine (a remote one) gets every program built first, then the ELFs in groups.
    jobs = []
    for index, program in enumerate(programs):
        outcome, job = _build(repo, manifest.compile, plan, program, index, seed, out / program.name, **options)
        report.results.append(outcome)
        if job:
            job.unpinned = unpinned
            jobs.append(job)
    for first in range(0, len(jobs), runner.batch):
        start = time.monotonic()
        group = jobs[first : first + runner.batch]
        runner.execute(tools, group, timeout_s)
        for job in group:
            job.outcome.seconds = round(time.monotonic() - start, 2)
    return report


def default_out(engine: str, seed: int) -> Path:
    """``$MERLIN_LOOP_RUN_DIR/oot-run/<round>-<engine>-seed<S>`` inside a run, else a fresh temporary directory."""
    run_dir = os.environ.get("MERLIN_LOOP_RUN_DIR")
    if not run_dir:
        return Path(tempfile.mkdtemp(prefix="merlin-oot-run-"))
    if os.environ.get("MERLIN_FINAL") == "1":
        tag = "final"
    elif os.environ.get("MERLIN_LOOP_ROUND", "").isdigit():
        tag = f"round-{int(os.environ['MERLIN_LOOP_ROUND']):03d}"
    else:
        tag = time.strftime("%Y%m%d-%H%M%S")
    return Path(run_dir) / "oot-run" / f"{tag}-{engine}-seed{seed}"


def baseline_repo(given: Path | None, from_env: bool) -> Path | None:
    """The repository to compare against: ``given``, else ``$MERLIN_BASELINE`` when the tier opted in.

    The architect sets ``MERLIN_BASELINE`` (the seed version) for every tier of a seeded run;
    only a tier that passes ``--baseline-from-env`` uses it, so no tier changes meaning by accident.
    """
    if given is not None or not from_env:
        return given
    value = os.environ.get("MERLIN_BASELINE", "").strip()
    return Path(value) if value else None


def _one(repo, command, plan, program: Program, index: int, seed: int, dest: Path, *, tools: Tools, engine: str,
         target: str, timeout_s: float, jail, env, isa, inputs: list[np.ndarray] | None = None,
         goldens: list[np.ndarray] | None = None) -> Outcome:  # fmt: skip
    outcome, job = _build(repo, command, plan, program, index, seed, dest, tools=tools, engine=engine, target=target,
                          timeout_s=timeout_s, jail=jail, env=env, isa=isa, inputs=inputs, goldens=goldens)  # fmt: skip
    if job is not None:
        engines.get(engine).execute(tools, [job], timeout_s)
    return outcome


def _build(repo, command, plan, program: Program, index: int, seed: int, dest: Path, *, tools: Tools, engine: str,
           target: str, timeout_s: float, jail, env, isa, inputs: list[np.ndarray] | None = None,
           goldens: list[np.ndarray] | None = None) -> tuple[Outcome, Job | None]:  # fmt: skip
    """Compile ``program``, write its harness and link the ELF: the outcome so far, and the job to execute."""
    outcome = Outcome(program.name, program.family, program.shape, False)
    work = Path(tempfile.mkdtemp(prefix="merlin-oot-run-"))
    try:
        # Compile in a temporary directory: sandboxed code may write only there and to the repository.
        source, compiled = work / f"{program.name}.mlir", work / "out"
        source.write_text(program.text)
        compiled.mkdir()
        error = _run(command, repo, {"input": str(source), "out": str(compiled)}, timeout_s, jail, env)
        error = error or _check_record(plan, compiled)
        if error:
            outcome.detail = f"compile: {error}"
            return outcome, None
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(compiled, dest / "compile")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    record = json.loads((dest / "compile" / "compile.json").read_text())
    if not record.get("artifact"):
        outcome.detail = f"compile.json names no artifact: nothing to execute (see the {ABI} ABI)"
        return outcome, None
    params = signature(program.text)
    if inputs is None:
        inputs = inputs_for(params, seed, index)
    if goldens is None:
        expected = reference.evaluate(reference.parse(program.text), inputs)
        (dest / "harness.c").write_text(harness(program.name, params, inputs, expected))
        sources = [dest / "harness.c"]
    else:
        from merlin.oot.phase import harness as phase_harness

        sources = phase_harness(dest, params, inputs, goldens)
    elf = dest / f"{program.name}.elf"
    error = tools.link([*sources, dest / "compile" / record["artifact"]], elf)
    if error:
        outcome.detail = f"link: {error}"
        return outcome, None
    outcome.elf, outcome.sha256 = str(elf.resolve()), hashlib.sha256(elf.read_bytes()).hexdigest()
    return outcome, Job(elf, dest, target, outcome, isa)


# ---- the verdict ------------------------------------------------------------------------------


def geomean(values) -> float | None:
    values = [v for v in values if v and v > 0]
    return round(math.exp(sum(math.log(v) for v in values) / len(values)), 3) if values else None


def verdict(report: RunReport, baseline: RunReport | None = None) -> dict:
    """A grading verdict: one check per program, cycles (and speedups over ``baseline``) and the ELFs."""
    others = {r.program: r for r in baseline.results} if baseline else {}
    checks, cycles, speedups, profiles = [], {}, {}, {}
    for r in report.results:
        passed, detail = r.passed, r.detail
        if r.passed:
            cycles[r.program] = r.cycles
        if r.profile:
            profiles[r.program] = r.profile
        if baseline is not None:
            b = others.get(r.program)
            passed = passed and b is not None and b.passed
            if b is not None and not b.passed:  # a failing check is shown at every level: no cycles in it
                detail = f"{'correct' if r.passed else detail}; baseline failed: {b.detail}"
            if passed and r.cycles and b.cycles:  # an approximate engine may have no estimate for either
                speedups[r.program] = round(b.cycles / r.cycles, 4)
                detail += f", baseline {b.cycles} cycles, speedup {speedups[r.program]}x"
        checks.append({"name": r.program, "passed": passed, "detail": detail})
    for name, failed in (("build", report.build_error), ("baseline build", baseline and baseline.build_error)):
        if failed:
            checks.insert(0, {"name": name, "passed": False, "detail": failed})
    fidelity = engines.get(report.engine).fidelity
    engine_build = report.engine_build or {"pinned": False, "state": "unchecked"}
    metrics = {"cycles": geomean(cycles.values()), "cycles_by_program": cycles, "engine": report.engine,
               "fidelity": fidelity, "engine_build": engine_build}  # fmt: skip
    if profiles:
        metrics["profile_by_program"] = profiles
    if baseline is not None:
        metrics["baseline_cycles"] = geomean(r.cycles for r in baseline.results if r.passed)
        metrics["speedup"], metrics["speedup_by_program"] = geomean(speedups.values()), speedups
    artifacts = [{"path": r.elf, "sha256": r.sha256, "run": f"fpga-run-elf {r.elf} {r.program}"}
                 for r in report.results if r.elf]  # fmt: skip
    passed = bool(checks) and all(c["passed"] for c in checks)
    correct = sum(c["passed"] for c in checks)
    # The summary says only what is correct: the agent's brief shows it at every feedback level, while
    # cycles and speedups (in metrics) reach the agent only at the performance level.
    summary = f"{correct}/{len(checks)} programs correct on {report.engine} (seed {report.seed})"
    if report.engine_build is not None and not engine_build["pinned"]:
        summary += f"; engine build {engine_build['state']}, not pinned"
    return {"passed": passed, "summary": summary, "checks": checks, "metrics": metrics, "artifacts": artifacts,
            "seed": report.seed, "engine": report.engine, "programs": report.programs}  # fmt: skip


__all__ = [
    "ABI",
    "ENGINES",
    "MARKER",
    "Outcome",
    "Param",
    "RunReport",
    "Tools",
    "ToolsMissing",
    "baseline_repo",
    "harness",
    "inputs_for",
    "prototype",
    "read_result",
    "run",
    "signature",
    "verdict",
]
