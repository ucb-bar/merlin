"""Execute what a compiler produced and check its numbers: ``merlin oot run``.

``check`` and ``probe`` confirm that a repository lowers fresh programs through
every level; neither executes the output, so a well-formed but wrong instruction
stream passes them. A cheap tier may eliminate; it may never certify. This module
runs each compiled program on a simulator the target's design declares (functional,
cycle-approx, cycle-accurate or fpga-sim) and compares every output element with
Merlin's reference.

The C ABI ``merlin.c``. The final LLVM-dialect stage or declared RV64GC
object or assembly (``lp64d``, ``medany``) defines::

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
3. writes a harness that embeds inputs and expected outputs, reads the ``cycle`` counter
   (``rdcycle``) around one call to ``forward``, compares every element, prints the result and exits
   through ``tohost``, and links it with riscv-tests' ``crt.S``, ``syscalls.c`` and
   ``test.ld``;
4. runs the ELF on the engine with a time limit.

Programs are independent, so a run works on up to ``jobs`` of them at once (:func:`jobs_for`:
``--jobs``, else ``$MERLIN_OOT_JOBS``, else the host's CPU allowance, never more than the
programs): each worker compiles, links and executes one program on a local engine. The real limit
is the host's CPU pool (:mod:`merlin.common.cpu_pool`), shared with every other Merlin process:
a program's compile and link hold one CPU slot, and its simulation takes a place under the
engine's declared concurrency cap (``run.concurrency``) and then ``run.cpus`` slots
(:meth:`~merlin.oot.engines.Engine.hold`). Slots are taken at priority ``$MERLIN_CPU_PRIORITY``
(``--priority``; default ``grade``, ``check`` for an author's self-check). The most expensive
programs start first (:func:`expected_costs`), so the run does not end on one long straggler;
results keep the drawn order. An engine that batches (a remote one with one machine, FireSim)
gets its programs built in parallel and executed in groups, one group at a time, as before.

A run asks for a fidelity level (``fidelity``) or one simulator by name (``engine``).
The design's ``sims/<fidelity>.json`` lists the options for a level in preference order;
the first that is on this host and matches its pin runs, and the verdict records which
one, why any before it were skipped (``metrics.engine_choice``), its fidelity and its pin
state (``metrics.engine_build``). See :mod:`merlin.oot.engines`. No usable option, or a
named engine that is absent or differs from its pin (unless ``unpinned``), is a grader
error raised before any work.

The ELFs are self-checking, so the same files run on FireSim with ``fpga-run-elf``. The
toolchain they are linked with is :class:`~merlin.runtime.toolchain.Tools`.
"""

from __future__ import annotations

import gc
import json
import math
import multiprocessing
import os
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path

import numpy as np

from merlin.api import load_bundle, prepare
from merlin.compiler.frontend import Bundle
from merlin.compiler.normalize.weights import WeightLayout, bind_layouts
from merlin.common import cache, cpu_pool
from merlin.common.digest import sha256_file, sha256_text
from merlin.contracts import load_design
from merlin.oot.engines import (
    DEFAULT_FIDELITY,
    MARKER,
    STACK_OVERRUN_EXIT,
    Choice,
    Engine,
    Job,
    NotMeasured,
    Outcome,
    ToolsMissing,
    read_result,
    select,
)
from merlin.oot.grading.input import compile_case, design_path
from merlin.oot.grading.measurement import FRESH_ENV as FRESH_ENV, fresh, genuine_cycles
from merlin.oot.grading.probe import (
    ABIS,
    UNWRITTEN,
    Program,
    _jail,
    _run,
    draw,
    eval_seed,
    kinds_for,
)
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.forms import supports_region
from merlin.oot.repository.manifest import PLACED_INPUTS, load
from merlin.runtime import rv64_stack
from merlin.runtime.abi import Param, prototype, signature
from merlin.runtime.artifact import link_input
from merlin.runtime.host_phase import HostProfile
from merlin.runtime.output_checks import float_literal
from merlin.runtime.toolchain import Tools
from merlin.verification import reference
from merlin.verification.numerical import is_float, load_program

LoadIO = Callable[[], tuple[list[np.ndarray], list[np.ndarray]]]

ABI = ABIS[0]


def _interface_inputs(capture, program, interface, text, inputs, design, manifest):
    """Reproduce normalization's weight binding for a placed interface saved for the compiler of ``manifest``."""
    receipt = Path(interface).with_name("lowering.json")
    if not receipt.is_file():
        return inputs
    lowering = json.loads(receipt.read_bytes())
    if lowering["interface"]["sha256"] != sha256_text(text) or lowering["program"] != program:
        raise ValueError("lowering does not bind this interface and program")
    layouts = lowering["normalized"]["weight_layouts"]
    if not layouts:
        return inputs
    from merlin.compiler.normalize import normalize
    from merlin.compiler.pipeline import round_sums

    designs = [design] if manifest.outlined_dispatches else []
    supported = partial(supports_region, manifest)
    prepared, = prepare(replace(capture, programs=(capture.program(program),)), design=design)
    prepared, *_ = round_sums(prepared, capture, designs, supported, check_level="none", evaluate_bound=None)
    normalized = normalize(prepared, elementwise_designs=designs, supports_region=supported)
    if (lowering["normalized"]["prepared_sha256"] != normalized.prepared_sha256
            or layouts != normalized.record()["weight_layouts"]):
        raise ValueError("weight layouts differ from the captured program")
    return normalized.bind(inputs)


def run_interfaces(repo, bundle, program, variants, out, *, engine, design=None, sims=None, exact_float=False, timeout_s=300):
    """Compile and execute named interfaces on the same captured inputs and goldens."""
    repo, out = Path(repo), Path(out)
    if not variants or any(name in ("", ".", "..") or Path(name).name != name for name in variants):
        raise ValueError("interface variants must have local directory names")
    capture = bundle if isinstance(bundle, Bundle) else load_bundle(bundle)
    capture.program(program)
    tensors = load_program(capture.path, program, io_only=True)
    tools = Tools.find(repo=repo)
    chain = resolve(repo)
    target = chain.manifest.target
    choice = select(target, engine=engine, tools=tools, sims=sims)
    design = load_design(design_path(target, design))
    arms = {}
    out.mkdir(parents=True, exist_ok=False)
    for name, interface in variants.items():
        text = Path(interface).read_text()
        inputs = _interface_inputs(capture, program, interface, text, tensors.arguments, design, chain.manifest)
        case = Program(program, text, {}, bundle=capture, interface=True, exact_float=exact_float)
        result = _one(repo, chain.manifest.compile, chain, case, 0, 0, out / name,
                      tools=tools, engine=choice.engine, target=target, timeout_s=timeout_s, jail=None,
                      env=tools.compile_env(), isa=None, inputs=inputs, goldens=tensors.goldens)
        if not result.passed:
            raise ValueError(f"{target}/{name} on {engine}: {result.detail}")
        compiled = out / name / "compile"
        receipt = compiled / "compile.json"
        stages = json.loads(receipt.read_bytes())["stages"]
        arms[name] = asdict(result) | {
            "interface_sha256": sha256_text(text), "exact_float": exact_float,
            "compile_record_sha256": sha256_file(receipt),
            "stage_digests": {row["level"]: sha256_file(compiled / row["ir"]) for row in stages},
        }
    return choice, arms, sum(tensor.size for tensor in tensors.goldens)


# ---- the ABI and the harness ------------------------------------------------------------------


def inputs_for(params: list[Param], seed: int, index: int, *, bound: int = 2**20) -> list[np.ndarray]:
    """Seeded inputs: full-range int8, wider integers within ``bound`` (a bias stays a bias), floats standard normal."""
    rng = np.random.default_rng([seed, index])
    arrays = []
    for p in params:
        if p.output:
            continue
        if is_float(kind := reference.storage_dtype(p.element)):
            arrays.append(rng.standard_normal(size=p.shape).astype(kind))
            continue
        if p.element == "i1":
            arrays.append(rng.integers(0, 2, size=p.shape).astype(bool))
            continue
        info = np.iinfo(kind)
        low, high = max(info.min, -bound), min(info.max, bound)
        arrays.append(rng.integers(low, high, size=p.shape, endpoint=True, dtype=info.dtype))
    return arrays


def program_inputs(program: Program, params: list[Param], target: str, env, seed: int,
                   index: int) -> list[np.ndarray]:
    """The seeded inputs of one drawn program, the same in every tier that runs it. ``params`` is its signature.

    A ``dispatch_tile`` program whose design tile has a bounded reference domain (a block-scaled floating tile:
    finite codes, scale codes in range, partial sums that fit their lanes) gets operands inside that domain,
    because outside it the reference is undefined and the device need not agree with anything. A
    ``dispatch_region`` program is legal for every input value, so its integers are full range. Every other
    program gets :func:`inputs_for`.
    """
    if program.family == "dispatch_region":
        return inputs_for(params, seed, index, bound=2**64)
    if program.mapping is not None:
        from merlin.contracts import load_design
        from merlin.contracts.dialects.virtual import sample_virtual_tile
        from merlin.oot.grading.input import design_path

        design = load_design(design_path(target, program.design, env))
        operands = sample_virtual_tile(design, program.mapping, np.random.default_rng([seed, index]))
        if operands is not None:
            if [a.shape for a in operands] != [p.shape for p in params if not p.output]:
                raise ValueError(f"{program.name}: sampled operands disagree with the signature of {program.mapping}")
            return operands
    return inputs_for(params, seed, index)


#: After the call, the harness checks a digest of each input and the guard bytes around each input and output.
GUARD = 0xA5
DIGEST_BASE = 0x9E3779B97F4A7C15
MEMORY = f"""typedef uint64_t __attribute__((may_alias)) merlin_word;
static inline uint64_t merlin_mix(uint64_t digest, uint64_t word) {{
  return digest * {DIGEST_BASE:#x}u + (word ^ word >> 29);
}}
static uint64_t merlin_digest(const void *data, size_t size) {{
  const merlin_word *words = data;
  uint64_t digest = 0, rest = 0;
  for (size_t i = 0; i < size / 8; ++i) digest = merlin_mix(digest, words[i]);
  for (size_t i = size / 8 * 8; i < size; ++i) rest |= (uint64_t)((const unsigned char *)data)[i] << i % 8 * 8;
  return size % 8 ? merlin_mix(digest, rest) : digest;
}}
static int merlin_damaged(const unsigned char *guard, size_t size) {{
  const unsigned char *end = guard + size;
  for (; guard < end && (uintptr_t)guard % 8; ++guard) if (*guard != {GUARD:#x}) return 1;
  for (; end - guard >= 8; guard += 8) if (*(const merlin_word *)guard != {GUARD * 0x0101010101010101:#x}u) return 1;
  for (; guard < end; ++guard) if (*guard != {GUARD:#x}) return 1;
  return 0;
}}
"""


def digest(value: np.ndarray) -> int:
    """What ``merlin_digest`` returns for the bytes of ``value``: a polynomial in its mixed 64-bit words."""
    data = value.tobytes()
    words = np.frombuffer(data + bytes(-len(data) % 8), "<u8")
    powers = np.full(words.size, DIGEST_BASE, np.uint64)
    powers[:1] = 1
    return int(((words ^ words >> np.uint64(29)) * np.multiply.accumulate(powers)[::-1]).sum(dtype=np.uint64))


def guard_bytes(value: np.ndarray) -> int:
    """The size of the zone on each side of a tensor: more than one row of it, in whole 64-byte lines."""
    row = value.itemsize * (value.shape[-1] if value.ndim else 1)
    return (row // 64 + 2) * 64


def memory_checks(inputs, zoned) -> str:
    """C that reports an input that changed, from ``(name, value)``, and a write around a tensor, from
    ``(what, zones, bytes)`` with the C expressions of its two zones."""

    def check(condition, what):
        return f'  if ({condition}) {{ ++bad; printf("{MARKER} damage: {what}\\n"); }}\n'

    return "".join([
        *(check(f"merlin_digest({name}, {value.nbytes}) != {digest(value):#x}u", f"changed its input {name}")
          for name, value in inputs),
        *(check(f"merlin_damaged({zone}, {size})", f"wrote outside its {what}")
          for what, zones, size in zoned for zone in zones)])


COMPLETION = '  asm volatile ("fence rw, rw" ::: "memory");\n'
HARNESS = """/* merlin oot run: {name}. Time one complete forward() call, then check every output. */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

{memory}
{prototype};

{arrays}
// The user cycle counter: mcycle's read-only shadow on the cores, and the CSR a simulator's timing model
// answers (a Spike extension with a timing model returns modelled time for rdcycle).
static inline uint64_t cycle(void) {{
  uint64_t value;
  __asm__ volatile("rdcycle %0" : "=r"(value) :: "memory");
  return value;
}}

{stack_guard}
int main(void) {{
{initialize_stack}{prepare}  uint64_t start = cycle();
  forward({call});
{completion}  uint64_t cycles = cycle() - start;
  __asm__ volatile("fence" ::: "memory");
{check_stack}  long bad = 0;
{checks}  printf("{marker} cycles=%lu mismatches=%ld\\n", (unsigned long)cycles, bad);
  return bad != 0;
}}
"""
CHECK = """  for (long i = 0; i < {size}; i++)
    if ({name}[i] != {name}_expected[i] && bad++ == 0)
      printf("{marker} first mismatch: {name}[%ld] = %ld, expected %ld\\n", i, (long){name}[i],
             (long){name}_expected[i]);
"""


FLOAT_CHECK = """  {{
    long before = bad;
{check}    if (bad > before) printf("{marker} first mismatch: {name} differs beyond the float policy\\n");
  }}
"""


def _literals(ctype: str, values: np.ndarray) -> str:
    values = np.asarray(values)
    if values.dtype.kind == "V":  # a storage-only float (bf16, f8E4M3FN): the C ABI carries its raw words
        values = values.view(f"<u{values.dtype.itemsize}")
    if values.dtype.kind == "f":  # hexadecimal literals: exact, whatever the value
        numbers = [float_literal(float(v), ctype) for v in values.ravel()]
    else:
        numbers = [str(int(v)) for v in values.ravel()]
    return ",\n  ".join(", ".join(numbers[i : i + 24]) for i in range(0, len(numbers), 24))


def _array(ctype: str, name: str, values: np.ndarray, *, const: bool = True) -> str:
    qualifier = "static const " if const else ""
    return (f"{qualifier}{ctype} {name}[{np.size(values)}] __attribute__((aligned(64))) = "
            f"{{\n  {_literals(ctype, values)}\n}};\n")


def _guarded(ctype: str, name: str, size: int, fill: str, zone: int, *, const: str = "") -> str:
    """An array ``name`` between two guard zones, ``<name>_held.before`` and ``<name>_held.after``."""
    guard = f"{{[0 ... {zone - 1}] = {GUARD:#x}}}"
    return (
        f"static {const}struct {{ unsigned char before[{zone}]; {ctype} values[{size}] __attribute__((aligned(64))); "
        f"unsigned char after[{zone}]; }} {name}_held __attribute__((aligned(64))) = {{{guard}, {{{fill}}}, {guard}}};\n"
        f"{const}{ctype} *const {name} = {name}_held.values;\n")


def _stored(param: Param, values: np.ndarray) -> np.ndarray:
    """The bytes that :func:`_array`'s literals give an input. Every NaN is written as the same one."""
    values = np.asarray(values, reference.storage_dtype(param.element))
    return np.where(np.isnan(values), values.dtype.type(np.nan), values) if values.dtype.kind == "f" else values


def harness(name: str, params: list[Param], inputs: list[np.ndarray], expected: list[np.ndarray], *,
            exact_float: bool = False) -> str:
    """The C source that calls ``forward`` on ``inputs`` and compares its outputs with ``expected``.

    Integer outputs must match element for element; floating outputs as whole-phase grading compares
    them (:func:`merlin.runtime.output_checks.float_check`: exact, or within ``merlin.verification``'s float
    policy), since a compiler that follows the IR may still sum or fuse in another order. ``exact_float``
    drops that allowance. A BF16 or FP8 output starts as the complement of its golden, which that check
    looks for, because the sentinel of the other types can be an ordinary number there.
    """
    from merlin.runtime.output_checks import float_check, float_limits

    arrays, checks, held, zoned = [], [], [], []

    def guarded(kind, param, value, fill, const=""):
        zone = guard_bytes(value)
        arrays.append(_guarded(param.ctype, param.name, param.size, fill, zone, const=const))
        zoned.append((f"{kind} {param.name}", (f"{param.name}_held.before", f"{param.name}_held.after"), zone))

    for p, x in zip([p for p in params if not p.output], inputs, strict=True):
        guarded("input", p, np.asarray(x), _literals(p.ctype, x), "const ")
        held.append((p.name, _stored(p, x)))
    for p, want in zip([p for p in params if p.output], expected, strict=True):
        arrays.append(_array(p.ctype, f"{p.name}_expected", want))
        kind = np.dtype(reference.storage_dtype(p.element))
        limits = None if exact_float else float_limits(kind)
        # A sentinel, not zeros, so a forward() that writes nothing cannot pass on an all-zero result.
        fill = f"[0 ... {p.size - 1}] = ({p.ctype}){UNWRITTEN:#x}"
        if limits and kind.kind == "V":
            fill = _literals(p.ctype, ~np.asarray(want, kind).view(f"<u{kind.itemsize}"))
        guarded("result", p, want, fill)
        if limits:
            check = float_check(p.name, np.asarray(want, kind), limits)
            checks.append(FLOAT_CHECK.format(check=check, name=p.name, marker=MARKER))
        else:
            checks.append(CHECK.format(size=p.size, name=p.name, marker=MARKER))
    return HARNESS.format(
        name=name, prepare="", completion=COMPLETION, prototype=prototype(params), arrays="\n".join(arrays), call=", ".join(p.name for p in params),
        checks="".join(checks) + memory_checks(held, zoned), marker=MARKER, memory=MEMORY,
        **rv64_stack.fields(STACK_OVERRUN_EXIT),
    )  # fmt: skip


# ---- running programs -------------------------------------------------------------------------


@dataclass
class RunReport:
    engine: str
    seed: int
    programs: list[dict] = field(default_factory=list)
    results: list[Outcome] = field(default_factory=list)
    build_error: str | None = None
    out: str = ""
    # How the engine build compares with its declaration (merlin.oot.engines.declarations.check).
    engine_build: dict | None = None
    fidelity: str | None = None
    # Which option of the level ran and why earlier ones were skipped (merlin.oot.engines.choose).
    engine_choice: dict | None = None
    # How many programs were worked on at once (jobs_for).
    jobs: int = 1

    @classmethod
    def chosen(cls, choice: Choice, seed: int, programs: list[dict], out: str) -> RunReport:
        return cls(choice.engine.name, seed, programs, out=out, engine_build=choice.engine_build,
                   fidelity=choice.engine.fidelity, engine_choice=choice.choice)  # fmt: skip

    @property
    def passed(self) -> bool:
        return self.build_error is None and bool(self.results) and all(r.passed for r in self.results)

    def to_dict(self) -> dict:
        return {**asdict(self), "passed": self.passed,
                **tally([{"name": r.program, "passed": r.passed} for r in self.results])}  # fmt: skip


def run(
    repo: Path,
    *,
    engine: str | None = None,
    fidelity: str | None = None,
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
    sims: Path | None = None,
    design: Path | None = None,
    keep: bool = False,
    jobs: int | None = None,
    priority: int | None = None,
    deny: tuple[Path, ...] = (),
    confirm_engine: str | None = None,
) -> RunReport:
    """Compile, link and execute ``count`` fresh programs on the chosen engine; check every output element.

    Raises ToolsMissing when no option is usable (or the named engine is absent), and PinMismatch
    when a named engine's build is not the pinned one (unless ``unpinned``), both before any work.
    Unless ``keep``, the bulky files of passing programs are deleted once checked (:func:`prune`).
    Up to ``jobs`` programs are worked on at once (:func:`jobs_for`), each holding CPU slots at
    ``priority`` (default :func:`merlin.common.cpu_pool.priority`).
    """
    manifest = load(repo)
    plan = resolve(repo)
    tools = tools or Tools.find(repo=repo)
    choice = select(manifest.target, fidelity=fidelity, engine=engine, tools=tools, unpinned=unpinned, sims=sims,
                    design=design)  # fmt: skip
    runner = choice.engine
    confirmation = None
    if confirm_engine:
        confirmation = select(manifest.target, engine=confirm_engine, tools=tools, sims=sims, design=design)
        if (runner.fidelity != "cycle-approx" or runner.batch != 1 or not choice.engine_build.get("pinned")
                or confirmation.engine.fidelity != "cycle-accurate" or not confirmation.engine_build.get("pinned")):
            raise ValueError("runtime confirmation requires a pinned cycle model and pinned RTL engine")
    seed = eval_seed(seed)
    programs = draw(count, seed, kinds=kinds_for(families, manifest), max_dim=max_dim, unit=manifest.target,
                    manifest=manifest, design=design)
    out = (out or default_out(runner.name, seed)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = RunReport.chosen(choice, seed, [p.describe() for p in programs], str(out))
    identity = None if keep or confirmation else _identity(repo, manifest, report, tools, isa, batch=runner.batch)
    keys = [_key(identity, program, index, seed) if identity else None for index, program in enumerate(programs)]
    found = [_reused(key) if key else None for key in keys]
    if identity and all(found):  # nothing to compile, link or simulate: not even the repository's build
        report.results = found
        return report
    jail = _jail(deny) if sandbox else None
    env = tools.compile_env()
    if manifest.build:
        with cpu_pool.slot(priority=priority, label="build compiler"):
            report.build_error = _run(manifest.build, repo, {}, timeout_s * 4, jail, env) or None
        if report.build_error:
            return report
    options = dict(tools=tools, engine=runner, target=manifest.target, timeout_s=timeout_s, jail=jail, env=env,
                   isa=isa, priority=priority)  # fmt: skip
    costs = expected_costs(programs)
    todo = [index for index in range(len(programs)) if not found[index]]
    report.jobs = jobs_for(len(todo), jobs)
    if runner.batch == 1:

        def one(index: int) -> Outcome:
            result = _one(repo, manifest.compile, plan, programs[index], index, seed, out / programs[index].name,
                          **options)
            if confirmation and result.passed:
                confirm_runtime(result, confirmation, manifest.target, tools, timeout_s, isa)
            return result

        done = dict(zip(todo, ordered(one, todo, report.jobs, cost=costs.__getitem__), strict=True))
        for index in range(len(programs)):
            report.results.append(found[index] or done[index])
            if index in done:
                _remember(keys[index], done[index])
        return prune(report, out, keep=keep)
    # A batching engine (a remote one) gets every program built first (in parallel), then the ELFs in groups.
    def build(index: int) -> tuple[Outcome, Job | None]:
        return _build(repo, manifest.compile, plan, programs[index], index, seed, out / programs[index].name,
                      **options)  # fmt: skip

    queued = []
    for outcome, job in ordered(build, range(len(programs)), report.jobs, cost=costs.__getitem__):
        report.results.append(outcome)
        if job:
            job.unpinned = unpinned
            queued.append(job)
    for first in range(0, len(queued), runner.batch):
        start = time.monotonic()
        group = queued[first : first + runner.batch]
        runner.execute(tools, group, timeout_s)
        for job in group:
            job.outcome.seconds = round(time.monotonic() - start, 2)
    return prune(report, out, keep=keep)


def gave_no_result(outcome: Outcome) -> bool:
    """Whether the engine crashed on the program or the clock stopped it: another engine may still judge it."""
    crashed = not outcome.passed and outcome.cycles is None and "with no result (a trap, hang or crash)" in outcome.detail
    return outcome.passed is None or crashed


def confirm_runtime(result: Outcome, choice: Choice, target: str, tools: Tools, timeout_s: float,
                    isa: str | None = None) -> None:
    """Run the same self-checking binary on RTL. Keep the model's cycles separate."""
    elf = Path(result.elf)
    if sha256_file(elf) != result.sha256:
        raise ValueError("runtime confirmation ELF changed after timing")
    engine = choice.engine
    rtl = replace(result, passed=False, cycles=None, detail="", profile={})
    with engine.hold(label=f"confirm {engine.name} {result.program}"):
        start = time.monotonic()
        engine.execute(tools, [Job(elf, elf.parent, target, rtl, isa)], timeout_s)
        seconds = time.monotonic() - start
    result.seconds += seconds
    result.profile["runtime_confirmation"] = {
        "engine": engine.name, "engine_sha256": choice.engine_build["sha256"], "elf_sha256": result.sha256,
        "passed": rtl.passed, "cycles": rtl.cycles, "seconds": round(seconds, 3), "detail": rtl.detail,
    }
    if not rtl.passed:
        result.passed = rtl.passed
        result.detail = f"{engine.name} confirmation {'failed: ' if rtl.passed is False else ''}{rtl.detail}"


def escalate(repo: Path, report: RunReport, *, fidelity: str, count: int, families: tuple[str, ...] | None = None,
             max_dim: int = 96, sandbox: bool = False, timeout_s: float = 300.0, isa: str | None = None,
             tools: Tools | None = None, unpinned: bool = False, sims: Path | None = None, design: Path | None = None,
             jobs: int | None = None, priority: int | None = None, deny: tuple[Path, ...] = ()) -> RunReport:  # fmt: skip
    """Run again on ``fidelity`` each program ``report``'s engine read no result for (a trap, a crash or the time limit).

    For an engine that may reject code the hardware runs (one Spike extension crashed on
    the RTL-legal no-op address ``0xE0007FFF``; the vendored one does not, and escalation stays as the
    guard for any other gap): such a program is judged by ``fidelity`` instead of failing. Its
    outcome keeps no cycles (they would come from another engine), so it counts as correct or wrong
    but is left out of the geomean and the speedup (``metrics.untimed``); its profile says ``escalated``.
    The programs are drawn again as ``report`` drew them (same count, seed, families and bound).
    """
    crashed = [i for i, r in enumerate(report.results) if gave_no_result(r)]
    if not crashed:
        return report
    manifest, plan = load(repo), resolve(repo)
    tools = tools or Tools.find(repo=repo)
    choice = select(manifest.target, fidelity=fidelity, tools=tools, unpinned=unpinned, sims=sims, design=design)
    programs = draw(count, report.seed, kinds=kinds_for(families, manifest), max_dim=max_dim,
                    unit=manifest.target, manifest=manifest, design=design)  # fmt: skip
    out = Path(report.out) / f"escalated-{choice.engine.name}"
    jail = _jail(deny) if sandbox else None
    env = tools.compile_env()

    def one(index: int) -> Outcome:
        return _one(repo, manifest.compile, plan, programs[index], index, report.seed, out / programs[index].name,
                    tools=tools, engine=choice.engine, target=manifest.target, timeout_s=timeout_s, jail=jail,
                    env=env, isa=isa, priority=priority)  # fmt: skip

    for index, outcome in zip(crashed, ordered(one, crashed, jobs_for(len(crashed), jobs)), strict=True):
        first = report.results[index].detail
        verdict = "correct" if outcome.passed else outcome.detail
        outcome.detail = f"{verdict} on {choice.engine.name}; {report.engine} gave no result ({first[:200]})"
        outcome.profile["escalated"] = {"engine": choice.engine.name, "fidelity": fidelity, "cycles": outcome.cycles,
                                        "from": report.engine, "reason": first[:500]}  # fmt: skip
        outcome.cycles = None
        report.results[index] = outcome
    return report


JOBS_ENV = "MERLIN_OOT_JOBS"


def jobs_for(programs: int, given: int | None = None) -> int:
    """At most how many programs to work on at once: ``given``, else ``$MERLIN_OOT_JOBS``, else the CPU allowance.

    Never more than ``programs`` and never fewer than one. A worker waits for CPU slots in the host's
    pool (:mod:`merlin.common.cpu_pool`), which is the real limit, so the default is the whole
    allowance (:func:`~merlin.common.cpu_pool.capacity`). Inside a slot the caller already holds
    (a run started by a slot holder), no more than that slot's CPUs.
    """
    wanted = given
    if wanted is None:
        value = os.environ.get(JOBS_ENV, "").strip()
        wanted = int(value) if value.isdigit() else cpu_pool.capacity()
    if cpu_pool.held():
        wanted = min(wanted, cpu_pool.held())
    return max(1, min(wanted, programs))


_work = None  # what the forked workers of :func:`ordered` run; a fork inherits it, so it need not pickle


def _forked(item):
    return _work(item)


def _can_fork() -> bool:
    return threading.active_count() == 1  # a lock that another thread holds would stay locked in the fork


def ordered(work, items, jobs: int, *, cost=None, processes: bool = False) -> list:
    """``[work(item) for item in items]``, with up to ``jobs`` items at once; results in the items' order.

    Workers are threads, which suits work that waits for subprocesses. With ``processes`` they are forks of this
    process, because threads parse IR one at a time. The work of a fork changes nothing here but its result, which has
    to pickle.

    With ``cost`` (item -> number), the costliest items start first. Workers run inside a CPU slot the caller holds
    (:func:`merlin.common.cpu_pool.carry`). An exception in one item is raised after all finish.
    """
    global _work
    items, work = list(items), cpu_pool.carry(work)
    if jobs <= 1 or len(items) <= 1:
        return [work(item) for item in items]
    order = sorted(range(len(items)), key=lambda i: -cost(items[i])) if cost else range(len(items))
    if processes and _can_fork():
        _work, call = work, _forked
        workers = ProcessPoolExecutor(min(jobs, len(items)), mp_context=multiprocessing.get_context("fork"))
        gc.freeze()  # a collection in a fork would otherwise copy every page of this process
    else:
        call, workers = work, ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="merlin-oot-run")
    try:
        with workers as pool:
            futures = {i: pool.submit(call, items[i]) for i in order}
    finally:
        if call is _forked:
            _work = None
            gc.unfreeze()
    return [futures[i].result() for i in range(len(items))]


def expected_costs(programs: list[Program]) -> list[float]:
    """How long each program is expected to take, to start the longest first.

    The seconds its last recorded outcome took (the ``runs`` cache, any compiler) when every
    program has one, else its size (the product of its shape: MACs for a matmul).
    """
    names = {p.name for p in programs}
    recorded: dict[str, tuple[float, float]] = {}  # name -> (mtime, seconds) of its newest outcome
    runs = cache.root() / "runs"
    for entry in os.scandir(runs) if runs.is_dir() else ():
        name = entry.name.rsplit("-", 1)[0]
        if name not in names:
            continue
        try:
            mtime = entry.stat().st_mtime
            if mtime > recorded.get(name, (0.0, 0.0))[0]:
                seconds = float(json.loads(Path(entry.path, "outcome.json").read_text()).get("seconds") or 0.0)
                if seconds > 0:
                    recorded[name] = (mtime, seconds)
        except (OSError, ValueError):
            continue
    if programs and all(p.name in recorded for p in programs):
        return [recorded[p.name][1] for p in programs]
    return [float(math.prod(v for v in p.shape.values() if isinstance(v, int)) or 1) for p in programs]


#: Files whose code decides what a program's harness checks and how it is built.
_HARNESS_CODE = ("run.py", "probe.py", "phase.py", "../repository/driver.py", "../../runtime/output_checks.py",
                 "../../runtime/abi.py", "../../runtime/artifact.py", "../../runtime/toolchain.py",
                 "../../runtime/rv64_libc.c", "../../runtime/memref_copy.c", "../../runtime/bf16.c", "../../runtime/errno.c",
                 "../../runtime/rv64_stack.py", "../../runtime/host_calls.py", "../../runtime/host_phase.py",
                 # program_inputs draws a bounded tile's operands with these
                 "../../contracts/dialects/virtual.py", "../../contracts/numerics/mx_block.py")


def _identity(repo: Path, manifest, report: RunReport, tools: Tools, isa: str | None, *, batch: int) -> dict | None:
    """What, besides the program, decides a program's outcome; None when outcomes must not be reused.

    An outcome is reused only for a pinned engine build, a local engine, outside final tiers
    (``MERLIN_FINAL=1`` re-executes everything), unless ``$MERLIN_OOT_FRESH=1``, and not when the
    caller keeps the programs' files (``keep``: a reused outcome has none).
    """
    build = report.engine_build or {}
    if (getattr(manifest, "input", None) in PLACED_INPUTS or batch != 1 or not build.get("pinned")
            or fresh()):
        return None
    from merlin.oot.repository.versions import SNAPSHOT_IGNORE

    here = Path(__file__).parent
    code = [cache.sha256(here / name) for name in _HARNESS_CODE if (here / name).exists()]
    profile = getattr(tools, "profile", None) or HostProfile.load(repo)
    inputs = profile.device_link_inputs
    if getattr(tools, "native", None) is not None or any(not isinstance(item, Path) for item in inputs or ()):
        # Startup headers, linker scripts and driver tokens can depend on files outside the repo.
        return None
    try:
        link_inputs = None if inputs is None else [(str(path), cache.sha256(path)) for path in inputs]
    except OSError:
        return None  # Let the linker report a missing or unreadable input.
    return {
        "provider_link": [profile.target_triple, profile.object_flags, profile.compatible_triples,
                          link_inputs],
        "repository": cache.tree_digest(repo, ignore=SNAPSHOT_IGNORE),
        "compile": list(manifest.compile or ()), "build": list(manifest.build or ()), "target": manifest.target,
        "engine": report.engine, "engine_sha256": build.get("sha256"), "engine_sources": build.get("sources"),
        "engine_settings": build.get("build"), "isa": isa, "toolchain": str(getattr(tools, "bin", "")),
        "harness": cache.key("code", [*code, cache.sha256(Path(reference.__file__))]),
    }  # fmt: skip


def _key(identity: dict, program: Program, index: int, seed: int) -> str:
    return cache.key(program.name, {**identity, "program": program.text, "index": index, "seed": seed})


def _engine_identity(report: RunReport, engine: Engine, isa: str | None, timeout_s: float) -> dict | None:
    """What, besides the ELF, decides an execution; None when it must run again (as for :func:`_identity`)."""
    build = report.engine_build or {}
    if not build.get("pinned") or fresh():
        return None
    from merlin.oot.repository.versions import SNAPSHOT_IGNORE

    return {"engine": engine.name, "build": build, "run": engine.option.run, "isa": isa, "timeout_s": timeout_s,
            "code": cache.tree_digest(Path(__file__).parents[1] / "engines", ignore=SNAPSHOT_IGNORE)}


def _reused(key: str, same: str = "compiler, program") -> Outcome | None:
    entry = cache.lookup("runs", key)
    if entry is None:
        return None
    try:
        raw = json.loads((entry / "outcome.json").read_text())
    except (OSError, ValueError):
        return None
    saved = raw.get("seconds", 0.0)
    note = f" (reused: same {same} and engine build; {saved:.1f}s saved)"
    return Outcome(**{**raw, "reused": True, "pruned": True, "seconds": 0.0, "detail": raw.get("detail", "") + note})


def _remember(key: str | None, outcome: Outcome) -> None:
    """Publish an outcome the engine decided (a result was read), so the next identical run reuses it."""
    if key is None or outcome.cycles is None:
        return  # a compile, link, timeout or crash failure is cheap to repeat and may not repeat
    staging = Path(tempfile.mkdtemp(prefix=".outcome-", dir=cache.area("runs")))
    (staging / "outcome.json").write_text(json.dumps({**asdict(outcome), "reused": False, "pruned": False}))
    cache.publish("runs", key, staging, inputs={"program": outcome.program}, move=True)


#: Files a passing program keeps: its records, and logs small enough to read.
KEEP_SUFFIXES = (".json", ".log", ".txt")
KEEP_MAX = 256 << 10
KEEP_ENV = "MERLIN_OOT_KEEP"
CAP_ENV = "MERLIN_OOT_RUN_CAP"
DEFAULT_CAP = 512 << 20


def _thin(directory: Path) -> int:
    freed = 0
    for path in sorted(p for p in directory.rglob("*") if p.is_file() and not p.is_symlink()):
        size = path.stat().st_size
        if path.suffix in KEEP_SUFFIXES and size <= KEEP_MAX:
            continue
        path.unlink()
        freed += size
    return freed


def prune(report: RunReport, out: Path, *, keep: bool = False) -> RunReport:
    """Delete what a checked program no longer needs, so a round of runs stays small.

    A passing program keeps its records (``compile.json``, engine reports, small logs) and loses its
    ELF, objects and harness: they are regenerated from the seed, and the verdict keeps the ELF's
    sha256. A failing program keeps everything, its evidence, until the run directory exceeds
    ``$MERLIN_OOT_RUN_CAP`` bytes (default 512 MiB): then failing programs after the first two are
    thinned too. Nothing is deleted with ``keep``, ``$MERLIN_OOT_KEEP=1`` or in a final tier
    (``MERLIN_FINAL=1``), whose ELFs are the run's reproducible artifacts.
    """
    if keep or os.environ.get(KEEP_ENV) == "1" or os.environ.get("MERLIN_FINAL") == "1":
        return report
    for outcome in report.results:
        if outcome.passed and (out / outcome.program).is_dir():
            _thin(out / outcome.program)
            outcome.pruned = True
    cap = int(os.environ.get(CAP_ENV) or DEFAULT_CAP)
    failing = [o for o in report.results if not o.passed and (out / o.program).is_dir()]
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and not p.is_symlink())
    for outcome in failing[2:]:
        if size <= cap:
            break
        size -= _thin(out / outcome.program)
        outcome.pruned = True
    return report


def default_out(engine: str, seed: int) -> Path:
    """``$MERLIN_LOOP_RUN_DIR/oot-run/<round>-<engine>-seed<S>`` inside a run, else a fresh temporary directory."""
    run_dir = os.environ.get("MERLIN_LOOP_RUN_DIR")
    if not run_dir:
        return Path(tempfile.mkdtemp(prefix="merlin-oot-"))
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


def execute_job(engine: Engine, tools: Tools, job: Job, timeout_s: float) -> None:
    """Charge simulation to the built program, excluding time queued for a CPU."""
    start = time.monotonic()
    try:
        engine.execute(tools, [job], timeout_s)
    finally:
        job.outcome.seconds = round(job.outcome.seconds + (time.monotonic() - start), 2)


def _one(repo, command, plan, program: Program, index: int, seed: int, dest: Path, *, tools: Tools, engine: Engine,
         target: str, timeout_s: float, jail, env, isa, inputs: list[np.ndarray] | None = None,
         goldens: list[np.ndarray] | None = None, priority: int | None = None,
         expected: list[np.ndarray] | None = None, private: tuple[Path, ...] = (),
         load_io: LoadIO | None = None, reuse: tuple[Choice, Path, dict] | None = None) -> Outcome:  # fmt: skip
    """Build ``program`` (:func:`_build`), then execute it under the engine's share of the CPU pool."""
    level = cpu_pool.priority() if priority is None else priority
    outcome, job = _build(repo, command, plan, program, index, seed, dest, tools=tools, engine=engine, target=target,
                          timeout_s=timeout_s, jail=jail, env=env, isa=isa, inputs=inputs, goldens=goldens,
                          priority=level, expected=expected, private=private, load_io=load_io)  # fmt: skip
    if job is not None and reuse is not None:
        from merlin.oot.grading import execution_receipts

        choice, directory, checks = reuse
        if engine is not choice.engine:
            raise ValueError("execution receipt must use the selected engine")
        try:
            execution_receipts.execute(job, choice, tools, timeout_s, directory, checks, priority=level)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            outcome.passed = None if isinstance(exc, NotMeasured) else False
            outcome.cycles, outcome.detail = None, f"execution evidence: {exc}"
    elif job is not None:
        with engine.hold(priority=level, label=f"{engine.name} {program.name}"):
            execute_job(engine, tools, job, timeout_s)
    return outcome


def _build(repo, command, plan, program: Program, index: int, seed: int, dest: Path, *, tools: Tools, engine: Engine,
           target: str, timeout_s: float, jail, env, isa, inputs: list[np.ndarray] | None = None,
           goldens: list[np.ndarray] | None = None, priority: int | None = None,
           expected: list[np.ndarray] | None = None, private: tuple[Path, ...] = (),
           load_io: LoadIO | None = None) -> tuple[Outcome, Job | None]:  # fmt: skip
    """Compile ``program``, write its harness and link the ELF, holding one CPU slot: the outcome so far, and the job.

    ``inputs`` and ``expected`` (the reference outputs on them) may be computed once for several
    compilers of the same program (:mod:`merlin.oot.grading.versions`); by default they come from the seed.
    ``load_io`` reads the captured inputs and goldens under the build slot, so queued simulations
    only retain their linked harness.
    """
    level = cpu_pool.priority() if priority is None else priority
    with cpu_pool.slot(priority=level, label=f"compile {program.name}"):
        start = time.monotonic()
        outcome, job = _compile_and_link(repo, command, plan, program, index, seed, dest, tools=tools, target=target,
                                         timeout_s=timeout_s, jail=jail, env=env, isa=isa, inputs=inputs,
                                         goldens=goldens, expected=expected, private=private,
                                         load_io=load_io)  # fmt: skip
        outcome.seconds = round(time.monotonic() - start, 2)
        return outcome, job


def input_layouts(compiled, captured=None):
    """Read and validate the layout and packing records shared by phase and session linking."""
    interface = compiled / "input.interface.mlir"
    layouts, packs = [], []
    if interface.is_file():
        lowering = json.loads((compiled / "input.lowering.json").read_text())
        layouts = [WeightLayout.from_record(row) for row in lowering["normalized"]["weight_layouts"]]
        if len({layout.argument for layout in layouts}) != len(layouts):
            raise ValueError("duplicate physical input layout")
        if binding := lowering.get("native_binding"):
            from merlin.common.digest import canonical_sha256
            from merlin.runtime.packing import WeightPack

            record = binding["weight_packs"]
            adapter = binding["adapter"]
            if (captured is None or adapter["weight_packs_sha256"] != canonical_sha256(record)
                    or adapter["native_sha256"] != sha256_file(interface)
                    or adapter["placed_sha256"] != sha256_file(compiled / "input.placed.mlir")):
                raise ValueError("native weight packing does not match the placed program")
            packs = [WeightPack(tuple(p["sources"]), p["axis"], tuple(p["shape"])) for p in record]
    return layouts, packs


def compiled_inputs(compiled, inputs, captured=None):
    """Apply the compiler's public argument layout contract to original inputs."""
    from merlin.runtime.packing import pack_arguments

    layouts, packs = input_layouts(compiled, captured)
    if layouts:
        inputs = bind_layouts(layouts, inputs)
    return pack_arguments(captured, packs, inputs) if packs else inputs


def _grading_artifact(directory, record, count, tools, repo):
    profile = getattr(tools, "profile", None) or HostProfile.load(repo)
    artifact = link_input(directory, record, parameter_count=count, target_triple=profile.target_triple,
                          object_flags=profile.object_flags, compatible_triples=profile.compatible_triples,
                          default_startup=tools.native is None)
    if "host_compilation" in record and load(repo).host_compilation == "merlin":
        from merlin.runtime.toolchain import host_link_inputs

        return artifact, host_link_inputs(profile, include_device=True)
    return artifact, profile.device_link_inputs


def _peak_cycles(text: str, design: Path) -> int | None:
    from merlin.compiler.frontend import ir
    from merlin.contracts import load_design

    work = sum(math.prod(ir.matrix_shape(op)) for op in ir.parse(text).walk() if ir.integer_contraction(op))
    peak = load_design(design).peak_multiplications()
    return math.ceil(work / peak) if work and peak else None


def _compile_and_link(repo, command, plan, program: Program, index: int, seed: int, dest: Path, *, tools: Tools,
                      target: str, timeout_s: float, jail, env, isa, inputs: list[np.ndarray] | None,
                      goldens: list[np.ndarray] | None,
                      expected: list[np.ndarray] | None = None, private: tuple[Path, ...] = (),
                      load_io: LoadIO | None = None) -> tuple[Outcome, Job | None]:  # fmt: skip
    outcome = Outcome(program.name, program.family, program.shape, False)
    work = Path(tempfile.mkdtemp(prefix="merlin-oot-"))
    try:
        # Compile in a temporary directory: sandboxed code may write only there and to the repository.
        source, compiled = work / f"{program.name}.mlir", work / "out"
        compiled.mkdir()
        if private:
            jail = _jail(private)
        error = compile_case(_run, command, repo, plan, program, source, compiled, timeout_s, jail, env)
        if error:
            outcome.detail = f"compile: {error}"
            return outcome, None
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(compiled, dest / "compile", symlinks=bool(private))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    record = json.loads((dest / "compile" / "compile.json").read_text())
    original_params = signature(program.text)
    interface = dest / "compile" / "input.interface.mlir"
    params = signature(interface.read_text()) if interface.is_file() else original_params
    try:
        artifact, libraries = _grading_artifact(dest / "compile", record, len(params), tools, repo)
    except ValueError as exc:
        outcome.detail = f"link: {exc}"
        return outcome, None
    if load_io is not None:
        inputs, goldens = load_io()
    if inputs is None:
        inputs = program_inputs(program, original_params, target, env, seed, index)
    if goldens is None and expected is None:
        expected = reference.evaluate(reference.parse(program.text), inputs)
    inputs = compiled_inputs(dest / "compile", inputs, getattr(program.captured, "program", None))
    if goldens is None:
        (dest / "harness.c").write_text(harness(program.name, params, inputs, expected,
                                               exact_float=program.exact_float))
        sources = [dest / "harness.c"]
    else:
        from merlin.oot.grading.phase import harness as phase_harness

        sources = phase_harness(dest, params, inputs, goldens, exact_float=program.exact_float,
                                warmup=program.warmup, word_poison=program.word_poison)
    elf = dest / f"{program.name}.elf"
    from merlin.runtime import link_receipts

    error = link_receipts.link(tools, sources, artifact, elf, libraries)
    if error:
        outcome.detail = f"link: {error}"
        return outcome, None
    from merlin.oot.grading import forbidden
    from merlin.oot.grading.input import design_path

    design = design_path(target, program.design, env)
    if problem := forbidden.check_binary(elf, forbidden.load(target, design), timeout_s=timeout_s):
        outcome.detail = f"{forbidden.CODE}: {problem}"
        return outcome, None
    outcome.peak_cycles = _peak_cycles(program.text, design)
    outcome.elf, outcome.sha256 = str(elf.resolve()), sha256_file(elf)
    return outcome, Job(elf, dest, target, outcome, isa)


# ---- the verdict ------------------------------------------------------------------------------


def geomean(values) -> float | None:
    values = [v for v in values if v and v > 0]
    return round(math.exp(sum(math.log(v) for v in values) / len(values)), 3) if values else None


def tally(checks: list[dict]) -> dict:
    """How many programs passed, failed and were not measured (``passed`` None), and the names of the last."""
    states = [c["passed"] for c in checks]
    return {"counts": {"passed": states.count(True), "failed": states.count(False), "not_measured": states.count(None)},
            "not_measured": [c["name"] for c in checks if c["passed"] is None]}


def unmeasured(checks: list[dict]) -> str:
    """What a summary adds when a check was not measured, so nobody reads it as a wrong program; else nothing."""
    found = tally(checks)
    names = ", ".join(found["not_measured"])
    return f"; {found['counts']['failed']} failed, {found['counts']['not_measured']} not measured ({names})" if names else ""


def verdict(report: RunReport, baseline: RunReport | None = None, *, gate: bool = True,
            require_full_timing: bool = False, require_candidate_timing: bool = False) -> dict:
    """A grading verdict: one check per program, cycles (and speedups over ``baseline``) and the ELFs.

    With ``gate`` (``run --baseline``) a program passes only if the baseline passes it too, and a
    baseline build failure fails the verdict. Without it (``qualify --baseline``) the baseline only
    measures: its failures are listed in ``metrics.baseline_failed`` and change no check.

    A correct program the engine could not time (an estimate may be missing) is neither a failure nor
    free: it passes, it is left out of the geomeans and the speedup (taken over the programs both
    versions were timed on), and it is named in ``metrics.untimed`` (``untimed_count``) and the summary.

    A program the clock stopped is neither correct nor wrong: its check's ``passed`` is None, ``counts`` and
    ``not_measured`` keep it apart from the failures, and the verdict does not pass.

    Candidate timing can be required independently to let a compiler recover cases the baseline
    could not time. The speedup still uses only cases with a genuine estimate on both sides.
    """
    others = {r.program: r for r in baseline.results} if baseline else {}
    incorrect, timeouts = [], []
    checks, cycles, speedups, profiles, base_cycles, base_failed, untimed = [], {}, {}, {}, {}, {}, []
    for r in report.results:
        passed, detail = r.passed, r.detail
        if r.passed:
            cycles[r.program] = r.cycles
        if r.profile:
            profiles[r.program] = r.profile
        if baseline is not None:
            b = others.get(r.program)
            if b is not None and b.passed:
                base_cycles[r.program] = b.cycles
            else:
                base_failed[r.program] = b.detail if b is not None else (baseline.build_error or "not run")
            if gate:
                passed = passed and b is not None and b.passed
            if b is not None and not b.passed:  # a failing check is shown at every level: no cycles in it
                detail = f"{'correct' if r.passed and gate else detail}; baseline {'' if b.passed is None else 'failed: '}{b.detail}"
            if r.passed and b is not None and b.passed and r.cycles and b.cycles:  # an estimate may be missing
                speedups[r.program] = round(b.cycles / r.cycles, 4)
                detail += f", baseline {b.cycles} cycles, speedup {speedups[r.program]}x"
        checks.append({"name": r.program, "passed": passed, "detail": detail})
        b = others.get(r.program)
        if not passed:
            # Only engine evidence can distinguish an interrupted simulation from a bad result.
            timeout = r.profile.get("timeout_s")
            timed_out = r.passed is None or (not r.passed and r.cycles is None and type(timeout) in (int, float)
                                             and math.isfinite(timeout) and timeout > 0)
            if timed_out:
                timeouts.append(r.program)
            if not timed_out or (gate and baseline is not None and (b is None or not b.passed)):
                incorrect.append(r.program)
        if r.passed and (not r.cycles or (b is not None and b.passed and not b.cycles)):
            untimed.append(r.program)
    # Build and timing requirements can fail the verdict but are not programs.
    found = tally(checks)
    for name, failed in (("build", report.build_error), ("baseline build", gate and baseline and baseline.build_error)):
        if failed:
            incorrect.insert(0, name)
            checks.insert(0, {"name": name, "passed": False, "detail": failed})
    engine_build = report.engine_build or {"pinned": False, "state": "unchecked"}
    metrics = {"cycles": geomean(cycles.values()), "cycles_by_program": cycles, "engine": report.engine,
               "fidelity": report.fidelity, "engine_build": engine_build}  # fmt: skip
    if report.engine_choice is not None:
        metrics["engine_choice"] = report.engine_choice
    if report.fidelity != "functional" and any(r.peak_cycles for r in report.results):
        # A small measured share is still meaningful, especially for a mixed
        # host/device graph. Round for display only, after ranking candidates.
        shares = {r.program: 100 * r.peak_cycles / r.cycles for r in report.results
                  if r.passed and genuine_cycles(r.cycles) and r.peak_cycles}
        metrics["peak_percent_by_program"] = shares
        if shares and all(r.passed and genuine_cycles(r.cycles) for r in report.results):
            metrics["peak_percent"] = statistics.geometric_mean(shares.values())
    if profiles:
        metrics["profile_by_program"] = profiles
    if untimed:
        metrics["untimed"], metrics["untimed_count"] = untimed, len(untimed)
    if baseline is not None:
        metrics["baseline_cycles"] = geomean(r.cycles for r in baseline.results if r.passed)
        metrics["speedup"], metrics["speedup_by_program"] = geomean(speedups.values()), speedups
        metrics["baseline_cycles_by_program"], metrics["baseline_failed"] = base_cycles, base_failed
    if require_full_timing or require_candidate_timing:
        paired_required = require_full_timing and baseline is not None
        candidate_timed = {name for name, value in cycles.items() if genuine_cycles(value)}
        paired_timed = candidate_timed & {name for name, value in base_cycles.items() if genuine_cycles(value)}
        timed = paired_timed if paired_required else candidate_timed
        missing = [r.program for r in report.results if r.program not in timed]
        metrics["candidate_timed_count"] = len(candidate_timed)
        if baseline is not None:
            metrics["paired_timing_count"] = len(paired_timed)
        if missing:
            metrics["missing_timing"] = missing
            metrics["speedup"] = None
            kind = "comparable" if paired_required else "candidate"
            reasons = dict.fromkeys(r.detail for r in report.results if r.passed and not r.cycles)
            checks.append({"name": "complete-timing", "passed": False, "detail": "; ".join(
                [f"{kind} timings missing for {len(missing)}: {', '.join(missing)}", *filter(None, reasons)])})
    artifacts = [{"path": r.elf, "sha256": r.sha256, "run": f"fpga-run-elf {r.elf} {r.program}"}
                 | ({"pruned": True} if r.pruned else {}) for r in report.results if r.elf]  # fmt: skip
    passed = bool(checks) and all(c["passed"] for c in checks)
    if not passed:  # what is wrong, as opposed to too slow to time
        metrics["incorrect"] = incorrect
    if timeouts:
        metrics["timed_out"] = timeouts
    # The summary says only what is correct: the agent's brief shows it at every feedback level, while
    # cycles and speedups (in metrics) reach the agent only at the performance level.
    summary = (f"{found['counts']['passed']}/{len(report.results)} programs correct on {report.engine} "
               f"(seed {report.seed}){unmeasured(checks)}")
    if untimed:
        summary += f"; {len(untimed)} correct with no cycle estimate (not timed, not scored)"
    if report.engine_build is not None and not engine_build["pinned"]:
        summary += f"; engine build {engine_build['state']}, not pinned"
    return {"passed": passed, "summary": summary, "checks": checks, "metrics": metrics, "artifacts": artifacts,
            **found, "seed": report.seed, "engine": report.engine, "programs": report.programs}  # fmt: skip


__all__ = [
    "ABI",
    "DEFAULT_FIDELITY",
    "MARKER",
    "Outcome",
    "Param",
    "RunReport",
    "Tools",
    "ToolsMissing",
    "baseline_repo",
    "escalate",
    "harness",
    "inputs_for",
    "prototype",
    "read_result",
    "run",
    "select",
    "signature",
    "verdict",
]
