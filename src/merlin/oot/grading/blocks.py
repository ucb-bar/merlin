"""Qualify a compiler on a real model's residual blocks: ``merlin oot qualify --blocks``.

:mod:`merlin.oot.grading.qualify` runs a model's contraction sites, each as a bare
``matmul``; whole-phase grading runs the entire model. Between the two, nothing ran
the model's own non-contraction work at its own shapes: the im2col layout, the float
epilogues, the residual adds, ReLU and the requantization that sit between products.
This module cuts each residual block out of a prepared program, at the model's shapes
and with the operands the model feeds it, and grades it like any other program.

A block ends at a residual add: an ``f32`` ``linalg.generic`` that adds two activations
of the same shape, followed by the ReLU that reads it. It starts after the value its
shortcut reads: the add's other operand itself (an identity shortcut), or the ``f32``
tensor the shortcut's projection quantizes. The block is the backward slice of that
ReLU down to values defined before the start; those values become the arguments of a
standalone ``func.func @forward`` (the block input and every weight, scale and bias the
block reads), constants are copied in, and the ReLU's result is the program's result.
A network that keeps its activations in ``i8`` has the same blocks with an integer sum,
which ends where the sum is clamped and narrowed.
Images the model computes cross the cut with channels last. Inside the model a compiler
keeps its own layout from block to block, so a cut that returned to the capture's layout
would charge every block for conversions the model does not make.
Nothing here depends on the model's name: any prepared program with this structure
(ResNets, other bottleneck CNNs) has blocks.

Operands come from evaluating the model with Merlin's reference on the bundle's stored
arguments (as ``qualify`` does for contraction sites); the cut program, evaluated on
them, must reproduce the model's own value of the block output exactly, or this tool is
wrong. A bundle without stored tensors gets seeded operands instead (``data: random``).
The block's ``f32`` output is compared under ``merlin.verification``'s float policy, as
whole-phase grading compares a phase's.

Blocks are large next to synthetic programs (ResNet-50's are about 2x10^8 multiply-
accumulates each), which is what a cycle-approximate engine (Annotated Spike) is for;
``max_macs`` bounds them for slower engines.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from merlin.api import load_bundle, prepare
from merlin.common import cpu_pool
from merlin.common.digest import canonical_sha256, sha256_file
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.residuals import Residual, dependency_slice, producer, residuals
from merlin.oot.grading import execution_receipts, measurement
from merlin.oot.grading import phase
from merlin.oot.grading import run as execution
from merlin.oot.grading.probe import Program, _jail, _run, eval_seed
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import load
from merlin.verification import reference
from merlin.verification.numerical import load_program

#: Ops copied into a cut program when it reads them from before the block, instead of becoming arguments.
CONSTANT_OPS = ("arith.constant", "tensor.empty")
CHANNELS_LAST = (0, 2, 3, 1)


@dataclass
class Block(Residual):
    data: str = ""
    inputs: list = field(default_factory=list, repr=False)
    golden: np.ndarray | None = field(default=None, repr=False)
    text: str = field(default="", repr=False)

    @property
    def name(self) -> str:
        return f"{self.program}.block{self.index}"

    def describe(self) -> dict:
        data = {"data": self.data} if self.data else {}
        return {"site": self.name, "shortcut": self.shortcut, "shape": "x".join(map(str, self.shape)),
                "macs": self.macs, "ops": self.end - self.start + 1, **data}  # fmt: skip


def blocks(module, program: str) -> list[Block]:
    return [Block(**asdict(r)) for r in residuals(module, program)]


def _is_image(value) -> bool:
    """A rank-four value the model computes; its arguments (weights, the first input) keep their layout."""
    return producer(value) is not None and len(value.type.get_shape()) == 4


def _transposed(value, permutation, body):
    from xdsl.dialects import builtin, linalg, tensor

    shape = [value.type.get_shape()[axis] for axis in permutation]
    empty = tensor.EmptyOp([], builtin.TensorType(value.type.element_type, shape))
    order = builtin.DenseArrayBase.from_list(builtin.i64, permutation)
    op = linalg.ops.TransposeOp(value, empty.tensor, order, empty.tensor.type)
    body.add_ops([empty, op])
    return op.results[0]


def cut(module, block: Block) -> tuple[str, list]:
    """The block as a standalone prepared program (generic form), and the values its arguments stand for."""
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block as IRBlock
    from xdsl.ir import Region
    from xdsl.rewriter import Rewriter

    function = ir.entry_function(module)
    ops = list(function.body.block.ops)
    position = {id(op): i for i, op in enumerate(ops)}
    members = dependency_slice(ops[block.end], block.start, position)
    inside = {id(r) for i in members for r in ops[i].results}
    top = {id(a) for a in function.body.block.args} | {id(r) for op in ops for r in op.results}
    external, constants = [], []
    for i in members:
        for inner in ops[i].walk():
            for v in inner.operands:
                source = producer(v)
                if id(v) not in top or id(v) in inside or any(v is e for e in external):
                    continue  # local to a region, defined inside the block, or already an argument
                if source is not None and _constant(source):
                    if source not in constants:
                        constants.append(source)
                    continue
                external.append(v)
    body = IRBlock(arg_types=[v.type for v in external])
    mapping = dict(zip(external, body.args, strict=True))
    for value in filter(_is_image, external):
        n, c, h, w = value.type.get_shape()
        argument = Rewriter.replace_value_with_new_type(
            mapping[value], builtin.TensorType(value.type.element_type, [n, h, w, c]))
        mapping[value] = _transposed(argument, (0, 3, 1, 2), body)
    for op in sorted(constants, key=lambda o: position[id(o)]):
        _copy(op, mapping, body)
    for i in members:
        _copy(ops[i], mapping, body)
    result = mapping[ops[block.end].results[0]]
    if _is_image(result):
        result = _transposed(result, CHANNELS_LAST, body)
    body.add_op(func.ReturnOp(result))
    # A weight keeps its name and kind, so a compiler can store it as it would in the whole model.
    known = dict(zip(function.args, function.arg_attrs or (), strict=False))
    attributes = builtin.ArrayAttr(known.get(v, builtin.DictionaryAttr({})) for v in external)
    cut_function = func.FuncOp("forward", ([a.type for a in body.args], [result.type]), Region(body),
                               arg_attrs=attributes)
    return ir.print_generic(builtin.ModuleOp([cut_function])), external


def _constant(op) -> bool:
    """A value the cut copies: a constant, an empty tensor, or a splat of a constant."""
    if op.name in CONSTANT_OPS:
        return True
    return op.name == "tensor.splat" and producer(op.operands[0]) is not None \
        and producer(op.operands[0]).name == "arith.constant"  # fmt: skip


def _copy(op, mapping: dict, body) -> None:
    if op.name == "tensor.splat" and op.operands[0] not in mapping:
        _copy(producer(op.operands[0]), mapping, body)
    if all(r in mapping for r in op.results):
        return
    clone = op.clone(value_mapper=mapping)
    body.add_op(clone)
    for old, new in zip(op.results, clone.results, strict=True):
        mapping[old] = new


def choose(found: list[Block], count: int, seed: int, max_macs: int | None) -> tuple[list[Block], list[dict]]:
    """``count`` blocks, one per distinct (shortcut, shape) first, seeded; and why each other block was skipped."""
    skipped, eligible = [], []
    for b in found:
        if max_macs is not None and b.macs > max_macs:
            skipped.append({**b.describe(), "reason": f"above {max_macs} MACs"})
        else:
            eligible.append(b)
    rng = random.Random(seed)
    kinds: dict[tuple, list[Block]] = {}
    for b in eligible:
        kinds.setdefault((b.shortcut, b.shape), []).append(b)
    keys = sorted(kinds)
    rng.shuffle(keys)
    first = [rng.choice(kinds[k]) for k in keys]
    rest = [b for b in eligible if b not in first]
    rng.shuffle(rest)
    chosen = (first + rest)[:count]
    skipped += [{**b.describe(), "reason": "not drawn"} for b in eligible if b not in chosen]
    return sorted(chosen, key=lambda b: (b.program, b.index)), skipped


class _Captured(Exception):
    """Every chosen block's operands and output are in hand: stop evaluating the model."""


def capture(module, arguments, chosen: list[Block]) -> None:
    """Cut each chosen block and fill its ``inputs`` (the model's values) and ``golden`` from one evaluation."""
    if not chosen:
        return
    plans = []
    for b in chosen:
        b.text, external = cut(module, b)
        plans.append((b, external, {id(v) for v in external}))
    wanted = {id(v) for _, external, _ in plans for v in external}
    seen: dict[int, np.ndarray] = {}
    last = max(b.end for b in chosen)
    for arg, value in zip(ir.entry_function(module).body.block.args, arguments, strict=True):
        if id(arg) in wanted:
            seen[id(arg)] = np.asarray(value)

    def substitute(op, index, results, env):
        for inner in op.walk():
            for v in inner.operands:
                if id(v) in wanted and id(v) not in seen and id(v) in env:
                    seen[id(v)] = np.asarray(env[id(v)])
        for b, _, _ in plans:
            if index == b.end:
                b.golden = np.asarray(results[0])
        if index == last:
            raise _Captured

    try:
        reference.evaluate(module, arguments, substitute=substitute)
    except _Captured:
        pass
    for b, external, _ in plans:
        b.inputs = [seen[id(v)].transpose(CHANNELS_LAST) if _is_image(v) else seen[id(v)] for v in external]
        b.golden = b.golden.transpose(CHANNELS_LAST) if b.golden.ndim == 4 else b.golden
        b.data = "model"
        computed = reference.evaluate(reference.parse(b.text), b.inputs)[0]
        if not np.array_equal(computed, b.golden):
            raise RuntimeError(f"{b.name}: the cut program does not reproduce the model's block output")


def _block_roster(bundle, *, program, count, seed, max_macs):
    admitted = load_bundle(bundle)
    prepared = [p for p in prepare(admitted) if program in (None, p.name)]
    if not prepared:
        raise ValueError(f"{bundle}: no program {program!r}")
    modules = {p.name: reference.parse(p.prepared_text) for p in prepared}
    found = [b for name, module in modules.items() for b in blocks(module, name)]
    chosen, skipped = choose(found, count, seed, max_macs)
    return admitted, modules, found, chosen, skipped


def _block_baseline(path, bundle, chosen, engine, protocol):
    from merlin.oot.grading.panel import qualified_baseline

    roster = block_roster_digest(bundle, (block.name for block in chosen))
    cases = qualified_baseline(Path(path), panel_sha256=roster, family="residual-blocks", engine=engine,
                               protocol=protocol)
    if set(cases) != {b.name for b in chosen}:
        raise ValueError("qualified block baseline must cover every selected block")
    return cases


def block_roster_digest(bundle, names):
    """Bind a timing receipt to the exact capture and ordered block roster."""
    return canonical_sha256({"bundle": sha256_file(bundle.path / "bundle.json"),
                             "blocks": list(names)})


def check_qualified_baseline(bundle, receipt, *, count, seed, program=None, max_macs=None, target, design=None,
                             protocol=measurement.WARM_PROTOCOL):
    admitted, _, _, chosen, _ = _block_roster(bundle, program=program, count=count, seed=seed, max_macs=max_macs)
    engine = execution.select(target, fidelity="cycle-approx", tools=execution.Tools.find(), design=design)
    return _block_baseline(receipt, admitted, chosen, engine.engine_build, protocol)


def qualify_blocks(repo: Path, bundle: Path, *, program: str | None = None, count: int = 2, seed: int | None = None,
                   engine: str | None = None, fidelity: str | None = None, max_macs: int | None = None,
                   sandbox: bool = False, out: Path | None = None, timeout_s: float = 1800.0, isa: str | None = None,
                   tools=None, unpinned: bool = False, sims: Path | None = None, design: Path | None = None,
                   jobs: int | None = None, priority: int | None = None, baseline: Path | None = None,
                   baseline_receipt=None, qualify_baseline=False, runtime_evidence=False, invocation=None) -> dict:  # fmt: skip
    """Compile and execute ``count`` of the bundle's residual blocks on the chosen engine; return a verdict.

    Annotated Spike defaults to one complete warmup. Use ``invocation="first"`` to
    measure the first call instead. Both modes include device completion.
    """
    manifest = load(repo)
    fixed = baseline_receipt is not None or qualify_baseline
    if fixed and (baseline is not None or baseline_receipt is not None and qualify_baseline or seed is None):
        raise ValueError("qualified block timing requires an explicit selection seed and one compiler")
    if baseline is not None and load(baseline).target != manifest.target:
        raise ValueError("residual block baseline and candidate must target the same device")
    candidate_tools = tools or execution.Tools.find(repo=repo)
    if engine is None and fidelity is None:
        fidelity = "cycle-approx"
    choice = execution.select(manifest.target, fidelity=fidelity, engine=engine, tools=candidate_tools, unpinned=unpinned,
                              sims=sims, design=design)  # raises ToolsMissing before any work  # fmt: skip
    timed = choice.engine.fidelity == "cycle-approx"
    if invocation is not None and (not timed or unpinned or choice.engine.driver != "annotated-spike"
                                   or not choice.engine_build.get("pinned")):
        raise ValueError("explicit block invocation requires pinned Annotated Spike")
    protocol = measurement.invocation_protocol(invocation, default_warm=True) if timed else None
    if runtime_evidence:
        phase.check_runtime_evidence(choice)
    seed = eval_seed(seed)
    admitted, modules, found, chosen, skipped = _block_roster(bundle, program=program, count=count, seed=seed,
                                                            max_macs=max_macs)
    if fixed and (not chosen or unpinned or not choice.engine_build.get("pinned")
                  or choice.engine.driver != "annotated-spike" or choice.engine.fidelity != "cycle-approx"):
        raise ValueError("qualified block timing requires selected blocks and pinned Annotated Spike")
    cases = _block_baseline(baseline_receipt, admitted, chosen, choice.engine_build, protocol) if baseline_receipt else None
    for name, module in modules.items():
        mine = [b for b in chosen if b.program == name]
        if not mine:
            continue
        with cpu_pool.slot(priority=cpu_pool.PREPARE, label=f"capture {name}"):
            try:
                arguments = load_program(admitted.path, name, io_only=True).arguments
            except (OSError, KeyError, StopIteration, ValueError):
                arguments = None
            if arguments is not None:
                capture(module, arguments, mine)
            elif baseline is not None or fixed:
                raise ValueError(f"{name}: paired blocks require captured model operands")
            else:
                for i, b in enumerate(mine):
                    b.text, _ = cut(module, b)
                    params = execution.signature(b.text)
                    b.inputs, b.data = execution.inputs_for(params, seed, i), "random"
                    if timed:
                        # The ordinary seeded harness has no warmup or completion boundary.
                        b.golden, = reference.evaluate(reference.parse(b.text), b.inputs)
    out = (out or execution.default_out(f"blocks-{choice.engine.name}", seed)).resolve()
    receipts = None
    if sandbox and not fixed and baseline is None and not unpinned:
        receipts = execution_receipts.directory(choice, "residual-blocks")
    if receipts:
        roster_digest = block_roster_digest(admitted, (b.name for b in chosen))

    def measure(source, dest, selected_tools, other=None):
        plan = resolve(source)
        report = execution.RunReport.chosen(choice, seed, [b.describe() for b in chosen], str(dest))
        private = (admitted.path, out) + ((other.resolve(),) if other and other.resolve() != source.resolve() else ())
        if baseline_receipt:
            private += (Path(baseline_receipt).resolve(),)
        if receipts:
            private += (receipts,)
        jail = _jail(private) if sandbox else None
        env = selected_tools.compile_env()
        if plan.manifest.build:
            report.build_error = _run(plan.manifest.build, source, {}, timeout_s * 4, jail, env) or None
        todo = list(enumerate(chosen if not report.build_error else ()))

        def one(item):
            index, block = item
            case = Program(block.name, block.text, {"macs": block.macs}, "block", design=design, bundle=admitted,
                           warmup=protocol == measurement.WARM_PROTOCOL)
            reuse = None
            if receipts:
                checks = {"kind": "residual-blocks", "catalog": roster_digest, "case": block.name,
                          "seed": seed, "warmup": case.warmup, "runtime": runtime_evidence}
                reuse = choice, receipts, checks
            row = execution._one(source, plan.manifest.compile, plan, case, index, seed, dest / block.name,
                                 tools=selected_tools, engine=choice.engine, target=manifest.target, timeout_s=timeout_s,
                                 jail=jail, env=env, isa=isa, inputs=block.inputs,
                                 goldens=[block.golden] if block.golden is not None else None, priority=priority,
                                 reuse=reuse)
            if runtime_evidence:
                phase.require_device_work(row)
            row.detail = f"{block.shortcut} block, {'x'.join(map(str, block.shape))} ({block.data} operands): {row.detail}"
            return row

        report.jobs = execution.jobs_for(len(todo), jobs) if choice.engine.batch == 1 else 1
        report.results.extend(execution.ordered(one, todo, report.jobs, cost=lambda item: item[1].macs))
        return execution.prune(report, dest) if baseline is not None else report

    report = measure(repo, out / "candidate" if baseline else out, candidate_tools, baseline)
    reference_report = (measure(baseline, out / "baseline", tools or execution.Tools.find(repo=baseline), repo)
                        if baseline else None)
    if qualify_baseline:
        from merlin.oot.grading.panel import publish_baseline

        roster = [block.name for block in chosen]
        publish_baseline(out / "baseline.json", roster_sha256=block_roster_digest(admitted, roster), family="residual-blocks",
                         roster=roster, engine=choice.engine_build, outcomes=report.results,
                         compiler_sha256=measurement.compiler_identity(repo), protocol=protocol)
    if cases is not None:
        reference_report = replace(report, build_error=None, results=[
            execution.Outcome(block.name, "block", {}, True, cycles=cases[block.name]["cycles"],
                              sha256=cases[block.name]["elf_sha256"]) for block in chosen
        ])
    result = execution.verdict(report, reference_report, gate=bool(cases), require_full_timing=fixed)
    if protocol:
        result["metrics"]["invocation_protocol"] = protocol
        result["metrics"]["workload_sha256"] = block_roster_digest(admitted, (b.name for b in chosen))
    if baseline_receipt:
        result["metrics"]["qualified_baseline_sha256"] = sha256_file(Path(baseline_receipt))
    if reference_report is not None:
        metrics = result["metrics"]
        metrics["paired_count"] = len(metrics["speedup_by_program"])
        if metrics["paired_count"] != len(chosen):
            metrics["speedup"] = None
    if not chosen:
        reason = "no residual block found" if not found else f"no block is eligible (--max-macs {max_macs})"
        result["checks"].append({"name": "blocks", "passed": False, "detail": reason})
        result["passed"] = False
    digest = hashlib.sha256((admitted.path / "bundle.json").read_bytes()).hexdigest()
    model = f"{admitted.workload}/{admitted.format}"
    result["metrics"] |= {"model": model, "bundle_sha256": digest, "blocks_total": len(found),
                          "blocks_chosen": len(chosen), "max_macs": max_macs}  # fmt: skip
    correct = result["counts"]["passed"]
    result["summary"] = (f"{model}: {correct}/{len(chosen)} residual blocks correct on {choice.engine.name} "
                         f"(seed {seed}; {len(found)} blocks){execution.unmeasured(result['checks'])}")  # fmt: skip
    if report.build_error:
        result["summary"] = f"{model}: build failed"
    result |= {"skipped": skipped, "out": str(out), "results": [asdict(r) for r in report.results]}
    return result


__all__ = ["Block", "blocks", "capture", "choose", "cut", "qualify_blocks"]
