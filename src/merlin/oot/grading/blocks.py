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
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from merlin.api import load_bundle, prepare
from merlin.common import cpu_pool
from merlin.compiler.frontend import ir
from merlin.oot.grading import run as execution
from merlin.oot.grading.probe import Program, _jail, _run, eval_seed
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import IFACE, load
from merlin.verification import reference
from merlin.verification.numerical import load_program

#: Ops copied into a cut program when it reads them from before the block, instead of becoming arguments.
CONSTANT_OPS = ("arith.constant", "tensor.empty")


@dataclass
class Block:
    """One residual block of a prepared program: top-level ops ``start``..``end`` (the ReLU after the add)."""

    program: str
    index: int  # which residual block of the program, in program order
    start: int
    end: int
    shortcut: str  # "identity" or "projection"
    shape: tuple[int, ...]  # the block output's
    macs: int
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


def _attr(op, name: str):
    value = op.attributes.get(name)
    return getattr(value, "data", None) if value is not None else None


def _producer(value):
    """The op that defines ``value``; None for a block argument."""
    return getattr(value, "op", None)


def _is_relu(op) -> bool:
    """``max(x, 0)`` on f32 as ``prepare`` writes it: one input, ``cmpf olt x, 0`` and a select."""
    if op is None or op.name != "linalg.generic" or len(op.operands) != 2:
        return False
    names = [inner.name for inner in op.body.block.ops]
    return names == ["arith.constant", "arith.cmpf", "arith.select", "linalg.yield"]


def _is_residual_add(op) -> bool:
    """An f32 ``linalg.generic`` adding two same-shaped tensors, both read in full (not a broadcast bias)."""
    if op.name != "linalg.generic" or len(op.operands) != 3:
        return False
    names = [inner.name for inner in op.body.block.ops]
    if names != ["arith.addf", "linalg.yield"]:
        return False
    shapes = [tuple(v.type.get_shape()) for v in op.operands]
    if len(set(shapes)) != 1 or ir.element_type(op.results[0].type) != "f32":
        return False
    maps = [str(m.data) for m in op.properties["indexing_maps"].data]
    return len(set(maps)) == 1


def _quantized_source(value):
    """The f32 tensor a projection branch quantizes: walk back along first operands to the int8 conversion."""
    op = _producer(value)
    for _ in range(64):
        if op is None:
            return None
        if op.name == "linalg.generic" and ir.element_type(op.results[0].type) == "i8" and op.operands \
                and ir.element_type(op.operands[0].type) == "f32":  # fmt: skip
            return op.operands[0]
        op = _producer(op.operands[0]) if op.operands else None
    return None


def blocks(module, program: str) -> list[Block]:
    """Every residual block of a prepared program, in program order."""
    ops = list(ir.entry_function(module).body.block.ops)
    position = {id(op): i for i, op in enumerate(ops)}
    users: dict[int, list] = {}
    for op in ops:
        for v in op.operands:
            users.setdefault(id(v), []).append(op)
    found = []
    for op in ops:
        if not _is_residual_add(op):
            continue
        after = users.get(id(op.results[0]), [])
        if len(after) != 1 or not _is_relu(after[0]):
            continue
        relu = after[0]
        main, skip = op.operands[0], op.operands[1]
        # An identity shortcut reads the previous block's output (a ReLU) or the function's argument.
        direct = [v for v in (skip, main) if _producer(v) is None or _is_relu(_producer(v))]
        shortcut, source = ("identity", direct[0]) if direct else ("projection", _quantized_source(skip))
        if source is None:
            continue
        origin = _producer(source)
        start = position[id(origin)] + 1 if origin is not None else 0
        end = position[id(relu)]
        members = _slice(relu, start, position)
        macs = sum(_macs(ops[i]) for i in members)
        found.append(Block(program, len(found), start, end, shortcut, tuple(relu.results[0].type.get_shape()), macs))
    return found


def _macs(op) -> int:
    if op.name == "linalg.generic" and ir.integer_contraction(op):
        lhs, rhs = (v.type.get_shape() for v in op.operands[:2])
        return math.prod(lhs) * rhs[-1]
    return 0


def _slice(end_op, start: int, position: dict[int, int]) -> list[int]:
    """Indices of the top-level ops ``end_op`` depends on from ``start`` on, in program order."""
    seen, todo = set(), [end_op]
    while todo:
        op = todo.pop()
        index = position.get(id(op))
        if index is None or index < start or index in seen:
            continue
        seen.add(index)
        for inner in op.walk():
            for v in inner.operands:
                producer = _producer(v)
                if producer is not None and id(producer) in position:
                    todo.append(producer)
    return sorted(seen)


def cut(module, block: Block) -> tuple[str, list]:
    """The block as a standalone prepared program (generic form), and the values its arguments stand for."""
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block as IRBlock
    from xdsl.ir import Region

    function = ir.entry_function(module)
    ops = list(function.body.block.ops)
    position = {id(op): i for i, op in enumerate(ops)}
    members = _slice(ops[block.end], block.start, position)
    inside = {id(r) for i in members for r in ops[i].results}
    top = {id(a) for a in function.body.block.args} | {id(r) for op in ops for r in op.results}
    external, constants = [], []
    for i in members:
        for inner in ops[i].walk():
            for v in inner.operands:
                producer = _producer(v)
                if id(v) not in top or id(v) in inside or any(v is e for e in external):
                    continue  # local to a region, defined inside the block, or already an argument
                if producer is not None and _constant(producer):
                    if producer not in constants:
                        constants.append(producer)
                    continue
                external.append(v)
    body = IRBlock(arg_types=[v.type for v in external])
    mapping = dict(zip(external, body.args, strict=True))
    for op in sorted(constants, key=lambda o: position[id(o)]):
        _copy(op, mapping, body)
    for i in members:
        _copy(ops[i], mapping, body)
    result = mapping[ops[block.end].results[0]]
    body.add_op(func.ReturnOp(result))
    cut_function = func.FuncOp("forward", ([v.type for v in external], [result.type]), Region(body))
    return ir.print_generic(builtin.ModuleOp([cut_function])), external


def _constant(op) -> bool:
    """A value the cut copies: a constant, an empty tensor, or a splat of a constant."""
    if op.name in CONSTANT_OPS:
        return True
    return op.name == "tensor.splat" and _producer(op.operands[0]) is not None \
        and _producer(op.operands[0]).name == "arith.constant"  # fmt: skip


def _copy(op, mapping: dict, body) -> None:
    if op.name == "tensor.splat" and op.operands[0] not in mapping:
        _copy(_producer(op.operands[0]), mapping, body)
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
        b.inputs, b.data = [seen[id(v)] for v in external], "model"
        computed = reference.evaluate(reference.parse(b.text), b.inputs)[0]
        if not np.array_equal(computed, b.golden):
            raise RuntimeError(f"{b.name}: the cut program does not reproduce the model's block output")


def qualify_blocks(repo: Path, bundle: Path, *, program: str | None = None, count: int = 2, seed: int | None = None,
                   engine: str | None = None, fidelity: str | None = None, max_macs: int | None = None,
                   sandbox: bool = False, out: Path | None = None, timeout_s: float = 1800.0, isa: str | None = None,
                   tools=None, unpinned: bool = False, sims: Path | None = None, design: Path | None = None,
                   jobs: int | None = None, priority: int | None = None) -> dict:  # fmt: skip
    """Compile and execute ``count`` of the bundle's residual blocks on the chosen engine; return a verdict.

    The engine defaults to ``cycle-approx``: a block is a whole layer group, sized for Annotated Spike.
    """
    manifest, plan = load(repo), resolve(repo)
    if manifest.input == IFACE:
        raise ValueError("block qualification hands over prepared programs; this repository takes merlin_iface")
    tools = tools or execution.Tools.find()
    if engine is None and fidelity is None:
        fidelity = "cycle-approx"
    choice = execution.select(manifest.target, fidelity=fidelity, engine=engine, tools=tools, unpinned=unpinned,
                              sims=sims, design=design)  # raises ToolsMissing before any work  # fmt: skip
    seed = eval_seed(seed)
    admitted = load_bundle(bundle)
    prepared = [p for p in prepare(admitted) if program in (None, p.name)]
    if not prepared:
        raise ValueError(f"{bundle}: no program {program!r}")
    modules = {p.name: reference.parse(p.prepared_text) for p in prepared}
    found = [b for name, module in modules.items() for b in blocks(module, name)]
    chosen, skipped = choose(found, count, seed, max_macs)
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
            else:
                for i, b in enumerate(mine):
                    b.text, _ = cut(module, b)
                    params = execution.signature(b.text)
                    b.inputs, b.data = execution.inputs_for(params, seed, i), "random"
    out = (out or execution.default_out(f"blocks-{choice.engine.name}", seed)).resolve()
    report = execution.RunReport.chosen(choice, seed, [b.describe() for b in chosen], str(out))
    jail = _jail(()) if sandbox else None
    env = tools.compile_env()
    if manifest.build:
        report.build_error = _run(manifest.build, repo, {}, timeout_s * 4, jail, env) or None
    todo = list(enumerate(chosen if not report.build_error else ()))

    def one(item) -> execution.Outcome:
        index, b = item
        case = Program(b.name, b.text, {"macs": b.macs}, "block")
        outcome = execution._one(repo, manifest.compile, plan, case, index, seed, out / b.name, tools=tools,
                                 engine=choice.engine, target=manifest.target, timeout_s=timeout_s, jail=jail,
                                 env=env, isa=isa, inputs=b.inputs, priority=priority)  # fmt: skip
        outcome.detail = f"{b.shortcut} block, {'x'.join(map(str, b.shape))} ({b.data} operands): {outcome.detail}"
        return outcome

    report.jobs = execution.jobs_for(len(todo), jobs) if choice.engine.batch == 1 else 1
    report.results.extend(execution.ordered(one, todo, report.jobs, cost=lambda item: item[1].macs))
    result = execution.verdict(report)
    if not chosen:
        reason = "no residual block found" if not found else f"no block is eligible (--max-macs {max_macs})"
        result["checks"].append({"name": "blocks", "passed": False, "detail": reason})
        result["passed"] = False
    digest = hashlib.sha256((admitted.path / "bundle.json").read_bytes()).hexdigest()
    model = f"{admitted.workload}/{admitted.format}"
    result["metrics"] |= {"model": model, "bundle_sha256": digest, "blocks_total": len(found),
                          "blocks_chosen": len(chosen), "max_macs": max_macs}  # fmt: skip
    correct = sum(r.passed for r in report.results)
    result["summary"] = (f"{model}: {correct}/{len(chosen)} residual blocks correct on {choice.engine.name} "
                         f"(seed {seed}; {len(found)} blocks)")  # fmt: skip
    if report.build_error:
        result["summary"] = f"{model}: build failed"
    result |= {"skipped": skipped, "out": str(out), "results": [asdict(r) for r in report.results]}
    return result


__all__ = ["Block", "blocks", "capture", "choose", "cut", "qualify_blocks"]
