"""Plant small mistakes in every schedule a library checker accepts, and ask the checker again.

Loaded as a pytest plugin (``-p tests.planted_mistakes``) it wraps the checkers named in the library catalog while
their own tests run. Each accepted schedule is broken in several ways. A broken schedule the checker still accepts
is executed here, on random numbers or symbolically, next to the original:

    refused   the checker noticed
    harmless  accepted, and the executor finds the same results as the original (a repeated load, for example)
    WRONG     accepted, and the results differ
    unknown   accepted, and no executor here can run it
    crashed   neither: usually the test's own adapter does not know the broken command

The executors share no code with the checkers. One JSON line per mistake goes to ``$PLANTED_OUT``. With
``$PLANTED_BLIND`` the checkers accept everything, which shows what the executors catch on their own.
``tests/unit/test_planted_mistakes.py`` runs both.
"""

import collections
import functools
import importlib
import inspect
import json
import os
import random
import sys
import time
from dataclasses import replace

import numpy as np

SCHEDULES = int(os.environ.get("PLANTED_SCHEDULES", "2"))  # per checker and test file
EACH = int(os.environ.get("PLANTED_EACH", "5"))  # of every kind of mistake, per schedule
SECONDS = float(os.environ.get("PLANTED_SECONDS", "12"))  # per schedule
ORDERS = 3  # how many ways the commands of one epoch are interleaved
T = "merlin.compiler.target."
DRAIN = "merlin_dense_panel_drain"


# ---- mistakes in counted command schedules ---------------------------------------------------------


def _places(body, at=()):
    for i, statement in enumerate(body):
        yield (*at, i), statement
        if hasattr(statement, "extent"):
            yield from _places(statement.body, (*at, i))


def _edit(body, path, change):
    first, *rest = path
    body = list(body)
    body[first:first + 1] = [replace(body[first], body=_edit(body[first].body, rest, change))] if rest else change(body[first])
    return tuple(body)


def _siblings(body, path):
    for i in path[:-1]:
        body = body[i].body
    return body


def break_schedule(kernel, rng):
    """``(mistake, where, broken schedule)`` for commands dropped, repeated, swapped, or aimed one place off."""
    from merlin.compiler.schedule.commands.ir import Expr, Loop, Ptr, add

    places = list(_places(kernel.body))
    calls = [(p, s) for p, s in places if not isinstance(s, Loop)]
    loops = [(p, s) for p, s in places if isinstance(s, Loop) and isinstance(s.extent, int) and s.extent > 1]
    pick = lambda xs, n=EACH: rng.sample(xs, min(n, len(xs)))  # noqa: E731
    made = lambda path, change: replace(kernel, body=_edit(kernel.body, path, change))  # noqa: E731
    out = [("drop a command", s.instr, made(p, lambda s: [])) for p, s in pick(calls)]
    out += [("repeat a command", s.instr, made(p, lambda s: [s, s])) for p, s in pick(calls)]
    operands = [(p, s, i) for p, s in calls for i, (_, v) in enumerate(s.args) if isinstance(v, (Expr, Ptr))]
    for path, statement, i in pick(operands, 3 * EACH):
        def shift(s, i=i):
            name, value = s.args[i]
            moved = replace(value, offset=add(value.offset, 1)) if isinstance(value, Ptr) else add(value, 1)
            return [replace(s, args=(*s.args[:i], (name, moved), *s.args[i + 1:]))]
        out.append(("operand + 1", f"{statement.instr}.{statement.args[i][0]}", made(path, shift)))
    out += [("one iteration fewer", s.var, made(p, lambda s: [replace(s, extent=s.extent - 1)])) for p, s in pick(loops)]
    for path, statement in pick(calls):
        around = _siblings(kernel.body, path)
        if path[-1] + 1 < len(around) and around[path[-1] + 1] != statement:
            other, after = around[path[-1] + 1], (*path[:-1], path[-1] + 1)
            body = _edit(_edit(kernel.body, after, lambda _, s=statement: [s]), path, lambda _, o=other: [o])
            out.append(("swap neighbours", f"{statement.instr}, {getattr(other, 'instr', 'loop')}", replace(kernel, body=body)))
    rng.shuffle(out)
    return out


# ---- executing dense schedules on numbers -----------------------------------------------------------


class _Machine:
    """Memories of rows, an array that keeps its weights, and host matrices. Every value starts as noise."""

    def __init__(self):
        self.memory, self.array, self.output = {}, None, {}

    @staticmethod
    def noise(*key):
        return np.random.default_rng(abs(hash(key)) % 2**32).integers(-99, 99, 256)

    def row(self, view, row):
        return self.memory.setdefault((view.backing, row * view.unit_bytes), self.noise("memory", view.backing, row))

    def write(self, view, row, values):
        held = self.row(view, row).copy()
        held[:len(values)] = values
        self.memory[view.backing, row * view.unit_bytes] = held

    def host(self, key, problem, role, row, col, cols):
        shape = {"lhs": (problem.m, problem.k), "weight": (problem.k, problem.n), "bias": (1, problem.n)}[role]
        if not (0 <= row < shape[0] and 0 <= col and col + cols <= shape[1]):
            raise IndexError("reads outside its matrix")
        return self.noise("host", key, role, row)[col:col + cols]


def _dense_commands(kernel, given):
    """Epochs of commands; a command is a list of one-row steps over a :class:`_Machine`."""
    from merlin.compiler.schedule.blocks import Compute, InitializeAccumulator, Load, Preload
    from merlin.compiler.schedule.commands.ir import Expr, evaluate, instances

    group = "problems" in given
    epochs, pending = [[]], None
    for call, env in instances(kernel):
        if call.instr == DRAIN:
            epochs.append([])
            continue
        member, op = given["project_member"](call) if group else (0, given["adapter"].project(call))
        owner = member or 0
        problem = given["problems"][owner] if group else given["problem"]
        storage = given["storages"][owner] if group else given["storage"]
        at = lambda v, env=env: int(evaluate(v, env) if isinstance(v, Expr) else v)  # noqa: E731

        def load(m, i, op=op, at=at, member=member, problem=problem, storage=storage):
            view = storage.lhs if op.role == "lhs" else storage.rhs
            source = m.host(member, problem, op.role, at(op.dram_row) + i, at(op.dram_col), at(op.cols))
            m.write(view, at(op.row) + i * at(op.step), source)

        def bias(m, i, op=op, at=at, member=member, problem=problem, storage=storage):
            row = m.host(member, problem, "bias", 0, at(op.dram_col), at(op.cols))
            m.write(storage.accumulator, at(op.row) + i, row)

        def product(m, i, op=op, at=at, storage=storage, before=pending):
            pre, pat = before
            depth, cols = at(op.cols), pat(pre.cols)
            if i == 0 and pre.weight_row is not None:
                m.array = [m.row(storage.rhs, pat(pre.weight_row) + k)[:cols].copy() for k in range(pat(pre.weight_rows))]
            left = m.row(storage.lhs, at(op.input_row) + i)[:depth]
            total = sum(int(left[k]) * m.array[k][:cols] for k in range(depth))
            held = m.row(storage.accumulator, pat(pre.accumulator_row) + i)[:cols] if pat(pre.accumulate) else 0
            m.write(storage.accumulator, pat(pre.accumulator_row) + i, held + total)

        def store(m, i, op=op, at=at, member=member, storage=storage):
            values = m.row(storage.accumulator, at(op.accumulator_row) + i)[:at(op.cols)]
            rounding = str(op.readout), str(at(getattr(op, "readout_tile", 0) or 0))
            for j, value in enumerate(values):
                m.output[member, at(op.dram_row) + i, at(op.dram_col) + j] = (int(value), *rounding)

        if type(op) is Preload:
            if pending is not None:
                raise ValueError("a product never runs")
            pending = op, at
            continue
        run = load if type(op) is Load else bias if type(op) is InitializeAccumulator else product if type(op) is Compute else store
        epochs[-1].append([functools.partial(run, i=i) for i in range(at(op.rows))])
        pending = None if type(op) is Compute else pending
    if pending is not None:
        raise ValueError("a product never runs")
    return epochs


def run_dense(kernel, given, interleave=None):
    """The outputs of a dense schedule on random inputs; ``interleave`` overlaps the commands of an epoch."""
    machine = _Machine()
    for epoch in _dense_commands(kernel, given):
        waiting = [list(command) for command in epoch]
        while waiting:
            command = waiting[interleave.randrange(len(waiting)) if interleave else 0]
            command.pop(0)(machine)
            waiting = [c for c in waiting if c]
    return machine.output


def same_dense(original, broken, given):
    if run_dense(original, given) != run_dense(broken, given):
        return False
    overlap = "admission" in given and "ordered_accumulator_commits" not in given and "project_member" not in given
    return not overlap or all(run_dense(broken, given, random.Random(n)) == run_dense(original, given) for n in range(ORDERS))


# ---- executing the other schedules symbolically ------------------------------------------------------


def _configuration_trace(kernel, given):
    """Every command that is not a pure configuration write, with the configuration in force, then the last one."""
    from merlin.compiler.schedule.commands.ir import concretize, instances

    state, unknown, events = {}, 0, []
    for call, env in instances(kernel):
        concrete = replace(call, args=tuple(concretize(call, env).items()))
        effect = given["adapter"].project(_constant(call, env))
        if effect is not None and effect.ordered and effect.pure_write:
            state.update(effect.writes)
            continue
        events.append((repr(concrete), tuple(sorted(state.items())), unknown))
        if effect is None or not effect.ordered:
            state, unknown = {}, len(events)
            continue
        state.update({name: ("clobbered", len(events)) for name in effect.clobbers})
        state.update(effect.writes)
    return events, tuple(sorted(state.items(), key=repr)), unknown


def _constant(call, env):
    from merlin.compiler.schedule.commands.ir import Const, Expr, Ptr, evaluate

    value = lambda v: (Const(evaluate(v, env)) if isinstance(v, Expr)  # noqa: E731
                       else replace(v, offset=Const(evaluate(v.offset, env))) if isinstance(v, Ptr) else v)
    return replace(call, args=tuple((name, value(v)) for name, v in call.args))


def same_configuration(original, broken, given):
    return _configuration_trace(original, given) == _configuration_trace(broken, given)


def _symbolic(steps):
    """Run ``(text, reads, writes)`` steps where every written place gets a name made of all that was read."""
    memory, log = {}, []
    for text, reads, writes in steps:
        value = hash((text, tuple(memory.get(place, place) for place in reads)))
        log.append(value)
        memory.update((place, (value, i)) for i, place in enumerate(writes))
    return log, memory


def same_storage(original, broken, given):
    """Every command of a relocated schedule still reads the values the same commands wrote."""
    banks = {bank.name: bank.backing for bank in given["banks"]}

    def steps(kernel):
        for call in kernel.body:
            effect = given["adapter"].project(call)
            place = lambda writes: [(banks.get(a.space, a.space), byte) for a in effect.accesses if a.writes is writes  # noqa: E731
                                    for byte in range(a.start, a.start + a.size)]
            yield effect.semantic_key, place(False), place(True)

    return _symbolic(steps(original))[0] == _symbolic(steps(broken))[0]


def same_streams(original, broken, given):
    """Every command of two streams reads what it read before, and memory ends the same."""
    from merlin.compiler.schedule.commands.ir import concretize

    def run(kernel):
        steps = []

        def visit(body, env, domains):
            for op in body:
                if hasattr(op, "extent"):
                    for i in range(op.extent):
                        visit(op.body, {**env, op.var: i}, (*domains, (op.var, op.extent)))
                    continue
                places = lambda writes: [(s.memory, s.row + r) for s in op.stages if s.writes is writes  # noqa: E731
                                         for r in range(s.rows * s.depth)]
                steps.append((repr((op.instr, concretize(op, env))), places(False), places(True)))
        visit(kernel.body, {}, ())
        log, memory = _symbolic(steps)
        return sorted(log), memory

    return run(original) == run(broken)


# ---- a convolution's effects --------------------------------------------------------------------------


def break_effects(effects, rng):
    """Drop, repeat or swap the effects of a convolution, or move one number by one."""
    out = []
    kinds = sorted({kind for kind, _ in effects})
    for kind in kinds:
        places = [i for i, (k, _) in enumerate(effects) if k == kind]
        for i in rng.sample(places, min(EACH, len(places))):
            out += [("drop a command", kind, effects[:i] + effects[i + 1:]), ("repeat a command", kind, effects[:i + 1] + effects[i:])]
            if i + 1 < len(effects) and effects[i] != effects[i + 1]:
                out.append(("swap neighbours", kind, effects[:i] + [effects[i + 1], effects[i]] + effects[i + 2:]))
            field = rng.choice(sorted(name for name, v in effects[i][1].items() if type(v) is int))
            moved = (kind, {**effects[i][1], field: effects[i][1][field] + 1})
            out.append(("operand + 1", f"{kind}.{field}", effects[:i] + [moved] + effects[i + 1:]))
    rng.shuffle(out)
    return out


def same_convolution(original, broken, given):
    """Run a convolution's effects on numbers up to its raw sums; what is read out afterwards must match as well."""
    def run(effects, resident):
        memory, sums, waiting, log = {}, {}, {}, []
        number = lambda *key: np.random.default_rng([n % 2**32 for n in key]).integers(-99, 99, 64)  # noqa: E731
        for kind, a in effects:
            if kind == "weight_preparation":
                memory.update(waiting)
                waiting = {}
            elif kind == "load_weight":
                for i in range(a["rows"]):
                    # Until it has arrived, a row holds neither its old nor its new value.
                    memory[a["local_row"] + i] = number(9, a["local_row"] + i)
                    row = number(1, a["reduction_row"] + i)[a["output_column"]:a["output_column"] + a["columns"]]
                    (waiting if resident else memory)[a["local_row"] + i] = row
            elif kind == "load_input":
                for i in range(a["rows"]):
                    first = a["first_element"] + i * a["row_stride_elements"]
                    memory[a["local_row"] + i] = np.array(
                        [0 if a["zero"] else number(2, first + j)[0] for j in range(a["columns"])])
            elif kind == "initialize_bias":
                for i in range(a["rows"]):
                    sums[a["accumulator_row"] + i] = number(3)[a["output_column"]:a["output_column"] + a["columns"]]
            elif kind == "compute":
                for i in range(a["rows"]):
                    left, at = memory[a["lhs_row"] + i], a["accumulator_row"] + i
                    total = sum(int(left[k]) * memory[a["rhs_row"] + k][:a["columns"]] for k in range(a["depth"]))
                    fresh = a["first_reduction"] and not a["bias"]
                    sums[at] = total if fresh else total + sums[at][:a["columns"]]
            else:
                log.append((kind, tuple(sorted(a.items())), tuple((row, tuple(v)) for row, v in sorted(sums.items()))
                            if kind == "store_intermediate" else ()))
        return log

    return run(original, False) == run(broken, True)


# ---- mistakes in MLIR text and modules ----------------------------------------------------------------


def break_coefficients(text, rng):
    """Perturb signed arithmetic without changing shapes or the function signature."""
    from xdsl.dialects import arith, builtin

    from merlin.compiler.frontend import ir

    module = ir.parse(text)
    for index, op in enumerate(module.walk()):
        if not isinstance(op, arith.ConstantOp) or op.result.type not in (builtin.i8, builtin.i32):
            continue
        # Change the sign, magnitude or presence of a weight, bias or initial sum.
        values = [-7, -1, 0, 1, 7]
        rng.shuffle(values)
        old = op.value
        for value in [v for v in values if v != old.value.data][:EACH]:
            op.properties["value"] = builtin.IntegerAttr(value, op.result.type)
            yield "change coefficient", (index, old.value.data, value), ir.print_generic(module)
        op.properties["value"] = old


def same_outputs(original, broken, given):
    """Run both programs on the same inputs without consulting the checker's verdict."""
    from merlin.compiler.normalize.check import _arguments
    from merlin.verification import reference

    prepared = given["prepared"]
    args = given["normalized"].bind(_arguments(given["bundle_dir"], prepared.name))

    def evaluate(text):
        return reference.evaluate(reference.parse(text, dialects=prepared.dialects), args)

    return all(np.array_equal(a, b) for a, b in zip(evaluate(original), evaluate(broken), strict=True))


def break_module(module, rng):
    """Drop, repeat or swap operations without results, and move integer constants by one."""
    from xdsl.dialects import arith, builtin

    order, out, count = list(range(1, sum(1 for _ in module.walk()))), [], collections.Counter()
    rng.shuffle(order)
    for i in order:
        for kind in ("drop a command", "repeat a command", "swap neighbours", "constant + 1"):
            if count[kind] >= 2 * EACH:
                continue
            copy = module.clone()
            op = list(copy.walk())[i]
            block = op.parent
            effect = block is not None and not op.regions and not op.results and op is not block.last_op
            if kind == "constant + 1":
                if type(op) is not arith.ConstantOp or not isinstance(op.value, builtin.IntegerAttr) or op.value.type == builtin.i1:
                    continue
                op.properties["value"] = builtin.IntegerAttr(op.value.value.data + 1, op.value.type)
            elif not effect:
                continue
            elif kind == "drop a command":
                op.detach()
                op.erase()
            elif kind == "repeat a command":
                block.insert_op_after(op.clone(), op)
            else:
                following = op.next_op
                while following is not None and following.results:
                    following = following.next_op
                if following is None or following is block.last_op or following.regions:
                    continue
                op.detach()
                block.insert_op_after(op, following)
            count[kind] += 1
            out.append((kind, op.name, copy))
    return out


def _trace(module):
    """The commands of a counted program in the order they run, with evaluated operands."""
    log = []
    arithmetic = {"arith.addi": lambda a, b: a + b, "arith.subi": lambda a, b: a - b, "arith.muli": lambda a, b: a * b,
                  "arith.remui": lambda a, b: a % b, "arith.divui": lambda a, b: a // b}

    def run(block, env):
        for op in block.ops:
            values = [env.get(v, "value") for v in op.operands]
            if op.name == "arith.constant":
                env[op.results[0]] = op.value.value.data
            elif op.name == "scf.for":
                for i in range(*values[:3]):
                    run(op.body.block, {**env, op.body.block.args[0]: i})
            elif op.name in arithmetic:
                env[op.results[0]] = arithmetic[op.name](*values)
            elif op.name == "arith.cmpi":
                compare = {0: "__eq__", 1: "__ne__", 2: "__lt__", 3: "__le__", 4: "__gt__", 5: "__ge__", 6: "__lt__"}
                env[op.results[0]] = getattr(values[0], compare[op.predicate.value.data])(values[1])
            elif op.name == "arith.select":
                env[op.results[0]] = values[1] if values[0] else values[2]
            elif op.name == "arith.index_cast":
                env[op.results[0]] = values[0]
            elif op.regions:
                raise NotImplementedError(op.name)
            else:
                log.append((op.name, repr(op.attributes), repr(op.properties), *values))

    for op in module.walk():
        if op.name == "func.func" and op.body.blocks:
            run(op.body.block, {})
    return log


def same_trace(original, broken, given):
    """Each consumer needs exactly one completion before its slot can be reused."""
    expected, actual = _trace(original), _trace(broken)
    if actual == expected:
        return True
    pending = False
    for name, *_ in actual:
        if name in ("rolling_window.consume", "rolling_window.consume_group"):
            if pending:
                return False
            pending = True
        elif name == "rolling_window.complete":
            if not pending:
                return False
            pending = False
    # A different sequence of row loads might be legal. Do not award a kill without evidence.
    return False if pending else None


def same_product(original, broken, given):
    """Run a ``commands`` text on numbers, for a unit whose memories hold a tile row in each of their rows."""
    from merlin.compiler.schedule.commands.ir import concretize, instances
    from merlin.compiler.target.common.loops.scf_commands import read_schedules

    def numbers(text):
        results = {}
        for name, schedule in read_schedules(text).items():
            shapes = {a.name: a.shape for a in schedule.args}
            size = {a.name: {"i8": 1, "i16": 2, "i32": 4}[a.dtype] for a in schedule.args}
            memory, sums, array, pre = {}, {}, None, None
            operands, out = [a.name for a in schedule.args if a.access == "read"], {}
            lanes = given["lanes"]
            for call, env in instances(schedule):
                v = concretize(call, env)
                if "host" in v:
                    tensor, width = v["host"].tensor, shapes[v["host"].tensor][1]
                    offset, rest = divmod(v["host"].offset, size[tensor])
                    row, col = divmod(offset, width)
                    if rest or offset < 0 or row + v["rows"] > shapes[tensor][0] or col + v["cols"] > width:
                        raise IndexError("outside its matrix")
                if call.instr in ("lhs_load", "weight_load"):
                    for i in range(v["rows"]):
                        source = np.random.default_rng([operands.index(tensor), row + i]).integers(-99, 99, width)[col:col + v["cols"]]
                        for part in range(0, v["cols"], lanes):
                            memory[v["row"] + part + i * v["step"]] = source[part:part + lanes]
                elif call.instr.startswith("preload"):
                    pre = v
                elif call.instr.startswith("compute"):
                    if "weight_row" in pre:
                        array = [memory[pre["weight_row"] + k] for k in range(pre["weight_rows"])]
                    for i in range(v["rows"]):
                        left = memory[v["input_row"] + i]
                        total = sum(int(left[k]) * array[k][:pre["cols"]] for k in range(v["cols"]))
                        at = pre["accumulator_row"] + i
                        sums[at] = total + sums[at][:pre["cols"]] if pre["accumulate"] else total
                else:
                    for i in range(v["rows"]):
                        for j, value in enumerate(sums[v["accumulator_row"] + i][:v["cols"]]):
                            out[tensor, row + i, col + j] = int(value), v.get("scale_bits"), v.get("relu")
            results[name] = out
        return results

    if not given["lanes"]:
        return None
    return numbers(original) == numbers(broken)


# ---- which checker gets which mistakes ------------------------------------------------------------------


def _text():
    """A checker of MLIR text: break the module it parses to, and print it again."""
    def mistakes(text, rng):
        from xdsl.context import Context
        from xdsl.dialects import arith, builtin, func, llvm, scf
        from xdsl.parser import Parser

        context = Context()
        for dialect in (builtin.Builtin, arith.Arith, func.Func, scf.Scf, llvm.LLVM):
            context.load_dialect(dialect)
        return [(kind, where, str(module)) for kind, where, module in break_module(Parser(context, text).parse_module(), rng)]
    return mistakes


def break_intervals(steps, rng):
    """Drop, duplicate or displace one interval of an input or reduction."""
    for i in rng.sample(range(len(steps)), min(EACH, len(steps))):
        s = steps[i]
        yield "omit", i, steps[:i] + steps[i + 1:]
        yield "duplicate", i, steps[:i] + (s,) + steps[i:]
        if hasattr(s, "weight_row"):
            moved = replace(s, weight_row=s.weight_row + 1)
        else:
            moved = replace(s, first=0 if s.first is None else s.first + 1)
        yield "move", i, steps[:i] + (moved,) + steps[i + 1:]


def same_intervals(original, broken, given):
    """Compare the ordered scalar source and weight indices, including zero fills."""
    def values(items):
        for s in items:
            if hasattr(s, "inputs"):
                for group in s.inputs:
                    for addr in values(group):
                        for k in range(s.depth):
                            yield s.weight_row + k, None if addr is None else addr + k
            elif hasattr(s, "weight_row"):
                for k in range(s.depth):
                    yield s.weight_row + k, s.input_delta + k
            else:
                for i in range(s.rows):
                    yield None if s.first is None else s.first + s.stride * i

    return list(values(original)) == list(values(broken))


def break_calls(text, rng):
    """Mutate the number of calls or exchange two same-typed arguments."""
    from merlin.compiler.frontend.ir import parse_stage, print_generic

    module = parse_stage(text)
    for op in list(module.walk()):
        if op.name != "llvm.call" or op.results:
            continue
        block = op.parent
        for count in range(1, EACH + 1):
            block.insert_op_after(op.clone(), op)
            yield "repeat", count, print_generic(module)
        for _ in range(EACH):
            block.erase_op(op.next_op)
        args = tuple(op.operands)
        for i, arg in enumerate(args):
            for j in range(i):
                if arg.type == args[j].type and arg != args[j]:
                    op.operands[i], op.operands[j] = args[j], arg
                    yield "swap operands", (i, j), print_generic(module)
                    op.operands[i], op.operands[j] = arg, args[j]
        following = op.next_op
        op.detach()
        yield "drop call", op.name, print_generic(module)
        block.insert_op_before(op, following)


def same_calls(original, broken, given):
    """Compare unconditional calls in the fixed-trip loop, including their SSA arguments."""
    from merlin.compiler.frontend.ir import parse_stage

    def calls(text):
        # These mutations leave all producers and the trip count unchanged.
        ops = list(parse_stage(text).walk())
        ids = {value: i for i, value in enumerate(v for op in ops for v in op.results)}
        return [tuple(ids[arg] for arg in op.operands) for op in ops if op.name == "llvm.call"]

    return calls(original) == calls(broken)


#: checker -> (the argument that is the pass's result, how to break it, how to judge a broken one)
CHECKERS = {
    T + "common.movement.windows:check_spans": ("spans", break_intervals, same_intervals),
    T + "common.movement.windows:check_reduction_runs": ("runs", break_intervals, same_intervals),
    T + "common.movement.window_groups:check_window_steps": ("steps", break_intervals, same_intervals),
    T + "common.loops.regular_steps:check": ("after", break_calls, same_calls),
    "merlin.compiler.pipeline:check": ("text", break_coefficients, same_outputs),
    T + "systolic.dense.verification:verify_compact_dense": ("kernel", break_schedule, same_dense),
    T + "systolic.panels.verification:verify_dense_panel_pipeline": ("kernel", break_schedule, same_dense),
    T + "systolic.panels.verification:_verify_dense_epochs": ("kernel", break_schedule, same_dense),
    T + "systolic.panels.segmented_pipeline:verify_dense_segmented_pipeline": ("kernel", break_schedule, same_dense),
    T + "systolic.shared_operands.shared_lhs_checks:verify_compact_dense_group": ("kernel", break_schedule, same_dense),
    T + "systolic.shared_operands.shared_rhs_checks:verify_dense_shared_rhs": ("kernel", break_schedule, same_dense),
    T + "systolic.panels.array_retention:verify_dense_array_retention": ("proposal", break_schedule, same_dense),
    T + "common.loops.configuration:verify_configuration_rewrite": ("modified", break_schedule, same_configuration),
    T + "common.loops.configuration_loops:verify_loop_configuration_rewrite": ("actual", break_schedule, same_configuration),
    T + "common.loops.configuration_loops:verify_counted_configuration_rewrite": ("actual", break_schedule, same_configuration),
    T + "common.storage.temporaries:verify_temporary_storage": ("realized", break_schedule, same_storage),
    T + "common.loops.completion_events:verify_stream_fusion": ("fused", break_schedule, same_streams),
    T + "systolic.convolution.choices:verify_resident_weights": ("resident", break_effects, same_convolution),
    T + "systolic.spatial.rolling_window:verify_grouped_rolling_window": ("module", break_module, same_trace),
    "merlin.compiler.lower.checks:check_schedules": ("after", _text(), same_product),
}

_seen, _busy = collections.Counter(), False


def _wrap(name, checker, slot, mistakes, same):
    signature = inspect.signature(checker)

    @functools.wraps(checker)
    def wrapped(*args, **kwargs):
        global _busy
        report = checker(*args, **kwargs)
        test = os.environ.get("PYTEST_CURRENT_TEST", "").partition("::")[0]
        if _busy or _seen[name, test] >= SCHEDULES:
            return report
        _busy = True
        _seen[name, test] += 1
        try:
            _plant(name, checker, slot, mistakes, same, signature.bind(*args, **kwargs).arguments, test)
        finally:
            _busy = False
        return report

    return wrapped


def _plant(name, checker, slot, mistakes, same, given, test):
    held = given[slot]
    original = held.kernel if slot == "proposal" else held
    known = dict(given)
    if name.endswith(":check_schedules"):
        units = [row["tile"] for row in given["design"].software["mappings"].values() if row["operation"] == "matmul"]
        slots = given["design"].software.get("programming", {}).get("hazard_policy") == "software_scheduled"
        known["lanes"] = 0 if slots or len({tuple(u) for u in units}) != 1 or len(set(units[0])) != 1 else units[0][0]
    start = time.monotonic()
    with open(os.environ["PLANTED_OUT"], "a") as out:
        for kind, where, broken in mistakes(original, random.Random(_seen[name, test])):
            if SECONDS and time.monotonic() - start > SECONDS:
                break
            passed = {**given, slot: replace(held, kernel=broken) if slot == "proposal" else broken}
            try:
                if not os.environ.get("PLANTED_BLIND"):
                    result = checker(**passed)
                    if name == "merlin.compiler.pipeline:check" and not result["ok"]:
                        raise ValueError("pipeline output or conversions differ")
            except Exception as error:
                verdict, note = "refused" if isinstance(error, ValueError) else "crashed", f"{type(error).__name__}: {error}"
            else:
                try:
                    agrees = same(original, broken, known)
                    verdict, note = ("unknown" if agrees is None else "harmless" if agrees else "WRONG"), ""
                except Exception as error:
                    # The original must run; then a broken schedule that cannot is wrong.
                    same(original, original, known)
                    verdict, note = "WRONG", f"does not run: {type(error).__name__}: {error}"
            if verdict == "WRONG" and (folder := os.environ.get("PLANTED_KEEP")):
                path = os.path.join(folder, f"{os.getpid()}-{_seen[name, test]}-{abs(hash((kind, where, str(broken))))}.txt")
                with open(path, "w") as file:
                    file.write(f"{name}\n{test}\n{kind}: {where}\n--- original\n{original}\n--- broken\n{broken}\n")
            out.write(json.dumps({"checker": name, "test": test, "mistake": kind, "where": where, "verdict": verdict,
                                  "note": note[:200]}) + "\n")


def pytest_collection_finish(session):
    swap = {}
    for name, (slot, mistakes, same) in CHECKERS.items():
        module, _, function = name.partition(":")
        checker = getattr(importlib.import_module(module), function)
        swap[id(checker)] = _wrap(name, checker, slot, mistakes, same)
    for module in list(sys.modules.values()):
        for key, value in list(getattr(module, "__dict__", {}).items()):
            if id(value) in swap and callable(value):
                setattr(module, key, swap[id(value)])
