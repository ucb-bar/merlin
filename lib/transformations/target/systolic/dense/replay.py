"""Expand a counted dense schedule into the flat commands ``merlin.verification.products`` checks.

The rule that judges them is proved in Lean (``products.lean``). What stays trusted is this expansion and the
adapter, which says what each call means.
"""

from __future__ import annotations

from merlin.compiler.schedule.blocks import Compute, Load, Preload, Store
from merlin.compiler.schedule.commands.ir import Expr, Loop, evaluate, instances
from merlin.compiler.target.systolic.dense.contracts import TiledIntegerStore
from merlin.verification import products


class ReplayUnsupported(ValueError):
    """The schedule uses something the proved checker does not describe."""


def dynamic_commands(kernel):
    """How many commands the schedule issues, without expanding it."""
    def count(body):
        return sum(s.extent * count(s.body) if isinstance(s, Loop) else 1 for s in body)

    return count(kernel.body)


def flatten(kernel, problem, storage, adapter, *, drain=None):
    """The schedule's epochs, as lists of flat commands. Without ``drain`` every command finishes before the next."""
    spaces = {backing: number for number, backing in enumerate(
        sorted({view.backing for view in (storage.lhs, storage.rhs, storage.accumulator)}), 1)}
    if len({(view.backing, view.unit_bytes) for view in (storage.lhs, storage.rhs, storage.accumulator)}) != len(spaces):
        raise ReplayUnsupported("one memory is addressed in rows of two sizes")
    epochs, epoch, preload = [], [], None

    def issue(command):
        epoch.append(command)
        if drain is None:
            wait()

    def wait():
        if epoch:
            epochs.append(list(epoch))
            epoch.clear()

    for call, env in instances(kernel):
        if call.instr == drain:
            wait()
            continue
        op = adapter.project(call)

        def at(value):
            return int(evaluate(value, env) if isinstance(value, Expr) else value)

        if preload is not None and type(op) is not Compute:
            raise products.ProductError("a product's result is named but the product does not follow")
        if type(op) is Load:
            if op.gather is not None or op.role not in ("lhs", "weight"):
                raise ReplayUnsupported("a gathered load")
            if at(op.step) != 1:
                raise products.ProductError("a load leaves gaps between rows")
            view = storage.lhs if op.role == "lhs" else storage.rhs
            issue(products.Load(op.role == "weight", at(op.dram_row), at(op.dram_col), at(op.rows), at(op.cols),
                                spaces[view.backing], at(op.row)))
        elif type(op) is Preload:
            if op.weight_row is None or op.weight_rows is None:
                raise ReplayUnsupported("a product that reuses the weights already in the array")
            preload = tuple(at(value) for value in (op.weight_row, op.weight_rows, op.accumulator_row, op.rows, op.cols,
                                                    op.accumulate))
        elif type(op) is Compute:
            if preload is None:
                raise products.ProductError("a product has no result")
            weight_row, weight_rows, sum_row, rows, cols, add = preload
            preload = None
            if (rows, weight_rows) != (at(op.rows), at(op.cols)) or add not in (0, 1):
                raise products.ProductError("a product and its preload disagree")
            issue(products.Product(spaces[storage.lhs.backing], at(op.input_row), spaces[storage.rhs.backing], weight_row,
                                   spaces[storage.accumulator.backing], sum_row, rows, weight_rows, cols, bool(add)))
        elif type(op) in (Store, TiledIntegerStore):
            if type(op) is TiledIntegerStore and divmod(at(op.dram_col), problem.tile_n) != (at(op.readout_tile), 0):
                raise products.ProductError("a store rounds with another column's scale")
            issue(products.Store(spaces[storage.accumulator.backing], at(op.accumulator_row), at(op.dram_row),
                                 at(op.dram_col), at(op.rows), at(op.cols)))
        else:
            raise ReplayUnsupported(f"{type(op).__name__} is not described")
    if preload is not None:
        raise products.ProductError("the last product never runs")
    wait()
    return epochs


def replay(kernel, problem, storage, adapter, *, drain=None, limit):
    """Judge the expanded schedule with the proved rule; ``None`` when it is too long or not described."""
    if dynamic_commands(kernel) > limit:
        return None
    try:
        epochs = flatten(kernel, problem, storage, adapter, drain=drain)
    except ReplayUnsupported:
        return None
    products.check_product(problem.m, problem.k, problem.n, epochs)
    return {"commands": sum(map(len, epochs)), "epochs": len(epochs)}
