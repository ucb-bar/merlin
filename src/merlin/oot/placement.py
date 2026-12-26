"""Verified placed MLIR for out-of-tree lowering and host/device linkage."""

from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import asdict

from merlin.compiler.frontend import ir
from merlin.compiler.placement import outlined
from merlin.compiler.schedule import program
from merlin.contracts import Design
from merlin.runtime.device_calls import bind_dispatch, bind_group as bind_group_calls


class PlacedProgram:
    """Read target-verified dispatches and bind the ones the backend lowers.

    Indices always refer to the original entry's lexical dispatch sequence.
    Backend code owns routine emission and any ABI layout adapters.
    """

    def __init__(self, source: str, design: Design | Sequence[Design], *, dialects=(), schedule: str | None = None):
        self.module = ir.parse(source, dialects=dialects)
        designs = [design] if isinstance(design, Design) else design
        outlined.verify(self.module, designs)
        self.schedule = (program.build(self.module, verified=True) if schedule is None
                         else program.read(schedule, self.module, verified=True))
        dispatches = defaultdict(deque)
        for row in outlined.dispatches(self.module):
            dispatches[row.function.sym_name.data].append(row)
        self.dispatches = tuple(dispatches[symbol].popleft() for symbol in self.schedule.dispatch_symbols)
        self._bound: set[int] = set()
        self._bindings: dict[str, str] = {}

    def bind(self, index: int, symbol: str, *, arguments=None, result_types=None, restore=None) -> None:
        """Replace one outlined call with a typed bare-pointer device call."""
        if index < 0 or index >= len(self.dispatches) or index in self._bound:
            raise ValueError(f"expected an unbound placed dispatch index, got {index}")
        dispatch = self.dispatches[index]
        contract = self._contract(index, dispatch)
        bind_dispatch(self.module, ir.entry_function(self.module), dispatch.call, symbol, contract=contract,
                      arguments=arguments, result_types=result_types, restore=restore)
        self._bound.add(index)
        self._erase([dispatch])
        if contract["command_proof"]:
            self._bindings[str(index)] = symbol

    def host_graph(self) -> tuple[str, dict[str, str]]:
        """Return host MLIR and the singleton special-dispatch bindings for compile.json."""
        if len(self._bound) != len(self.dispatches):
            raise ValueError("every placed dispatch needs a device call in the host graph")
        return ir.print_generic(self.module), dict(self._bindings)

    def bind_group(self, indices: Sequence[int], symbol: str) -> program.DispatchGroup:
        """Materialize one opted-in same-unit call with checked input and output ports."""
        checked = program.group(self.schedule, indices)
        if self._bound.intersection(checked.indices):
            raise ValueError("a dispatch group cannot include already materialized dispatches")
        rows = [self.dispatches[index] for index in checked.indices]
        for row in rows:
            if row.schedule or row.retained_operand or row.is_tile:
                raise ValueError("grouped calls do not support specialized layout or residency adapters")
            if not (row.is_elementwise or row.is_operation) and any(product.operands != (0, 1) or product.bias is not None
                                              for product in row.projections()):
                raise ValueError("grouped calls require original dense argument layouts and no implicit adaptation")
        bind_group_calls(self.module, ir.entry_function(self.module), [row.call for row in rows], symbol)
        self._bound.update(checked.indices)
        self._erase(rows)
        return checked

    def _erase(self, rows):
        """Remove the functions that no other dispatch still calls."""
        called = {row.function for index, row in enumerate(self.dispatches) if index not in self._bound}
        outlined.erase_functions([row for row in rows if row.function not in called])

    def contracts(self) -> list[dict]:
        """Describe the checked dispatches for a compiler running in a separate sandbox."""
        return [self._contract(index, dispatch) for index, dispatch in enumerate(self.dispatches)]

    @staticmethod
    def _contract(index, dispatch):
        row = {"index": index, "function": dispatch.function.sym_name.data, "unit": dispatch.unit,
               "mapping": dispatch.mapping, "sites": dispatch.sites, "schedule": dispatch.schedule,
               "retained_operand": dispatch.retained_operand, "bound_tile": dispatch.is_tile,
               "command_proof": dispatch.requires_command_proof}
        if dispatch.schedule:
            conv = dispatch.window()
            row["window"] = asdict(conv.window) | {
                "output_spatial": conv.window.output_spatial, "filters": conv.filters,
                "image_permutation": conv.image_permutation, "weight_permutation": conv.weight_permutation,
                "transpose_output": conv.transpose_output,
            }
        elif dispatch.is_elementwise:
            row["elementwise"] = asdict(dispatch.elementwise())
        elif dispatch.is_operation:
            row["operation"] = dispatch.step().record()
        elif not dispatch.is_tile:
            row["projections"] = [asdict(product) for product in dispatch.projections()]
        return row
