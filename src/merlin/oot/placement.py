"""Verified placed MLIR for out-of-tree lowering and host/device linkage."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from itertools import pairwise

from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region
from xdsl.rewriter import Rewriter

from merlin.common.digest import canonical_json
from merlin.compiler.frontend import ir
from merlin.compiler.placement import outlined
from merlin.compiler.schedule import program
from merlin.contracts import Design
from merlin.runtime.device_calls import bind_dispatch, group_ports, typed_call
from merlin.runtime.device_calls import bind_group as bind_group_calls
from merlin.runtime.host_phase import outline_host


class PlacedProgram:
    """Read target-verified dispatches and bind the ones the backend lowers.

    Indices always refer to the original entry's lexical dispatch sequence.
    Backend code owns routine emission and any ABI layout adapters.
    A module is copied before the checks, so that nothing outside can change what they passed.
    """

    def __init__(self, source: str | builtin.ModuleOp, design: Design | Sequence[Design], *, dialects=(),
                 schedule: str | None = None):
        self.module = source.clone() if isinstance(source, builtin.ModuleOp) else ir.parse(source, dialects=dialects)
        designs = [design] if isinstance(design, Design) else design
        outlined.verify(self.module, designs)
        self.schedule = (program.build(self.module, verified=True) if schedule is None
                         else program.read(schedule, self.module, verified=True))
        self.dispatches = tuple(outlined.dispatches(self.module))
        self._calls = Counter(row.function for row in self.dispatches)
        self._bound: set[int] = set()
        self._bindings: dict[str, str] = {}

    def _release(self, function):
        """Erase a definition once its last call is bound."""
        self._calls[function] -= 1
        if not self._calls[function]:
            Rewriter.erase_op(function)

    def bind(self, index: int, symbol: str, *, arguments=None, result_types=None, restore=None) -> None:
        """Replace one outlined call with a typed bare-pointer device call."""
        if index < 0 or index >= len(self.dispatches) or index in self._bound:
            raise ValueError(f"expected an unbound placed dispatch index, got {index}")
        dispatch = self.dispatches[index]
        contract = self._contract(index, dispatch)
        bind_dispatch(self.module, ir.entry_function(self.module), dispatch.call, symbol, contract=contract,
                      arguments=arguments, result_types=result_types, restore=restore)
        self._release(dispatch.function)
        self._bound.add(index)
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
            if row.schedule or row.retained_operand:
                raise ValueError("grouped calls do not support specialized layout or residency adapters")
            if "kind" not in row.attributes and any(product.operands != (0, 1) or product.bias is not None
                                                               for product in row.projections()):
                raise ValueError("grouped calls require original dense argument layouts and no implicit adaptation")
        bind_group_calls(self.module, ir.entry_function(self.module), [row.call for row in rows], symbol)
        for row in rows:
            self._release(row.function)
        self._bound.update(checked.indices)
        return checked

    @staticmethod
    def image_ports(rows):
        """Return external operands, each once, and escaping results in the unit's image ABI order."""
        arguments, exported = group_ports([row.call for row in rows])
        return list(dict.fromkeys(arguments)), exported

    def adjacent_images(self, *, split_before: Sequence[int] = ()) -> dict[tuple[int, ...], str]:
        """Group maximal same-unit runs, with optional extra cuts before dispatch indices."""
        if (any(type(i) is not int or not 0 < i < len(self.dispatches) for i in split_before)
                or len(set(split_before)) != len(split_before)):
            raise ValueError("image cuts must be distinct dispatch indices after the first")
        cuts = set(split_before)
        groups = []
        for index, row in enumerate(self.dispatches):
            previous = self.dispatches[index - 1] if index else None
            if previous is None or previous.unit != row.unit or row.call.prev_op is not previous.call or index in cuts:
                groups.append([])
            groups[-1].append(index)
        return {tuple(group): f"__merlin_image_{i}" for i, group in enumerate(groups)}

    def _images(self, selection, *, native):
        if self._bound or self.module.attributes.get(outlined.REUSE, builtin.ArrayAttr([])).data:
            raise ValueError("an image graph requires an unbound program with materialized residency")
        ordered = sorted(selection.items())
        symbols = [symbol for _, symbol in ordered]
        if ([index for indices, _ in ordered for index in indices] != list(range(len(self.dispatches)))
                or len(set(symbols)) != len(symbols)):
            raise ValueError("an image graph requires distinct symbols covering each dispatch once")
        module = self.module.clone()
        entry = ir.entry_function(module)
        block = entry.body.block
        rows = outlined.dispatches(module)
        if any(row.call.parent is not block for row in rows):
            raise ValueError("an image graph requires every dispatch in the entry block")
        taken = {op.sym_name.data for op in module.ops if isinstance(op, func.FuncOp)}
        if taken.intersection(symbols):
            raise ValueError("image symbols must be fresh")
        slices = {}
        for indices, symbol in ordered:
            members = [rows[index] for index in indices]
            if any(b.call.prev_op is not a.call or b.unit != a.unit for a, b in pairwise(members)):
                raise ValueError("an image requires adjacent calls of one unit")
            slices[symbol], *ports = _typed_slice(module, members, entry.sym_name.data)
            bind_group_calls(module, entry, [row.call for row in members], symbol, image_ports=ports, native=native)
        for function in dict.fromkeys(row.function for row in rows):
            Rewriter.erase_op(function)
        if len(module.ops) != 1 + len(slices):
            raise ValueError("an image graph supports only placed calls and host operations in its entry")

        module.attributes.clear()
        module.verify()
        return module, slices

    def native_images(self, selection: Mapping[tuple[int, ...], str]) -> tuple[builtin.ModuleOp, dict[str, str]]:
        """Keep the host operations in one entry for compile_host_graph, with the same image cuts and ports."""
        return self._images(selection, native=True)

    def image_graph(self, selection: Mapping[tuple[int, ...], str]) -> tuple[str, dict[str, str], dict[str, str]]:
        """Return a typed call graph, its placed image slices, and its outlined host regions.

        Each symbol covers adjacent calls of one unit, which need no connection,
        and each external value gets one port. Slices keep the tensor types and
        port order for ``link_runtime_calls``. Host spans keep their graph ABI.
        """
        module, slices = self._images(selection, native=False)
        entry = ir.entry_function(module)
        block = entry.body.block
        taken = {op.sym_name.data for op in module.ops if isinstance(op, func.FuncOp)}
        hosts = {}
        devices = {op for op in block.ops if isinstance(op, func.CallOp)}
        operations, values, _, _, regions = program.block_graph(block, block.args, devices, ())
        for region in regions:
            if region["target"] == "device":
                continue
            symbol = f"__merlin_host_{len(hosts)}"
            if symbol in taken:
                raise ValueError("host region symbols must be fresh")
            spans = [operations[key] for key in region["operations"]]
            inputs, outputs = ([values[slot] for slot in region[port]] for port in ("inputs", "outputs"))
            hosts[symbol] = outline_host(inputs, outputs, spans, join_in_place=True)
            results = typed_call(module, spans[0], symbol, inputs, outputs)
            for slot, old, new in zip(region["outputs"], outputs, results, strict=True):
                old.replace_all_uses_with(new)
                values[slot] = new
            for op in reversed(spans):
                Rewriter.erase_op(op)
        entry.detach()
        module.body.block.add_op(entry)
        module.verify()
        return ir.print_generic(module), slices, hosts

    def contracts(self) -> list[dict]:
        """Describe the checked dispatches for a compiler running in a separate sandbox."""
        return [self._contract(index, dispatch) for index, dispatch in enumerate(self.dispatches)]

    def verify_contracts(self, rows: Sequence[dict]) -> None:
        """Replay the ordered dispatch ABI after a JSON round trip.

        Operands and grouped scales travel as JSON arrays. Comparing the wire
        representation preserves their order and distinguishes booleans,
        integers and floating-point literals even when Python equates them.
        """
        if not isinstance(rows, (tuple, list)) or len(rows) != len(self.dispatches):
            raise ValueError("expected one contract per placed dispatch")
        for index, (dispatch, row) in enumerate(zip(self.dispatches, rows, strict=True)):
            expected = self._contract(index, dispatch)
            if not isinstance(row, dict) or row.keys() != expected.keys():
                raise ValueError(f"dispatch {index} has missing or unexpected ABI fields")
            for key, value in expected.items():
                if canonical_json(row[key]) != canonical_json(value):
                    raise ValueError(f"dispatch {index} disagrees with placed {key}")

    @staticmethod
    def _contract(index, dispatch):
        row = {"index": index, "function": dispatch.function.sym_name.data, "unit": dispatch.unit,
               "mapping": dispatch.mapping, "sites": dispatch.sites, "schedule": dispatch.schedule,
               "retained_operand": dispatch.retained_operand, "bound_tile": dispatch.is_tile,
               "command_proof": dispatch.requires_command_proof}
        if dispatch.schedule:
            conv = dispatch.window()
            row["window"] = asdict(conv.window) | {
                "padding_by_side": dict(zip(("top", "left", "bottom", "right"), conv.window.padding, strict=True)),
                "output_spatial": conv.window.output_spatial, "filters": conv.filters,
                "image_permutation": conv.image_permutation, "weight_permutation": conv.weight_permutation,
                "transpose_output": conv.transpose_output,
            }
        if dispatch.is_elementwise:
            row["elementwise"] = asdict(dispatch.elementwise())
        elif dispatch.is_move:
            row["moves"] = asdict(dispatch.moves())
        elif not dispatch.is_tile:
            row["projections"] = [asdict(product) for product in dispatch.projections()]
        if not (dispatch.is_tile or dispatch.is_elementwise or dispatch.is_move):
            _check_products(dispatch, row)
        return row


def _check_products(dispatch, row):
    """Fail before target codegen if the exported ABI lost an output or its arithmetic."""
    products = row.get("projections", ())
    fields = {"operands", "bias", "scale", "relu"}
    if (not isinstance(products, (tuple, list)) or len(products) != len(dispatch.call.results)
            or any(not isinstance(p, dict) or not fields <= p.keys() for p in products)):
        raise ValueError("each contraction result requires a complete projection")
    if dispatch.schedule:
        # Compare the wire representation to the actual window body, independently
        # of how the projection builder mapped that body to a product.
        expected = asdict(dispatch.window_readout()) | {
            "operands": (0, 1), "bias": 2 if len(dispatch.call.operands) == 3 else None,
        }
        if canonical_json(products) != canonical_json([expected]):
            raise ValueError("exported window projection disagrees with placed arithmetic")


def _typed_slice(module, rows, entry):
    """Return the calls of one image as placed MLIR with its call's ports.

    The text states only the computation, so equal images are equal text. Functions are named by
    call position, and source sites and provenance stay with the program.
    """
    inputs, outputs = PlacedProgram.image_ports(rows)
    names = {}
    for index, row in enumerate(rows):
        names.setdefault(row.function, f"__merlin_dispatch_{index}")
    block = Block(arg_types=[value.type for value in inputs])
    mapped = dict(zip(inputs, block.args, strict=True))
    for row in rows:
        clone = func.CallOp(names[row.function], [mapped[value] for value in row.call.operands], row.call.result_types)
        mapped.update(zip(row.call.results, clone.results, strict=True))
        block.add_op(clone)
    block.add_op(func.ReturnOp(*(mapped[value] for value in outputs)))
    function = func.FuncOp(entry, ([value.type for value in inputs], [value.type for value in outputs]), Region(block))
    functions = []
    for row in {row.function: row for row in rows}.values():
        # A result returned at the cut is no longer read only by later dispatches on its unit.
        attributes = dict(row.attributes)
        kept = [index for index in attributes["resident_results"].get_values()
                if row.call.results[index] not in outputs]
        attributes["resident_results"] = builtin.DenseArrayBase.from_list(builtin.i64, kept)
        attributes["sites"] = builtin.ArrayAttr([])
        functions.append(row.function.clone())
        functions[-1].sym_name = builtin.StringAttr(names[row.function])
        for op in functions[-1].walk():
            op.attributes = {key: value for key, value in op.attributes.items() if not key.startswith("prov.")}
        functions[-1].attributes[outlined.PLACEMENT] = builtin.DictionaryAttr(attributes)
    sliced = builtin.ModuleOp([function, *functions])
    sliced.attributes.update(module.attributes)
    unit = rows[0].unit
    sliced.attributes[outlined.UNITS] = builtin.DictionaryAttr({unit: module.attributes[outlined.UNITS].data[unit]})
    return ir.print_generic(sliced), inputs, outputs
