"""Run a placed program whose device calls are compiled to device images and whose other operations run on this machine.

:func:`split` puts the device calls into groups that need nothing from the host in between. Each group becomes a placed
program of its own, which a compiler turns into one image, and one external call in the program of the host.
:func:`link` compiles the program of the host. Its external calls go to a Python function that runs the images.
"""

import ctypes
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from pathlib import Path
from types import SimpleNamespace

from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region
from xdsl.rewriter import Rewriter

from merlin.common.placed_ir import UNITS
from merlin.compiler.frontend import ir
from merlin.compiler.interface.movement import Move
from merlin.compiler.placement import outlined

from .device_calls import bind_group, replace_with_call
from .host_calls import compile_host_graph
from .host_phase import HostProfile, outline_host

# The instruction memory of a device bounds the program of one image.
MAX_CALLS = 32

Device = Callable[[int, list[bytes]], list[bytes]]


@dataclass(frozen=True)
class Image:
    """Device calls that run as one image: their placed program and which values of the external call it takes."""

    symbol: str
    interface: str
    arguments: tuple[int, ...]


def has_host_operations(module, design) -> bool:
    return outlined.verify(module, [design])["host_ops"] > 0


def _size(typ) -> int:
    return prod(typ.get_shape()) * max(1, typ.element_type.bitwidth // 8)


def _reads(op):
    """The values that an operation takes from outside, those of its regions included."""
    return {value for inner in op.walk() for value in inner.operands if inner is op or not op.is_ancestor(value.owner)}


def _alone(calls, moves):
    """The movements that no computation of the device reads or feeds, not even over other movements."""
    joined, left = calls.keys() - moves, set(moves)
    while near := {call for call in left if any(value.owner in joined for value in call.operands)
                   or any(use.operation in joined for value in call.results for use in value.uses)}:
        joined |= near
        left -= near
    return left


def _to_host(call, function):
    """Do on the host what a call does."""
    body = function.body.block
    values = dict(zip(body.args, call.operands, strict=True))
    operations = [op.clone(value_mapper=values) for op in body.ops if op is not body.last_op]
    Rewriter.replace_op(call, operations, [values[value] for value in body.last_op.operands])


def _later(stages, moves, limit):
    """Put a movement into the first group that reads its result, unless the host reads it too or its own group computes its operand."""
    groups = [group for _, group in stages]
    for place, group in reversed([*enumerate(groups)]):
        for move in reversed([call for call in group if call in moves]):
            users = [use.operation for value in move.results for use in value.uses]
            places = [next((at for at, other in enumerate(groups) if user in other), place) for user in users]
            target = min(places, default=place)
            if target > place and len(groups[target]) < limit and not any(
                    value.owner in group and value.owner not in moves for value in move.operands):
                group.remove(move)
                groups[target].insert(0, move)


def _schedule(block, calls, moves, limit):
    """Order the operations so that every device call waits for the host as late as possible, and return the groups."""
    ready, pending, stages = set(block.args), list(block.ops)[:-1], []
    reads = {op: _reads(op) for op in pending}
    while pending:
        order = []
        waiting, group = [], []
        for op in pending:
            if op not in calls and reads[op] <= ready:
                order.append(op)
                ready.update(op.results)
            else:
                waiting.append(op)
        pending = []
        for op in waiting:
            if op in calls and len(group) < limit and reads[op] <= ready:
                group.append(op)
                ready.update(op.results)
            else:
                pending.append(op)
        stages.append((order, group))
    _later(stages, moves, limit)
    for op in (op for order, group in stages for op in (*order, *group)):
        op.detach()
        block.insert_op_before(op, block.last_op)
    return [group for _, group in stages if group]


def _interface(calls, functions, units):
    """The placed program of a group. It has the live results as outputs, and each input once."""
    produced = {value: None for call in calls for value in call.results}
    passed = [value for call in calls for value in call.operands if value not in produced]
    inputs = list(dict.fromkeys(passed))
    outputs = [value for value in produced if not value.uses or any(use.operation not in calls for use in value.uses)]
    block = Block(arg_types=[value.type for value in inputs])
    values = dict(zip(inputs, block.args, strict=True))
    for call in calls:
        block.add_op(call.clone(value_mapper=values))
    block.add_op(func.ReturnOp(*(values[value] for value in outputs)))
    entry = func.FuncOp("forward", ([v.type for v in inputs], [v.type for v in outputs]), Region(block))
    module = builtin.ModuleOp([entry, *(function.clone() for function in dict.fromkeys(functions[call] for call in calls))], {UNITS: units})
    return module, tuple(passed.index(value) for value in inputs)


def split(module, design, *, limit=MAX_CALLS) -> list[Image]:
    """Replace the device calls of a placed program with external calls, and return one image for each group of them. A movement
    between operations of the host stays there."""
    outlined.verify(module, [design])
    entry = ir.entry_function(module)
    block = entry.body.block
    rows = outlined.dispatches(module)
    functions = {row.call: row.function for row in rows}
    if any(call.parent is not block for call in functions):
        raise ValueError("a device image takes calls of the entry block only")
    moves = {row.call for row in rows if row.is_operation and isinstance(row.step(), Move)}
    for call in _alone(functions, moves):
        _to_host(call, functions[call])
    units = module.attributes.pop(UNITS)
    images = []
    for index, calls in enumerate(_schedule(block, functions, moves, limit)):
        interface, arguments = _interface(calls, functions, units)
        outlined.verify(interface, [design])
        images.append(Image(f"merlin_image_{index}", ir.print_generic(interface), arguments))
        if len(calls) == 1:
            replace_with_call(module, entry, calls[0], images[-1].symbol)
        else:
            bind_group(module, entry, calls, images[-1].symbol)
    for function in dict.fromkeys(functions.values()):
        Rewriter.erase_op(function)
    module.verify()
    return images


def on_host(module, design):
    """The program with every device call replaced by the arithmetic of its placed function. A matrix product rounds as the tile
    of the design does."""
    from merlin.compiler.placement.products import products_as_tiles

    outlined.verify(module, [design])
    module = products_as_tiles(module, design)
    rows = outlined.dispatches(module)
    for row in rows:
        body = (outlined.tile_region(design, row.mapping, list(row.call.operand_types), host=True).block if row.is_tile
                else row.block)
        values = dict(zip(body.args, row.call.operands, strict=True))
        operations = [op.clone(value_mapper=values) for op in body.ops if op is not body.last_op]
        Rewriter.replace_op(row.call, operations, [values[value] for value in body.last_op.operands])
    outlined.erase_functions(rows)
    entry = ir.entry_function(module)
    operations = list(entry.body.block.ops)
    return ir.parse(outline_host(entry.body.block.args, operations[-1].operands, operations[:-1]))


class HostProgram:
    """A program of the host, compiled for this machine.

    ``device(index, arguments)`` gets the bytes of the inputs of image ``index`` and returns the bytes of its outputs.
    """

    def __init__(self, library: Path, signature, images, calls):
        self.library, self.images, self.calls = ctypes.CDLL(str(library)), images, calls
        self.inputs, self.outputs = ([_size(typ) for typ in types] for types in (signature.inputs, signature.outputs))

    def __call__(self, arguments: list[bytes], device: Device | None = None) -> list[bytes]:
        if [len(value) for value in arguments] != self.inputs:
            raise ValueError("the arguments differ from the signature of the program")
        failure = []

        def call(index, pointers):
            if failure:
                return
            try:
                image, (inputs, outputs) = self.images[index], self.calls[index]
                passed = [ctypes.string_at(pointers[i], size) for i, size in enumerate(inputs)]
                results = device(index, [passed[i] for i in image.arguments])
                if [len(value) for value in results] != outputs:
                    raise ValueError(f"image {index} returned results of another size")
                for i, value in enumerate(results, len(inputs)):
                    ctypes.memmove(pointers[i], value, len(value))
            except Exception as error:      # ctypes cannot pass an exception through the compiled program
                failure.append(error)

        callback = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))(call)
        if self.images:
            target = ctypes.c_void_p.in_dll(self.library, "merlin_run_image")
            target.value = ctypes.cast(callback, ctypes.c_void_p).value
        buffers = [ctypes.create_string_buffer(value, max(1, len(value))) for value in arguments]
        results = [ctypes.create_string_buffer(size) for size in self.outputs]
        self.library.forward(*(ctypes.byref(buffer) for buffer in (*buffers, *results)))
        if failure:
            raise failure[0]
        return [buffer.raw for buffer in results]


def link(module, images, directory: Path, *, timeout=300) -> HostProgram:
    """Compile the program of the host for this machine, with one C function for each external call."""
    from merlin.infra.processes import run

    directory.mkdir(parents=True, exist_ok=True)
    signature = ir.entry_function(module).function_type
    declared = {op.sym_name.data: op.function_type.inputs.data for op in module.ops
                if isinstance(op, func.FuncOp) and not op.body.blocks}
    calls, source = [], ["void (*merlin_run_image)(int, void **);\n"]
    for index, image in enumerate(images):
        sizes = [_size(typ) for typ in declared[image.symbol]]
        results = len(ir.entry_function(ir.parse(image.interface)).function_type.outputs)
        calls.append((sizes[:len(sizes) - results], sizes[len(sizes) - results:]))
        names = [f"a{i}" for i in range(len(sizes))]
        source.append(f"void {image.symbol}({', '.join('void *' + name for name in names)}) {{\n"
                      f"    void *all[] = {{{', '.join(names)}}};\n    merlin_run_image({index}, all);\n}}\n")
    glue = directory / "images.c"
    glue.write_text("".join(source))
    triple = subprocess.check_output(["cc", "-dumpmachine"], text=True).strip()
    profile = HostProfile(target_triple=triple, object_flags=("-relocation-model=pic",))
    flags = ("-O2", "-fPIC")
    tools = SimpleNamespace(cc="cc", cflags=flags, profile=profile)
    host, _ = compile_host_graph(module, directory, tools, timeout=timeout)
    library = directory / "program.so"
    copy = Path(__file__).with_name("memref_copy.c")
    run(["cc", "-shared", *flags, host, glue, copy, "-lm", "-o", library], timeout=timeout)
    return HostProgram(library.resolve(), signature, images, calls)
