"""Lower the ``commands`` level to a target's own instructions, chosen by its design.

``select`` replaces each command with the instructions the design describes for it
(:mod:`merlin.contracts.isa.issue`). ``to_machine`` writes them as the target's generated machine
operations and ``to_llvm`` as LLVM dialect. No step names a target.

    lhs_load(row, rows, cols, host)  ->  LOAD(rs1 = host, rs2 = row | cols << 32 | rows << 48)

Settings that hold for the whole routine are issued once, before the first loop.
"""

from __future__ import annotations

from dataclasses import replace
from math import prod

from merlin.compiler.schedule.blocks import Compute, Load, Preload
from merlin.compiler.schedule.commands.ir import (
    Call, CommandSchedule, Const, Expr, Loop, Ptr, Select, TensorArg, add, mul,
)
from merlin.compiler.schedule.nests.counted import LoadBias, ScaledStore, decode_dense_call
from merlin.contracts.isa.issue import Command, Data, NoCommand, issues, registers
from merlin.contracts.numerics.readout import scale_bits, scale_value, scaled_i8_binding

#: The host waits here until every command issued so far has finished.
WAIT = "wait"
#: The constant row a sum with an offset loads, or a pool with a border.
OFFSET = "offset"


def _number(value):
    if isinstance(value, Const):
        return value.value
    return int(value) if isinstance(value, bool) else value


def _values(value):
    """Every value a choice over loop variables can take."""
    return {*_values(value.then), *_values(value.other)} if isinstance(value, Select) else {_number(value)}


def _calls(body):
    for statement in body:
        yield from _calls(statement.body) if isinstance(statement, Loop) else (statement,)


class _Selector:
    def __init__(self, schedule, design):
        from merlin.compiler.target.systolic.dense.products import resolve
        from merlin.contracts.isa.policy import forbidden

        self.design = design
        self.instructions, self.unit = design.isa["instructions"], resolve(design)
        prohibited = forbidden(design)
        self.usable = lambda instruction: instruction not in prohibited
        self.operand = design.software["memories"][self.unit.operands]["format"]
        self.pitch = {}
        for tensor in schedule.args:
            self.pitch[tensor.name] = tensor.nbytes // prod(tensor.shape) * tensor.shape[-1]
        self.settings: dict[tuple, Command] = {}
        self.rescales = len({value for call in _calls(schedule.body) if call.instr == "store_scaled"
                             for value in _values(dict(call.args)["scale_bits"])}) > 1
        self.window, self.offset = schedule.window, schedule.offset
        # Settings that differ between stores are issued with each of them.
        self.rescales |= any(call.instr == "pool_store" for call in _calls(schedule.body))

    def issue(self, operation, reads, write):
        """The first described way whose settings agree with those the routine already uses."""
        return self.choose(operation, issues(self.instructions, operation, reads, write, usable=self.usable))

    def choose(self, operation, ways, *, changes=None):
        """Select a realization with settings shared by the whole routine; the form ``changes`` is issued each time."""
        for way in ways:
            wanted, issued = {}, []
            for setting in way.settings:
                if (setting.instruction, setting.form) == changes:
                    issued.append(setting)
                elif any(isinstance(value, Expr | Ptr) for value in setting.fields.values()):
                    break  # a setting that changes inside a loop is not one for the routine
                else:
                    wanted[self.key(setting)] = setting
            else:
                if all(self.settings.get(key, setting) == setting for key, setting in wanted.items()):
                    self.settings |= wanted
                    return [self.call(command) for command in (*issued, *way.commands)]
        raise NoCommand(f"no {operation} realization shares the routine's declared settings")

    def settle(self, body):
        """Choose the settings of loads in an order of their own, so that a load keeps its name wherever a pass moves it."""
        kinds = {}
        for call in _calls(body):
            if call.instr.endswith(("_load", "_fill")):
                args = dict(call.args)
                kinds.setdefault((call.instr, args["host"].tensor if "host" in args else "", str(args.get("stride", args.get("step")))), call)
        for kind in sorted(kinds):
            self.body([kinds[kind]])

    def key(self, setting):
        row = next(row for row in self.instructions if row["id"] == setting.instruction)
        form = next(form for form in row.get("payloads") or [row] if form.get("name", row["id"]) == setting.form)
        return setting.instruction, setting.form, setting.fields.get(form["bank"]) if form["bank"] else None

    def call(self, command):
        """The command with every field packed into the registers it reads."""
        arguments = []
        for register, fields in registers(self.instructions, command).items():
            if len(fields) == 1 and isinstance(fields[0][0], Ptr) and fields[0][1] == 0:
                arguments.append((register, fields[0][0]))
            elif any(isinstance(value, Ptr) for value, *_ in fields):
                raise NoCommand(f"{command.instruction} packs a host address with other fields")
            else:
                packed = add(0, *(mul(value, 1 << offset) for value, offset, _ in fields))
                # A fixed ISA register word can have its sign bit set. Give
                # SCF the equivalent signed i64 literal, preserving its bits.
                if isinstance(packed, Const) and 1 << 63 <= packed.value < 1 << 64:
                    packed = Const(packed.value - (1 << 64))
                arguments.append((register, packed))
        return Call(f"{command.instruction}.{command.form}", tuple(arguments))

    def body(self, statements):
        result, waiting = [], None
        for statement in statements:
            if type(statement) is Loop:
                if waiting is not None:
                    raise NoCommand("a product's result is named but the product does not follow")
                result.append(replace(statement, body=self.body(statement.body)))
                continue
            if statement.instr in ("sum_load", "sum_fill", "sum_store", "pool_store", "fence"):
                result += self.sum(statement.instr, dict(statement.args))
                continue
            operation = decode_dense_call(statement)
            if waiting is not None and type(operation) is not Compute:
                raise NoCommand("a product's result is named but the product does not follow")
            host = dict(statement.args).get("host")
            if type(operation) is Preload:
                waiting = operation
            elif type(operation) is Compute:
                if waiting is None:
                    raise NoCommand("a product has no result")
                result += self.product(operation, waiting)
                waiting = None
            else:
                result += self.transfer(operation, host)
        if waiting is not None:
            raise NoCommand("a product's result is named but the product does not follow")
        return tuple(result)

    def transfer(self, op, host):
        rows, cols = _number(op.rows), _number(op.cols)
        outside = Data("host", host, rows, cols, stride=self.pitch[host.tensor])
        if type(op) is LoadBias:  # every row reads the same values
            inside = Data(self.unit.sums, _number(op.accumulator_row), rows, cols, block_stride=self.unit.tile[0])
            return self.issue("move", [replace(outside, stride=0)], inside)
        if type(op) is Load:
            outside = replace(outside, stride=outside.stride * _number(op.step))
            # The parts of a wide tile sit one tile height apart, as the schedule's rows assume.
            inside = Data(self.unit.operands, _number(op.row), rows, cols, block_stride=self.unit.tile[0])
            return self.issue("move", [outside], inside)
        inside = Data(self.unit.sums, _number(op.accumulator_row), rows, cols, block_stride=self.apart(cols))
        if type(op) is ScaledStore:
            return self.scaled_store(_number(op.scale_bits), _number(op.relu), inside, outside)
        return self.issue("move", [inside], outside)

    def apart(self, cols):
        """The tiles of a transfer wider than one are a tile's rows apart."""
        return self.unit.tile[0] if any(type(some) is int and some > self.unit.tile[2] for some in _values(cols)) else None

    def sum(self, name, args):
        """A command of a routine that adds or pools byte tensors in the unit's partial-sum memory."""
        if name == "fence":
            return [Call(WAIT, ())]
        rows, cols = _number(args["rows"]), _number(args["cols"])
        inside = Data(self.unit.sums, _number(args["accumulator_row"]), rows, cols,
                      block_stride=self.apart(cols) if name.endswith("store") else self.unit.tile[0])
        if name == "pool_store":
            pool = [_number(args[key]) for key in ("rows", "columns", "out_rows", "out_columns", "line")]
            return self.scaled_store(scale_bits(1.0), 0, replace(inside, rows=1),
                                     Data("host", args["host"], None, cols, stride=_number(args["stride"])),
                                     (self.window[0], self.window[2], *pool, None))
        if name == "sum_store":
            return self.scaled_store(scale_bits(1.0), 0, inside, Data("host", args["host"], rows, cols, stride=_number(args["stride"])))
        if name == "sum_fill":  # every row reads the same values
            if _number(args["value"]) != self.offset:
                raise NoCommand(f"fills rows with {_number(args['value'])}, not {self.offset}")
            return self.issue("move", [Data("host", Ptr(OFFSET, Const(0)), rows, cols, stride=0)], inside)
        return self.issue("move", [Data("host", args["host"], rows, cols, stride=_number(args["stride"]), format=self.operand)],
                          replace(inside, accumulate=_number(args["accumulate"])))

    def scaled_store(self, bits, relu, inside, outside, pool=()):
        scales = [scale_value(value) for value in _values(bits)]
        if type(relu) is not int or relu not in (0, 1) or relu and min(scales) < 0:
            raise NoCommand("scaled store requires literal binary32 scales and a compatible ReLU selector")
        binding = scaled_i8_binding(self.design, self.unit.mapping, relu=bool(relu))  # the numerics allow this exit
        ways = issues(self.instructions, "pool" if pool else "rescale", [inside, bits, relu, *pool],
                      replace(outside, format=self.operand), usable=self.usable)
        return self.choose("scaled store", ways, changes=tuple(binding["scale"][:2]) if self.rescales else None)

    def product(self, op, result):
        rows, depth, cols = _number(op.rows), _number(op.cols), _number(result.cols)
        weights = (Data(None) if result.weight_row is None else
                   Data(self.unit.operands, _number(result.weight_row), _number(result.weight_rows), cols))
        return self.issue("matmul", [Data(self.unit.operands, _number(op.input_row), rows, depth), weights],
                          Data(self.unit.sums, _number(result.accumulator_row), rows, cols,
                               accumulate=_number(result.accumulate)))


def select(schedule: CommandSchedule, design) -> CommandSchedule:
    """The same routine in the target's instructions, whose arguments are register values."""
    selector = _Selector(schedule, design)
    selector.settle(schedule.body)
    body = selector.body(schedule.body)
    prologue = tuple(selector.call(setting) for setting in selector.settings.values())
    constant = (TensorArg(OFFSET, (selector.unit.tile[2],), "i32", "read"),) if schedule.offset else ()
    return replace(schedule, args=(*schedule.args, *constant), body=(Call(WAIT, ()), *prologue, *body, Call(WAIT, ())))


def admit(design) -> None:
    """Refuse a design whose own instructions cannot run the schedules of one product larger than a tile."""
    from merlin.compiler.target.systolic.dense.passes import reuse_array, reuse_operands
    from merlin.compiler.target.systolic.dense.products import plan, resolve
    from merlin.compiler.target.common.loops.scf_commands import print_schedules, read_schedules

    m, k, n = resolve(design).tile
    text = print_schedules({"probe": plan((m + 1, k + 1, n + 1), design)})
    for schedule in (text, reuse_array(reuse_operands(text, design), design)):
        select(read_schedules(schedule)["probe"], design)


def admit_form(design, features) -> None:
    """Refuse a dispatch form whose product, convolution or sum this design's own instructions cannot run."""
    from merlin.compiler.discovery.convolution_window import Convolution
    from merlin.compiler.semantic.convolution import Window2D
    from merlin.compiler.target.systolic.dense.products import resolve
    from merlin.compiler.target.systolic.dense.windows import plan_window
    from merlin.compiler.target.systolic.elementwise.pools import plan_pool
    from merlin.compiler.target.systolic.elementwise.sums import plan_sum
    from merlin.contracts.numerics.elementwise import MAX_POOL, SUM
    from merlin.contracts.numerics.readout import GroupedScale

    m, k, n = resolve(design).tile
    if "elementwise" in features:
        operations = {op for row in design.numerics["elementwise"].values() for op in row["operations"]}
        if SUM in operations:
            for offset in (0, 1):
                select(plan_sum((m + 1, n + 1), design, offset=offset), design)
        if MAX_POOL in operations:
            select(plan_pool(Window2D((1, m + 1, m + 2, n + 1), (3, 3), (2, 2), padding=(1, 1, 1, 1)), design), design)
        return
    scale = GroupedScale(n, (0.5, 0.25)) if "scales" in features else 0.5 if "scale" in features else None
    for window in (Window2D((1, 1, m + 1, k + 1), (1, 1)), Window2D((1, 3, m + 1, k + 1), (2, 2), (2, 1), (1, 1), (1, 1, 1, 1))):
        schedule = plan_window(Convolution(window, None, None, None, None, n + 1, False), design,
                               bias="bias" in features, scale=scale, relu="relu" in features)
        select(schedule, design)


# ---- the machine level -----------------------------------------------------------------------------


def to_machine(text: str, design, machine) -> str:
    """Write every routine of a ``commands`` level text with ``machine``'s generated operations."""
    from xdsl.dialects import arith, builtin, func, llvm
    from xdsl.rewriter import Rewriter

    from merlin.compiler.frontend import ir
    from merlin.compiler.target.systolic.dense.products import resolve
    from merlin.compiler.target.common.loops.scf_commands import (
        LOOP, SCHEMA, fold_known_indices, materialize_scf_commands, read_schedules,
    )

    routines = []
    for symbol, schedule in read_schedules(text).items():
        program = materialize_scf_commands(fold_known_indices(select(schedule, design)))
        entry = next(op for op in program.body.block.ops if op.body.blocks)
        for op in list(entry.walk()):
            op.attributes.pop(LOOP, None)
            if not isinstance(op, func.CallOp):
                continue
            command = op.attributes[SCHEMA].data
            name = command["instruction"].data
            if name == WAIT:
                Rewriter.replace_op(op, llvm.InlineAsmOp("fence", "~{memory}", [], [], has_side_effects=True))
                continue
            values, pointers, position, before = [], command["pointers"].data, 0, []
            for register in command["operands"].data:
                value = op.arguments[position]
                position += 1
                if register.data in pointers:
                    base = llvm.PtrToIntOp(value, builtin.i64)
                    total = arith.AddiOp(base.output, op.arguments[position])
                    position += 1
                    before += [base, total]
                    value = total.result
                values.append(value)
            Rewriter.replace_op(op, [*before, machine_operation(machine, *name.split(".", 1), values)], [])
        entry.detach()
        if schedule.offset:
            routines.append(_constant_row(entry, f"{symbol}_{OFFSET}", schedule.offset, resolve(design).tile[2]))
        entry.sym_name = builtin.StringAttr(symbol)
        entry.attributes.clear()
        routines.append(entry)
    module = builtin.ModuleOp(routines)
    module.verify()
    return ir.print_generic(module) + "\n"


def _constant_row(entry, symbol, value, columns):
    """A constant row of ``value``, which ``entry`` reads instead of its last argument."""
    from xdsl.dialects import builtin, llvm

    row, block = llvm.LLVMArrayType(columns, builtin.i32), entry.body.block
    address = llvm.AddressOfOp(symbol, llvm.LLVMPointerType())
    block.insert_op_before(address, block.first_op)
    block.args[-1].replace_all_uses_with(address.result)
    block.erase_arg(block.args[-1])
    entry.update_function_type()
    return llvm.GlobalOp(row, symbol, "internal", constant=True, alignment=4 * columns, value=builtin.DenseIntElementsAttr.from_list(
        builtin.TensorType(builtin.i32, [columns]), [value] * columns))


def machine_operation(machine, instruction: str, form: str, values):
    """The generated operation that takes its registers from ``values``, with every constant field shown."""
    from xdsl.dialects import arith
    from xdsl.dialects.builtin import IntegerAttr

    catalog = machine.catalog
    name, described = next((n, op) for n, op in catalog["operations"].items()
                           if op["mode"] == instruction and op["payload"] in (form, None))
    row = next(row for row in catalog["instructions"] if row["id"] == instruction)
    fields = {key: low for key, (low, *_) in described["attributes"].items()}
    for operand in row["register_operands"]:  # the word says which registers it uses
        if "enable" in operand and operand["access"] == "read":
            fields[f"word_{operand['enable']['field']}"] = 1
    layout = next(f for f in row["payloads"] if f["name"] == form)["registers"]
    for register, value in zip(layout, values, strict=True):
        if isinstance(value.owner, arith.ConstantOp):
            bits = value.owner.value.value.data & ((1 << register["width"]) - 1)
            for field in register["fields"]:
                fields[f"{register['register']}_{field['name']}"] = bits >> field["offset"] & (1 << field["width"]) - 1
    operation = getattr(machine, f"Inst_{name}")
    return operation.build(operands=[list(values)],
                           attributes={key: IntegerAttr(value, machine.U64) for key, value in fields.items()})


# ---- LLVM ------------------------------------------------------------------------------------------


PIPELINE = ("builtin.module(canonicalize,cse,loop-invariant-code-motion,convert-scf-to-cf,canonicalize,cse,"
            "convert-arith-to-llvm,convert-cf-to-llvm,convert-func-to-llvm,reconcile-unrealized-casts)")


def to_llvm(text: str, machine) -> str:
    """Emit each machine operation as its encoded instruction word and lower the rest with MLIR's own passes."""
    from subprocess import run

    from xdsl.dialects import llvm
    from xdsl.rewriter import Rewriter

    from merlin.compiler.frontend import ir
    from merlin.runtime.artifact import llvm_tool

    module = ir.parse(text, dialects=(llvm.LLVM, machine.Machine))
    module.verify()
    for op in list(module.walk()):
        if op.name.startswith(machine.Machine.name + "."):
            if len(op.registers) != 2:
                raise NoCommand(f"{op.name} does not take two host registers")
            word = op.encoded()["word"]
            asm = f".insn r {word & 0x7F}, {word >> 12 & 7}, {word >> 25 & 0x7F}, x{word >> 7 & 31}, $0, $1"
            Rewriter.replace_op(op, llvm.InlineAsmOp(asm, "r,r,~{memory}", op.registers, [], has_side_effects=True))
    result = run([llvm_tool("mlir-opt"), f"--pass-pipeline={PIPELINE}", "--mlir-print-op-generic"],
                 input=ir.print_generic(module), capture_output=True, text=True, timeout=300)
    if result.returncode:
        raise ValueError(f"mlir-opt could not lower the device program: {result.stderr.strip()[-1500:]}")
    return result.stdout
