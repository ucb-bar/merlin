"""Lower checked dispatch plans to the SCF/SSA consumed by target emitters.

SCF transforms operate on the actual command-bearing IR consumed by emission.
Existing runtime events carry dependencies; existing Stage annotations retain
private-row lifetimes. This conditional compiler mechanism grants no target
completion semantics, ownership, instruction support or execution qualification.
"""

from __future__ import annotations

import hashlib
import io
import json
from functools import lru_cache

from xdsl.dialects import arith, builtin, func, llvm, scf
from xdsl.ir import Block, Region

from merlin.compiler.schedule.commands.ir import (
    Call,
    Const,
    CommandSchedule,
    Loop,
    Ptr,
    Scaled,
    Select,
    Stage,
    Sum,
    Var,
    check_integer_domain,
    check_structure,
)
from merlin.compiler.target.common.loops.completion_events import CARRIED_EVENTS, loop_event_bindings, loop_event_names


SCHEMA = "merlin.scf_commands"
ISSUE_GROUP = "merlin.scf_commands.issue_group"
PERSISTENT_STATE = "merlin.scf_commands.persistent_state"
TENSORS = "merlin.scf_commands.tensors"
SCHEDULE = "merlin.scf_commands.schedule"
#: The name a pass finds a loop by. It survives printing, which an SSA name does not have to.
LOOP = "merlin.scf_commands.loop"
#: The type of one tensor argument's base: the ABI pointer the C emitter's parameter carries.
POINTER = llvm.LLVMPointerType()


def _event_type():
    # Synchronous candidates never import the runtime dialect.
    from merlin.compiler.dialects.runtime import EventType

    return EventType()


def _event(value):
    return value.type.name == "runtime.event"


def _text(module):
    from xdsl.printer import Printer

    stream = io.StringIO()
    Printer(stream=stream, print_generic_format=True).print_op(module)
    return stream.getvalue()


def _digest(module):
    return hashlib.sha256(_text(module).encode()).hexdigest()


def _constant(value):
    if type(value) is not int or not -(1 << 63) <= value < 1 << 63:
        raise ValueError("command indices require bounded signed i64 constants")
    return arith.ConstantOp.from_int_and_width(value, 64)


def _metadata(call, allow_persistent_state=False):
    if (call.sets or call.assumes) and not allow_persistent_state:
        raise ValueError("SCF command bridge does not yet lower persistent configuration annotations")
    return _effect_metadata(call, {n: v.tensor for n, v in call.args if type(v) is Ptr})


def _effect_metadata(call, pointers):
    fields = {
        "instruction": builtin.StringAttr(call.instr),
        "operands": _names(n for n, _ in call.args),
        "pointers": builtin.DictionaryAttr({n: builtin.StringAttr(tensor) for n, tensor in pointers.items()}),
        "awaits": _names(call.awaits),
        "stages": builtin.ArrayAttr(_stage_attr(stage) for stage in call.stages),
    }
    for key, value in (("unit", call.unit), ("produces", call.produces)):
        if value is not None:
            fields[key] = builtin.StringAttr(value)
    return builtin.DictionaryAttr(fields)


def _names(values):
    return builtin.ArrayAttr(builtin.StringAttr(value) for value in values)


def _stage_attr(stage):
    fields = {
        "memory": builtin.StringAttr(stage.memory),
        "row": _coordinate(stage.row),
        "rows": _coordinate(stage.rows),
        "depth": _coordinate(stage.depth),
        "writes": builtin.BoolAttr.from_bool(stage.writes),
    }
    if stage.bank is not None:
        fields["bank"] = _coordinate(stage.bank)
    return builtin.DictionaryAttr(fields)


def _typed_value(value, expected):
    if type(value) is not expected:
        raise ValueError("unexpected SCF command attribute type")
    return value.data


def _typed_names(value):
    return [_typed_value(name, builtin.StringAttr) for name in _typed_value(value, builtin.ArrayAttr)]


def _typed_integer(value, width):
    if type(value) is not builtin.IntegerAttr or value.type != width:
        raise ValueError("unexpected SCF command integer type")
    return value.value.data


def _coordinate(value):
    if type(value) is not int or not 0 <= value < 1 << 63:
        raise ValueError("command storage coordinates require nonnegative signed i64 integers")
    return builtin.IntegerAttr(value, builtin.i64)


def _stage_data(attr):
    fields = _typed_value(attr, builtin.DictionaryAttr)
    required = {"memory", "row", "rows", "depth", "writes"}
    if not required <= fields.keys() <= required | {"bank"}:
        raise ValueError("unknown SCF command stage metadata")
    return {
        "memory": _typed_value(fields["memory"], builtin.StringAttr),
        "row": _typed_integer(fields["row"], builtin.i64),
        "rows": _typed_integer(fields["rows"], builtin.i64),
        "depth": _typed_integer(fields["depth"], builtin.i64),
        "writes": bool(_typed_integer(fields["writes"], builtin.i1)),
        "bank": _typed_integer(fields["bank"], builtin.i64) if "bank" in fields else None,
    }


def _command_data(raw):
    fields = _typed_value(raw, builtin.DictionaryAttr)
    required = {"instruction", "operands", "pointers", "awaits", "stages"}
    if not required <= fields.keys() <= required | {"unit", "produces"}:
        raise ValueError("unknown SCF command metadata")
    return {
        "instruction": _typed_value(fields["instruction"], builtin.StringAttr),
        "operands": _typed_names(fields["operands"]),
        "pointers": {name: _typed_value(ref, builtin.StringAttr)
                     for name, ref in _typed_value(fields["pointers"], builtin.DictionaryAttr).items()},
        "unit": _typed_value(fields["unit"], builtin.StringAttr) if "unit" in fields else None,
        "produces": _typed_value(fields["produces"], builtin.StringAttr) if "produces" in fields else None,
        "awaits": _typed_names(fields["awaits"]),
        "stages": [_stage_data(stage) for stage in _typed_value(fields["stages"], builtin.ArrayAttr)],
    }


def _rename_events(op, awaited, produced):
    fields = dict(op.attributes[SCHEMA].data, awaits=_names(awaited))
    if produced is not None:
        fields["produces"] = builtin.StringAttr(produced)
    op.attributes[SCHEMA] = builtin.DictionaryAttr(fields)


def _state_pairs(pairs):
    """Freeze only closed, unambiguous signed-i64 scalar declarations."""
    if type(pairs) is not tuple:
        raise ValueError("persistent state requires unique named scalar constants")
    encoded = []
    keys = set()
    for pair in pairs:
        if type(pair) is not tuple or len(pair) != 2:
            raise ValueError("persistent state requires unique named scalar constants")
        key, value = pair
        if type(key) is not str or not key or key in keys:
            raise ValueError("persistent state requires unique named scalar constants")
        keys.add(key)
        if type(value) is not Const or type(value.value) is not int or not -(1 << 63) <= value.value < 1 << 63:
            raise ValueError("persistent state admits closed signed-i64 constants only")
        encoded.append([key, {"kind": "const", "value": value.value}])
    return encoded


def _state_annotations(op, allow_persistent_state):
    raw = op.attributes.get(PERSISTENT_STATE)
    if raw is None:
        return (), ()
    if not allow_persistent_state:
        raise ValueError("persistent configuration annotations require explicit opt-in")
    if type(raw) is not builtin.StringAttr:
        raise ValueError("persistent state requires its explicit typed payload")

    def unique_object(pairs):
        data = {}
        for key, value in pairs:
            if key in data:
                raise ValueError("duplicate persistent state metadata field")
            data[key] = value
        return data

    data = json.loads(raw.data, object_pairs_hook=unique_object)
    if type(data) is not dict or set(data) != {"sets", "assumes"}:
        raise ValueError("unknown persistent state metadata")
    result = []
    for name in ("sets", "assumes"):
        if type(data[name]) is not list:
            raise ValueError("malformed persistent state declarations")
        pairs = []
        for pair in data[name]:
            if type(pair) is not list or len(pair) != 2:
                raise ValueError("malformed persistent state declarations")
            key, record = pair
            if (
                type(record) is not dict
                or set(record) != {"kind", "value"}
                or record["kind"] != "const"
                or type(record["value"]) is not int
            ):
                raise ValueError("malformed persistent state scalar type")
            pairs.append((key, Const(record["value"])))
        pairs = tuple(pairs)
        if _state_pairs(pairs) != data[name]:
            raise ValueError("persistent state scalar declarations changed")
        result.append(pairs)
    return tuple(result)


def _tensors(function):
    """The entry's tensor names in ABI order, each bound to its base pointer argument."""
    raw = function.attributes.get(TENSORS)
    if type(raw) is not builtin.ArrayAttr or any(type(n) is not builtin.StringAttr for n in raw.data):
        raise ValueError("command entry requires its explicit tensor argument names")
    names = tuple(n.data for n in raw.data)
    arguments = tuple(function.body.block.args)
    if (
        any(not n for n in names)
        or len(set(names)) != len(names)
        or len(arguments) != len(names)
        or tuple(function.function_type.inputs) != (POINTER,) * len(names)
        or any(v.type != POINTER for v in arguments)
    ):
        raise ValueError("command entry tensor ABI differs from its named base pointers")
    return dict(zip(names, arguments, strict=True))


def _command(op, allow_persistent_state=False):
    """One call's payload, its named operands and its awaited events.

    Each operand is ``(name, tensor, values)``: an index is one i64; a pointer
    names its tensor and is the entry's base pointer for it plus an i64 byte
    offset. The returned Call's args are ``(name, tensor)``, tensor ``None``
    for an index, so a target callback knows which operands address a buffer.
    """
    raw = op.attributes.get(SCHEMA)
    if raw is None:
        raise ValueError("every command call requires its explicit payload")
    data = _command_data(raw)
    if type(data) is not dict or set(data) != {"instruction", "operands", "pointers", "unit", "produces", "awaits", "stages"}:
        raise ValueError("unknown SCF command metadata")
    if (
        type(data["instruction"]) is not str
        or not data["instruction"]
        or type(data["operands"]) is not list
        or any(type(n) is not str or not n for n in data["operands"])
        or len(set(data["operands"])) != len(data["operands"])
        or type(data["pointers"]) is not dict
        or not set(data["pointers"]) <= set(data["operands"])
        or any(type(t) is not str or not t for t in data["pointers"].values())
        or data["unit"] is not None
        and (type(data["unit"]) is not str or not data["unit"])
        or data["produces"] is not None
        and (type(data["produces"]) is not str or not data["produces"])
        or type(data["awaits"]) is not list
        or any(type(n) is not str or not n for n in data["awaits"])
        or len(set(data["awaits"])) != len(data["awaits"])
    ):
        raise ValueError("malformed command identity or event annotations")
    stage_fields = {"memory", "row", "rows", "depth", "writes", "bank"}
    if type(data["stages"]) is not list or any(type(s) is not dict or s.keys() != stage_fields for s in data["stages"]):
        raise ValueError("unknown SCF command stage metadata")
    stages = tuple(Stage(**stage) for stage in data["stages"])
    for stage in stages:
        if (
            type(stage.memory) is not str
            or not stage.memory
            or any(type(x) is not int or x < 0 for x in (stage.row, stage.rows, stage.depth))
            or not stage.rows
            or not stage.depth
            or type(stage.writes) is not bool
            or stage.bank is not None
            and (type(stage.bank) is not int or stage.bank < 0)
        ):
            raise ValueError("invalid retained private-row lifetime")
    entry = op.parent_op()
    while entry is not None and type(entry) is not func.FuncOp:
        entry = entry.parent_op()
    if entry is None:
        raise ValueError("command call lies outside its entry")
    bases = _tensors(entry)
    arguments = tuple(op.arguments)
    operands = []
    position = 0
    for name in data["operands"]:
        tensor = data["pointers"].get(name)
        width = 1 if tensor is None else 2
        values = arguments[position : position + width]
        position += width
        if (
            len(values) != width
            or values[-1].type != builtin.i64
            or tensor is not None
            and (tensor not in bases or values[0] is not bases[tensor])
        ):
            raise ValueError("command SSA indices/pointers differ from the retained payload")
        operands.append((name, tensor, values))
    events = arguments[position:]
    if (
        len(events) != len(data["awaits"])
        or any(not _event(v) for v in events)
        or len(op.results) != int(bool(data["produces"]))
        or any(not _event(v) for v in op.results)
    ):
        raise ValueError("command SSA indices/events differ from the retained payload")
    sets, assumes = _state_annotations(op, allow_persistent_state)
    call = Call(
        data["instruction"],
        tuple((name, tensor) for name, tensor, _ in operands),
        data["unit"],
        data["produces"],
        tuple(data["awaits"]),
        stages,
        sets,
        assumes,
    )
    return call, tuple(operands), events


def materialize_scf_commands(kernel, *, allow_persistent_state=False):
    """Keep counted loops and real command operands in standard SCF/arith/func.

    Operands are integer indices and pointers into tensor arguments. Each
    tensor argument is one ``!llvm.ptr`` entry argument, in kernel order, as
    in the C emitter's signature; a pointer operand passes that base and its
    i64 byte offset, the C emitter's ``(uint8_t *)base + offset``. Nothing
    else is payload: NULL and float operands refuse. Loop-carried events
    require explicit inputs, yields and results; other events close within
    each lexical scope. This module computes no tensor payload.
    Persistent declarations require explicit opt-in and closed i64 constants.
    They remain declarations: actual state visibility/clobbers/readout effects
    must still be proved by the selected target adapter.
    """
    if type(allow_persistent_state) is not bool:
        raise ValueError("persistent state opt-in must be an explicit Boolean")
    if type(kernel) is not CommandSchedule or check_structure(kernel) or kernel.attrs:
        raise ValueError("SCF command bridge requires a checked closed counted schedule")
    from merlin.compiler.schedule.commands.ir import has_carried_events

    carried_mode = has_carried_events(kernel.body)
    check_integer_domain(kernel, 64)
    declarations = {}
    tensors = tuple(t.name for t in kernel.args)
    block = Block(arg_types=[POINTER] * len(tensors))
    bases = dict(zip(tensors, block.args, strict=True))

    def expr(value, env, out):
        if type(value) is Const:
            op = _constant(value.value)
        elif type(value) is Var:
            return env[value.name]
        elif type(value) is Scaled:
            op = arith.MuliOp(expr(value.expr, env, out), expr(Const(value.factor), env, out))
        elif type(value) is Sum:
            result = expr(Const(0), env, out)
            for term in value.terms:
                op = arith.AddiOp(result, expr(term, env, out))
                out.add_op(op)
                result = op.result
            return result
        elif type(value) is Select:
            compare = arith.CmpiOp(env[value.var], expr(Const(value.equals), env, out), "eq")
            out.add_op(compare)
            op = arith.SelectOp(compare.result, expr(value.then, env, out), expr(value.other, env, out))
        else:
            raise ValueError("SCF command bridge admits integer indices and tensor pointers only, never payload")
        out.add_op(op)
        return op.results[0]

    def body(statements, env, out, events):
        for statement in statements:
            if type(statement) is Loop:
                lb, ub, step = (_constant(v) for v in (0, statement.extent, 1))
                out.add_ops((lb, ub, step))
                initial = [events[name] for _, name in statement.iter_args]
                inner = Block(arg_types=[builtin.i64, *(_event_type() for _ in initial)])
                # Without a lexical carry contract a loop body captures the
                # enclosing completed tokens. Programs that declare carried
                # events use only explicitly declared block inputs.
                local_events = (
                    dict(zip((n for n, _ in statement.iter_args), inner.args[1:], strict=True))
                    if carried_mode
                    else dict(events)
                )
                body(statement.body, {**env, statement.var: inner.args[0]}, inner, local_events)
                inner.add_op(scf.YieldOp(*(local_events[name] for name in statement.yields)))
                op = scf.ForOp(lb.result, ub.result, step.result, initial, Region(inner))
                op.attributes[LOOP] = builtin.StringAttr(statement.var)
                if initial:
                    op.attributes[CARRIED_EVENTS] = loop_event_bindings(
                        (name for name, _ in statement.iter_args), statement.results,
                    )
                out.add_op(op)
                for _, name in statement.iter_args:
                    events.pop(name)
                events.update(zip(statement.results, op.results, strict=True))
            elif type(statement) is Call:
                operands = []
                for _, value in statement.args:
                    if type(value) is Ptr:
                        if value.tensor not in bases:
                            raise ValueError("pointer operand names no tensor argument of the kernel")
                        operands.append(bases[value.tensor])
                        value = value.offset
                    operands.append(expr(value, env, out))
                try:
                    operands.extend(events[n] for n in statement.awaits)
                except KeyError as error:
                    raise ValueError("event use must follow its dominating original launch") from error
                types = [_event_type()] if statement.produces else []
                # Calls of one command share its declaration: verifying a call searches all of them.
                kind = statement.instr, tuple(v.type for v in operands), tuple(types)
                external = func.FuncOp.external(f"command_{len(declarations)}", kind[1], types)
                op = func.CallOp(declarations.setdefault(kind, external).sym_name.data, operands, types)
                op.attributes[SCHEMA] = _metadata(statement, allow_persistent_state)
                if statement.sets or statement.assumes:
                    op.attributes[PERSISTENT_STATE] = builtin.StringAttr(
                        json.dumps(
                            {"sets": _state_pairs(statement.sets), "assumes": _state_pairs(statement.assumes)},
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    )
                out.add_op(op)
                if statement.produces:
                    if statement.produces in events:
                        raise ValueError("event names must be unique within a counted iteration")
                    events[statement.produces] = op.results[0]
            else:
                raise ValueError("unknown counted schedule statement")

    body(kernel.body, {}, block, {})
    block.add_op(func.ReturnOp())
    entry = func.FuncOp("command_program", ([POINTER] * len(tensors), []), Region(block))
    entry.attributes[TENSORS] = builtin.ArrayAttr([builtin.StringAttr(n) for n in tensors])
    entry.attributes[SCHEDULE] = _signature(kernel)
    module = builtin.ModuleOp([*declarations.values(), entry], attributes={SCHEMA: builtin.StringAttr(kernel.digest())})
    if carried_mode:
        module.attributes[CARRIED_EVENTS] = builtin.UnitAttr()
    verify_scf_commands(module, allow_persistent_state=allow_persistent_state)
    return module


def _signature(kernel):
    """The schedule's name and typed tensors, which the entry's bare pointers do not say."""
    return builtin.DictionaryAttr({
        "name": builtin.StringAttr(kernel.name),
        "types": builtin.ArrayAttr([builtin.StringAttr(t.dtype) for t in kernel.args]),
        "access": builtin.ArrayAttr([builtin.StringAttr(t.access) for t in kernel.args]),
        "shapes": builtin.ArrayAttr([builtin.DenseArrayBase.from_list(builtin.i64, t.shape) for t in kernel.args]),
        **({"window": builtin.DenseArrayBase.from_list(builtin.i64, kernel.window)} if kernel.window else {}),
        **({"offset": builtin.IntegerAttr(kernel.offset, builtin.i64)} if kernel.offset is not None else {}),
        **({"sum_relu": builtin.UnitAttr()} if kernel.sum_relu else {}),
    })


def read_scf_commands(module):
    """The counted schedule a command program holds: the inverse of :func:`materialize_scf_commands`.

    Loops may start above zero or step by more than one; they come back counted from zero. Events and
    persistent settings are not read yet, so a program with either is refused.
    """
    from merlin.compiler.schedule.commands.ir import TensorArg, add, mul, select

    verify_scf_commands(module)
    entry = _entry(module)
    signature = _typed_value(entry.attributes.get(SCHEDULE), builtin.DictionaryAttr)
    if not {"types", "access", "shapes", "name"} <= signature.keys():
        raise ValueError("the SCF command signature requires types, access modes, shapes and a name")
    names = tuple(_tensors(entry))
    types, access = _typed_names(signature["types"]), _typed_names(signature["access"])
    arrays = _typed_value(signature["shapes"], builtin.ArrayAttr)
    if any(type(shape) is not builtin.DenseArrayBase or shape.elt_type != builtin.i64 for shape in arrays):
        raise ValueError("the SCF command signature requires i64 shape arrays")
    shapes = [tuple(shape.get_values()) for shape in arrays]
    tensors = tuple(TensorArg(*row) for row in zip(names, shapes, types, access, strict=True))
    used = set()

    def name(op):
        hint = _typed_value(op.attributes[LOOP], builtin.StringAttr) if LOOP in op.attributes else "loop"
        chosen, serial = hint, 0
        while chosen in used or chosen in names:
            chosen, serial = f"{hint}_{serial}", serial + 1
        used.add(chosen)
        return Var(chosen)

    def select_index(op, env):
        # A stepped SCF induction variable is low + step * i in the
        # zero-based counted schedule. Only invert the actual induction
        # variable. Arbitrary arithmetic on i may have wrapped in i64.
        condition = op.cond.owner
        if type(condition) is arith.ConstantOp:
            return env[op.lhs if condition.value.value.data else op.rhs]
        if type(condition) is not arith.CmpiOp:
            raise ValueError("arith.select needs a constant or an equality on an SCF induction variable")
        iv, bound = condition.lhs, condition.rhs
        if type(iv.owner) is arith.ConstantOp:
            iv, bound = bound, iv
        if type(iv.owner) is arith.ConstantOp and type(bound.owner) is arith.ConstantOp:
            return env[op.lhs if env[iv] == env[bound] else op.rhs]
        if iv not in indices or type(bound.owner) is not arith.ConstantOp:
            raise ValueError("arith.select needs an SCF induction variable compared with an i64 constant")
        var, low, high, step = indices[iv]
        value = bound.owner.value.value.data
        if not low <= value < high or (value - low) % step:
            return env[op.rhs]
        return select(var, (value - low) // step, env[op.lhs], env[op.rhs])

    indices = {}

    def body(block, env):
        statements = []
        for op in block.ops:
            if type(op) in (arith.AddiOp, arith.MuliOp, arith.SelectOp) and op.result.type != builtin.i64:
                raise ValueError("counted command arithmetic requires i64 indices")
            if type(op) is arith.ConstantOp:
                env[op.result] = Const(op.value.value.data)
            elif type(op) in (arith.AddiOp, arith.MuliOp):
                env[op.result] = (add if type(op) is arith.AddiOp else mul)(env[op.lhs], env[op.rhs])
            elif type(op) is arith.SelectOp:
                env[op.result] = select_index(op, env)
            elif type(op) is scf.ForOp:
                if op.iter_args or ISSUE_GROUP in op.attributes:
                    raise ValueError("a schedule with events or issue groups cannot be read back yet")
                low, high, step = _bounds(op)
                var = name(op)
                indices[op.body.block.args[0]] = (var, low, high, step)
                index = add(mul(var, step), low)
                inner = body(op.body.block, {**env, op.body.block.args[0]: index})
                if high > low and inner:
                    statements.append(Loop(var.name, (high - low + step - 1) // step, inner))
            elif type(op) is func.CallOp:
                metadata, operands, events = _command(op)
                if events or metadata.produces:
                    raise ValueError("a schedule with events or issue groups cannot be read back yet")
                args = tuple((name, env[values[0]] if tensor is None else Ptr(tensor, env[values[1]]))
                             for name, tensor, values in operands)
                statements.append(Call(metadata.instr, args, metadata.unit, stages=metadata.stages))
        return tuple(statements)

    window = tuple(signature["window"].get_values()) if "window" in signature else ()
    if "sum_relu" in signature and not isinstance(signature["sum_relu"], builtin.UnitAttr):
        raise ValueError("sum_relu must be a unit attribute")
    schedule = CommandSchedule(_typed_value(signature["name"], builtin.StringAttr), tensors, body(entry.body.block, {}),
                               window=window, offset=signature["offset"].value.data if "offset" in signature else None,
                               sum_relu="sum_relu" in signature)
    if errors := check_structure(schedule):
        raise ValueError(errors[0])
    return schedule


def fold_known_indices(schedule):
    """Decide every choice whose loop index has one possible value there. The loops stay.

    The index of a loop that runs once is zero.
    """
    from dataclasses import replace

    from merlin.compiler.schedule.commands.ir import add, mul, select

    def value(expression, known):
        if type(expression) is Ptr:
            return replace(expression, offset=value(expression.offset, known))
        if type(expression) is Var:
            return Const(known[expression.name]) if expression.name in known else expression
        if type(expression) is Sum:
            return add(*(value(term, known) for term in expression.terms))
        if type(expression) is Scaled:
            return mul(value(expression.expr, known), expression.factor)
        if type(expression) is Select:
            if expression.var in known:
                return value(expression.then if known[expression.var] == expression.equals else expression.other, known)
            return select(expression.var, expression.equals, value(expression.then, known), value(expression.other, known))
        return expression

    def body(statements, known):
        return tuple(
            replace(s, body=body(s.body, {**known, s.var: 0} if s.extent == 1 else known)) if type(s) is Loop
            else replace(s, args=tuple((name, value(v, known)) for name, v in s.args)) for s in statements)

    return replace(schedule, body=body(schedule.body, {}))


def print_schedules(schedules):
    """The text of the ``commands`` level: one command program per symbol, in order."""
    programs = []
    for symbol, schedule in schedules.items():
        program = materialize_scf_commands(fold_known_indices(schedule))
        program.sym_name = builtin.StringAttr(symbol)
        programs.append(program)
    return _text(builtin.ModuleOp(programs)) + "\n"


def read_schedules(text):
    """The schedules of a ``commands`` level text, by symbol."""
    return dict(_schedules(text))


@lru_cache(maxsize=2)   # a pass reads what the one before it returned
def _schedules(text):
    from merlin.compiler.frontend import ir

    module = ir.parse(text, dialects=(llvm.LLVM,))
    return {name: read_scf_commands(program) for name, program in command_programs(module).items()}


def command_programs(module):
    """Index the closed per-routine programs in an OOT commands-level module."""
    programs = {}
    for program in module.body.block.ops:
        if type(program) is not builtin.ModuleOp or program.sym_name is None or program.sym_name.data in programs:
            raise ValueError("the commands level holds one named command program per device routine")
        _entry(program)
        programs[program.sym_name.data] = program
    return programs


def select_program(module, dispatch=None):
    """Select a standalone program or one named OOT routine in lexical order."""
    if SCHEMA in module.attributes:
        _entry(module)
        if dispatch not in (None, 0):
            raise ValueError("a standalone program has only dispatch 0")
        return module
    programs = command_programs(module)
    if not programs:
        raise ValueError("SCF command program requires its explicit source binding")
    if dispatch is None:
        if len(programs) != 1:
            raise ValueError(f"select --dispatch for one of {len(programs)} routines: {', '.join(programs)}")
        dispatch = 0
    if not 0 <= dispatch < len(programs):
        raise ValueError(f"dispatch must be in [0, {len(programs)})")
    return list(programs.values())[dispatch]


def map_schedules(text, rewrite):
    """Rewrite every schedule of a ``commands`` level text; unchanged schedules leave the text alone."""
    before = read_schedules(text)
    after = {symbol: rewrite(schedule) for symbol, schedule in before.items()}
    return text if after == before else print_schedules(after)


def _entry(module):
    if type(module) is not builtin.ModuleOp or type(module.attributes.get(SCHEMA)) is not builtin.StringAttr:
        raise ValueError("SCF command program requires its explicit source binding")
    if any(type(op) is not func.FuncOp for op in module.body.block.ops):
        raise ValueError("unknown operation outside the command entry")
    entries = [op for op in module.body.block.ops if type(op) is func.FuncOp and op.body.blocks]
    if len(entries) != 1 or entries[0].sym_name.data != "command_program" or len(entries[0].body.blocks) != 1:
        raise ValueError("one closed SCF command entry required")
    if entries[0].function_type.outputs:
        raise ValueError("command entry cannot escape events")
    _tensors(entries[0])
    return entries[0]


def scf_command_tensors(module):
    """The command program's tensor argument names, in its entry's ABI order."""
    return tuple(_tensors(_entry(module)))


def _bounds(op):
    values = []
    from merlin.compiler.target.common.loops.completion_events import loop_event_names

    loop_event_names(op)
    for value in (op.lb, op.ub, op.step):
        owner = value.owner
        if type(owner) is not arith.ConstantOp or type(owner.value) is not builtin.IntegerAttr:
            raise ValueError("command loops need explicit static bounds")
        values.append(owner.value.value.data)
    low, high, step = values
    if not 0 <= low <= high < 1 << 63 or not 0 < step < 1 << 63 or high + step >= 1 << 63:
        raise ValueError("command loop bounds exceed ascending signed i64 control")
    return low, high, step


def _overlap(left, right):
    return (
        left.memory == right.memory
        and (left.writes or right.writes)
        and left.row < right.row + right.rows * right.depth
        and right.row < left.row + left.rows * left.depth
    )


def _check_pending_stages(pending, names, stages):
    for value, active in pending.items():
        for earlier in active:
            for later in stages:
                if _overlap(earlier, later):
                    first = max(earlier.row, later.row)
                    end = min(earlier.row + earlier.rows * earlier.depth, later.row + later.rows * later.depth)
                    raise ValueError(
                        f"private rows reused before their actual event dependency: "
                        f"{later.memory}[{first}, {end}) is still live until {names[value]}"
                    )


def _declared_state_summary(block):
    """Compose constant transfers once per static block, without unfolding loops.

    A transfer requires values read before its first write and leaves its last
    constant writes live. Repetition is valid exactly when those final writes
    satisfy the next iteration's incoming requirements. All subsequent trips
    then have the same transfer. Zero trips contribute neither reads nor writes.
    """
    required, written = {}, {}

    def advance(reads, writes):
        for key, wanted in reads.items():
            if key in written:
                if written[key] != wanted:
                    raise ValueError(f"declared persistent state {key!r} differs from its required value")
            elif key in required and required[key] != wanted:
                raise ValueError(f"conflicting incoming persistent state requirements for {key!r}")
            else:
                required[key] = wanted
        written.update(writes)

    for op in block.ops:
        if type(op) is func.CallOp:
            metadata, _, _ = _command(op, True)
            reads, writes = ({key: value.value for key, value in pairs} for pairs in (metadata.assumes, metadata.sets))
            advance(reads, writes)
        elif type(op) is scf.ForOp:
            low, high, step = _bounds(op)
            trips = (high - low + step - 1) // step
            if not trips:
                continue
            reads, writes = _declared_state_summary(op.body.block)
            if trips >= 2:
                for key, wanted in reads.items():
                    if key in writes and writes[key] != wanted:
                        raise ValueError(f"persistent state loop reentry does not preserve {key!r}")
            advance(reads, writes)
    return required, written


def verify_scf_commands(module, *, max_operations=65536, allow_persistent_state=False):
    """Check closed events and declared staging hazards before callbacks run.

    Rows in the same named memory conservatively alias even across bank tags.
    This checks only declared staging: no physical ownership or target state is
    inferred, and no arbitrary SCF transform receives a semantic certificate.
    Opted-in persistent declarations are checked with initial state unknown,
    including nested counted-loop reentry, without expanding dynamic trips.
    """
    if type(allow_persistent_state) is not bool:
        raise ValueError("persistent state opt-in must be an explicit Boolean")
    # xDSL verifies operand types but permits forward references. Replay
    # evaluates SSA in program order, so validate dominance before decoding.
    def check_scope(block, outer):
        visible = outer.union(block.args)
        for op in block.ops:
            for index, operand in enumerate(op.operands):
                if operand not in visible:
                    owner = operand.owner
                    source = getattr(owner, "name", "block argument")
                    raise ValueError(
                        f"{op.name} operand {index} from {source} is out of scope or used before its definition"
                    )
            for region in op.regions:
                for child in region.blocks:
                    check_scope(child, visible)
            visible.update(op.results)

    module.verify()
    entry = _entry(module)
    if sum(1 for _ in module.walk()) > max_operations:
        raise ValueError("SCF command program exceeds its explicit operation budget")
    check_scope(entry.body.block, set())
    declarations = {
        op.sym_name.data: op for op in module.body.block.ops if type(op) is func.FuncOp and not op.body.blocks
    }
    known = {}

    if CARRIED_EVENTS in module.attributes:
        from merlin.compiler.target.common.loops.completion_events import verify_carried_events

        carried_report = verify_carried_events(
            module, max_operations=max_operations, allow_persistent_state=allow_persistent_state
        )
    else:
        carried_report = None

    def body(block):
        pending = {}
        for op in block.ops:
            if PERSISTENT_STATE in op.attributes and type(op) is not func.CallOp:
                raise ValueError("persistent state declarations belong to actual command calls only")
            if type(op) is scf.ForOp:
                if pending:
                    raise ValueError("events carried into loops require an explicit iter_arg contract")
                low, high, step = _bounds(op)
                if ISSUE_GROUP in op.attributes:
                    marker = op.attributes[ISSUE_GROUP]
                    if (
                        type(marker) is not builtin.DictionaryAttr
                        or set(marker.data) != {"max_issues", "contract_sha256"}
                        or type(marker.data["max_issues"]) is not builtin.IntegerAttr
                        or type(marker.data["contract_sha256"]) is not builtin.StringAttr
                        or len(marker.data["contract_sha256"].data) != 64
                        or any(c not in "0123456789abcdef" for c in marker.data["contract_sha256"].data)
                        or marker.data["max_issues"].type != builtin.i64
                        or not 1 <= (high - low + step - 1) // step <= marker.data["max_issues"].value.data <= 64
                        or any(type(child) is scf.ForOp for child in op.body.walk())
                    ):
                        raise ValueError("malformed or non-innermost completion group")
                body(op.body.block)
            elif type(op) is func.CallOp:
                metadata, _, events = _command(op, allow_persistent_state)
                declaration = declarations.get(op.callee.root_reference.data)
                if (
                    declaration is None
                    or tuple(declaration.function_type.inputs) != tuple(v.type for v in op.arguments)
                    or tuple(declaration.function_type.outputs) != tuple(v.type for v in op.results)
                ):
                    raise ValueError("command declaration and actual SSA call disagree")
                for token_name, event in zip(metadata.awaits, events, strict=True):
                    if event not in known:
                        raise ValueError("unknown or non-dominating completion event")
                    if known[event] != token_name:
                        raise ValueError("event SSA edge differs from its original named producer")
                    pending.pop(event, None)
                _check_pending_stages(pending, known, metadata.stages)
                if metadata.produces:
                    known[op.results[0]] = metadata.produces
                    pending[op.results[0]] = metadata.stages
            elif type(op) not in (
                arith.ConstantOp,
                arith.AddiOp,
                arith.MuliOp,
                arith.CmpiOp,
                arith.SelectOp,
                scf.YieldOp,
                func.ReturnOp,
            ):
                raise ValueError(f"unsupported operation in command control program: {op.name}")
            if type(op) in (arith.ConstantOp, arith.AddiOp, arith.MuliOp, arith.CmpiOp, arith.SelectOp):
                if (
                    any(v.type not in (builtin.i64, builtin.i1) for v in (*op.operands, *op.results))
                    or type(op) is arith.CmpiOp
                    and op.predicate.value.data != 0
                ):
                    raise ValueError("unsupported command index type or predicate")
        if pending:
            raise ValueError("every launched event must complete before loop/entry exit")

    if carried_report is None:
        body(entry.body.block)
    report = {
        "schema": SCHEMA,
        "source_schedule_sha256": module.attributes[SCHEMA].data,
        "command_ir_sha256": _digest(module),
        "target_execution": "NOT_ESTABLISHED",
    }
    if carried_report is not None:
        report["loop_carried_completion"] = carried_report
    if allow_persistent_state:
        required, written = _declared_state_summary(entry.body.block)
        if required:
            raise ValueError(f"persistent state has no earlier setter: {sorted(required)!r}")
        report["declared_persistent_state"] = {
            "final_keys": sorted(written),
            "initial_state": "unknown",
            "validation": "closed i64 declarations; static transfer composition and counted-loop reentry",
            "target_state_visibility_and_clobber_law": "NOT_ESTABLISHED",
        }
    return report


def verify_scf_materialization(module, kernel):
    """Compare exact counted-plan replay."""
    report = verify_scf_commands(module)
    if report["command_ir_sha256"] != _digest(materialize_scf_commands(kernel)):
        raise ValueError("command SCF differs from replay of the emitted counted plan")
    return report


def describe_scf_commands(module, *, max_operations=65536, allow_persistent_state=False):
    """Inspect verified lexical calls, dependencies, and declared backing intervals.

    A static call in a loop can issue more than once. Each loop block argument or
    result is an SSA boundary for that event, not a single dynamic producer.
    """
    report = verify_scf_commands(
        module, max_operations=max_operations, allow_persistent_state=allow_persistent_state
    )
    ops = tuple(_entry(module).walk())
    numbers = {op: index for index, op in enumerate(ops)}

    def origin(value):
        owner = value.owner
        if isinstance(owner, Block):
            return {"loop": numbers[owner.parent_op()], "iter_arg": value.index - 1}
        return {"operation": numbers[owner], "result": value.index}

    commands = []
    for op in ops:
        if type(op) is not func.CallOp:
            continue
        call, _, events = _command(op, allow_persistent_state)
        commands.append({
            "operation": numbers[op],
            "instruction": call.instr,
            "engine": call.unit,
            "awaits": [{"event": name, "ssa": origin(event)}
                       for name, event in zip(call.awaits, events, strict=True)],
            "produces": call.produces,
            "intervals": [
                {"backing": stage.memory, "first": stage.row, "end": stage.row + stage.rows * stage.depth,
                 "access": "write" if stage.writes else "read", "bank": stage.bank}
                for stage in call.stages
            ],
        })
    return {**report, "commands": commands, "interval_scope": "declared backing coordinates, end exclusive"}


def verify_scf_completion(module, machine, *, max_operations=65536, allow_persistent_state=False):
    """Bind explicit SCF waits to a target's qualified completion instructions.

    Every possible origin of a carried event must satisfy the same wait. The
    check covers constant scopes and full completion. Dynamic scopes, partial
    drains and visibility across address spaces need a separate target proof.
    """
    report = verify_scf_commands(
        module, max_operations=max_operations, allow_persistent_state=allow_persistent_state
    )
    report["completion_binding"] = _completion_binding(
        _entry(module), machine, max_operations=max_operations, allow_persistent_state=allow_persistent_state,
    )
    return report


def _completion_binding(entry, machine, *, max_operations, allow_persistent_state=False):
    """Prove launch/wait pairs after checking the SCF structure and command lifetimes."""
    syncs = {sync.instr: sync for sync in machine.syncs}
    launches, sources, waits = {}, {}, []
    for op in entry.walk():
        if type(op) is scf.ForOp:
            if not op.iter_args:
                continue
            for local, initial, yielded, final in zip(op.body.block.args[1:], op.iter_args,
                                                      op.body.block.last_op.arguments, op.results, strict=True):
                sources[local] = (initial, yielded)
                sources[final] = (initial, yielded)
        elif type(op) is func.CallOp:
            call, operands, events = _command(op, allow_persistent_state)
            if call.instr in machine.forbidden:
                raise ValueError(f"{call.instr} is forbidden by {machine.forbidden[call.instr]}")
            if machine.decodes(call.instr) is False:
                raise ValueError(f"{call.instr} has no RTL decode")
            if call.unit is not None:
                machine.unit(call.unit)
            command = call.instr, {
                name: values[0].owner.value.value.data
                for name, tensor, values in operands
                if tensor is None and type(values[0].owner) is arith.ConstantOp
            }
            if call.produces:
                launches[op.results[0]] = command
            if events:
                waits.append((command, events))

    checked, work = [], 0
    for (instruction, fields), events in waits:
        wait = syncs.get(instruction)
        if wait is None:
            raise ValueError(f"{instruction}: wait has no qualified full completion")
        scope = wait.scope
        todo, seen = list(events), set()
        while todo:
            value = todo.pop()
            if value in seen:
                continue
            seen.add(value)
            work += 1
            if work > max_operations:
                raise ValueError("SCF target completion proof exceeds its explicit operation budget")
            if value in sources:
                todo.extend(sources[value])
                continue
            producer, produced_fields = launches[value]
            wait.require_completion(fields, producer, produced_fields)
            checked.append({
                "producer": producer, "wait": instruction,
                "scope": scope, "scope_value": fields.get(scope),
            })
    return {
        "machine_sha256": machine.digest(),
        "checked_launch_wait_pairs": checked,
        "visibility": "NOT_ESTABLISHED",
    }


def unroll_small_command_loops(
    module,
    *,
    max_extent=2,
    max_operations=65536,
    preserve_issue_groups=False,
    allow_persistent_state=False,
):
    """Apply xDSL's existing SCF unroller to bounded innermost command loops.

    Work on a clone; failures preserve the caller's original module. No command
    is synthesized or reordered within an iteration, and SSA event edges clone
    with their producers/consumers. This is a code size policy, not overlap proof.
    Explicit preservation leaves completion regions, their ancestors and their
    contents untouched while transforming independent loops. The default
    continues refusing already bound target regions.
    """
    from xdsl.pattern_rewriter import PatternRewriteWalker, RewritePattern, op_type_rewrite_pattern
    from xdsl.transforms.scf_for_loop_unroll import UnrollLoopPattern

    verify_scf_commands(module, max_operations=max_operations, allow_persistent_state=allow_persistent_state)
    if type(preserve_issue_groups) is not bool:
        raise ValueError("issue-group preservation must be an explicit Boolean")
    if not preserve_issue_groups and any(ISSUE_GROUP in op.attributes for op in module.walk()):
        raise ValueError("unroll before binding completion groups; do not erase target region hooks")
    if type(max_extent) is not int or not 1 <= max_extent <= 64:
        raise ValueError("unroll extent must be an explicit bounded policy")
    selected = set()
    estimate = sum(1 for _ in module.walk())
    for op in module.walk():
        if type(op) is scf.ForOp:
            if preserve_issue_groups:
                parent, protected = op, any(ISSUE_GROUP in child.attributes for child in op.walk())
                while parent is not None:
                    protected |= ISSUE_GROUP in parent.attributes
                    parent = parent.parent_op()
                if protected:
                    continue
            low, high, step = _bounds(op)
            extent = (high - low + step - 1) // step
            if extent <= max_extent and not any(type(inner) is scf.ForOp for inner in op.body.walk()):
                selected.add(op)
                estimate += extent * sum(1 for _ in op.body.walk())
    if estimate > max_operations:
        raise ValueError("unrolling would exceed the explicit operation budget")
    actual = module.clone()
    # Match only the original innermost loop paths, never newly exposed parents.
    original_paths = {i for i, op in enumerate(module.walk()) if op in selected}
    selected_clones = {op for i, op in enumerate(actual.walk()) if i in original_paths}
    original = UnrollLoopPattern()

    class BoundedUnroll(RewritePattern):
        @op_type_rewrite_pattern
        def match_and_rewrite(self, op: scf.ForOp, rewriter):
            low, high, step = _bounds(op)
            if op in selected_clones:
                original.match_and_rewrite(op, rewriter)

    PatternRewriteWalker(BoundedUnroll()).rewrite_module(actual)
    if CARRIED_EVENTS in actual.attributes:
        from merlin.compiler.target.common.loops.completion_events import rename_ssa_events

        rename_ssa_events(actual)
    verify_scf_commands(actual, max_operations=max_operations, allow_persistent_state=allow_persistent_state)
    return actual


def emit_scf_commands(
    module,
    builder,
    lower_call,
    *,
    tensors=None,
    await_events=None,
    enter_issue_group=None,
    exit_issue_group=None,
    allow_persistent_state=False,
):
    """Emit the actual transformed SCF program through integer/target callbacks.

    ``tensors`` binds every tensor argument name (``scf_command_tensors``) to
    the builder's base value for it. A pointer operand reaches lower_call as
    ``builder.pointer(base, byte_offset)``, the C emitter's
    ``(uint8_t *)base + offset``; an index operand as the builder's index.
    lower_call(instruction, operands, metadata) implements real target
    commands and returns a handle for an asynchronous launch. ``metadata.args``
    pairs each operand name with the tensor it addresses (``None`` for an
    index), so the target never infers a buffer from a value. await_events gets
    the actual SSA-produced handles before its consumer issues. It must implement
    real target completion; a callback name or this report supplies no proof.
    Selected issue-group hooks surround an actual counted loop, not its body:
    exit_issue_group must realize completion before any subsequent operation.
    """
    before = verify_scf_commands(module, allow_persistent_state=allow_persistent_state)
    entry = _entry(module)
    if any(ISSUE_GROUP in op.attributes for op in module.walk()) and not all(
        callable(callback) for callback in (enter_issue_group, exit_issue_group)
    ):
        raise ValueError("issue groups require actual target entry/completion hooks")
    if not callable(lower_call) or any(
        not callable(getattr(builder, n, None)) for n in ("op", "cmp", "select", "loop")
    ):
        raise ValueError("SCF emission needs the ordinary index builder and target callback")
    bases = _tensors(entry)
    if type(tensors) not in (dict, type(None)) or set(tensors or ()) != set(bases):
        raise ValueError("SCF emission needs one actual base for every tensor argument")
    if any(
        type(op) is func.CallOp and _command_data(op.attributes[SCHEMA])["pointers"] for op in module.walk()
    ) and not callable(getattr(builder, "pointer", None)):
        raise ValueError("pointer operands require the builder's actual base-plus-byte-offset lowering")
    if any(_event(v) for op in module.walk() for v in op.results) and not callable(await_events):
        raise ValueError("explicit events require an actual target completion callback")
    if any(type(op) is scf.ForOp and op.iter_args for op in module.walk()) and not callable(
        getattr(builder, "loop_carried", None)
    ):
        raise ValueError("loop-carried completion requires actual loop input/yield/result lowering")

    def emit(block, inherited):
        env = dict(inherited)
        for op in block.ops:
            if type(op) is arith.ConstantOp:
                env[op.result] = op.value.value.data
            elif type(op) in (arith.AddiOp, arith.MuliOp):
                env[op.result] = builder.op("add" if type(op) is arith.AddiOp else "mul", env[op.lhs], env[op.rhs])
            elif type(op) is arith.CmpiOp:
                env[op.result] = builder.cmp("eq", env[op.lhs], env[op.rhs])
            elif type(op) is arith.SelectOp:
                env[op.result] = builder.select(env[op.cond], env[op.lhs], env[op.rhs])
            elif type(op) is scf.ForOp:
                low, high, step = _bounds(op)
                grouped = ISSUE_GROUP in op.attributes
                if grouped:
                    enter_issue_group(op)
                if op.iter_args:

                    def iteration(index, carried):
                        if len(carried) != len(op.iter_args):
                            raise ValueError("actual builder changed completion input arity")
                        return emit(
                            op.body.block,
                            {
                                **env,
                                op.body.block.args[0]: index,
                                **dict(zip(op.body.block.args[1:], carried, strict=True)),
                            },
                        )

                    result = builder.loop_carried(low, high, step, tuple(env[v] for v in op.iter_args), iteration)
                    if not isinstance(result, (tuple, list)) or len(result) != len(op.results):
                        raise ValueError("actual builder changed completion result arity")
                    env.update(zip(op.results, result, strict=True))
                else:
                    builder.loop(
                        low, high, step, lambda index: emit(op.body.block, {**env, op.body.block.args[0]: index})
                    )
                if grouped:
                    exit_issue_group(op)
            elif type(op) is func.CallOp:
                metadata, operands, events = _command(op, allow_persistent_state)
                if metadata.awaits:
                    await_events(tuple(env[v] for v in events))
                result = lower_call(
                    metadata.instr,
                    {
                        name: env[values[0]] if tensor is None else builder.pointer(*(env[v] for v in values))
                        for name, tensor, values in operands
                    },
                    metadata,
                )
                if metadata.produces:
                    if result is None:
                        raise ValueError("asynchronous target launch did not return a completion handle")
                    env[op.results[0]] = result
            elif type(op) is scf.YieldOp:
                return tuple(env[v] for v in op.arguments)

    emit(entry.body.block, {base: tensors[name] for name, base in bases.items()})
    if verify_scf_commands(module, allow_persistent_state=allow_persistent_state) != before:
        raise ValueError("command-bearing IR changed during actual emission")
    return {**before, "scope": "actual transformed SCF/index emission; target qualification remains independent"}


def replay_scf_commands(module, *, max_operations=100_000):
    """Evaluate bounded, synchronous command SCF with buffer-relative pointers.

    This is the emitted operand stream, including completion calls. It uses no
    target encoder, tensor data, or generator intermediate. Issue groups and
    event-bearing programs require real target callbacks and are refused here.
    """
    if type(max_operations) is not int or max_operations < 1:
        raise ValueError("SCF replay requires a positive execution limit")
    remaining = max_operations
    rows = []

    class Replay:
        @staticmethod
        def op(kind, lhs, rhs):
            value = lhs + rhs if kind == "add" else lhs * rhs
            return (value + (1 << 63)) % (1 << 64) - (1 << 63)

        @staticmethod
        def cmp(kind, lhs, rhs):
            return lhs == rhs

        @staticmethod
        def select(condition, lhs, rhs):
            return lhs if condition else rhs

        @staticmethod
        def pointer(base, offset):
            return base, offset

        @staticmethod
        def loop(lower, upper, step, body):
            for index in range(lower, upper, step):
                spend()
                body(index)

    def spend():
        nonlocal remaining
        if remaining == 0:
            raise ValueError("SCF replay exceeds its execution limit")
        remaining -= 1

    def record(instruction, operands, metadata):
        spend()
        rows.append((instruction, operands))

    emit_scf_commands(module, Replay(), record, tensors={name: name for name in scf_command_tensors(module)})
    return rows


def group_scf_command_loops(
    module,
    select_loop,
    *,
    max_issues,
    contract_sha256,
    max_operations=65536,
    allow_persistent_state=False,
):
    """Strip-mine selected innermost command loops into bounded issue regions.

    This changes only control partitioning, never command order/operands. The
    caller's separate contract must admit issuing every region before a real
    completion hook. Queue entry issue/release is never treated as completion.
    Existing per-command completion remains the default in the target callback.
    This is not admission of arithmetic, aliasing, ownership or fence removal.
    """
    from xdsl.pattern_rewriter import PatternRewriteWalker, RewritePattern, op_type_rewrite_pattern

    before = verify_scf_commands(module, max_operations=max_operations, allow_persistent_state=allow_persistent_state)
    if (
        not callable(select_loop)
        or type(max_issues) is not int
        or not 2 <= max_issues <= 64
        or type(contract_sha256) is not str
        or len(contract_sha256) != 64
        or any(c not in "0123456789abcdef" for c in contract_sha256)
    ):
        raise ValueError("issue groups need a selected contract and bounded issue count")
    selected = set()
    for index, op in enumerate(module.walk()):
        if type(op) is scf.ForOp and select_loop(op):
            if (
                ISSUE_GROUP in op.attributes
                or any(type(inner) is scf.ForOp for inner in op.body.walk())
                or any(_event(v) for inner in op.body.walk() for v in (*inner.operands, *inner.results))
            ):
                raise ValueError("issue grouping needs an innermost event-free command loop")
            low, high, step = _bounds(op)
            if (high - low + step - 1) // step > 1:
                selected.add(index)
    if (
        verify_scf_commands(module, max_operations=max_operations, allow_persistent_state=allow_persistent_state)
        != before
    ):
        raise ValueError("loop selection changed the original command-bearing program")
    # A loop body is cloned at most twice (whole groups and a remainder).
    if 3 * sum(1 for _ in module.walk()) + 32 * len(selected) > max_operations:
        raise ValueError("issue grouping would exceed the explicit static operation budget")
    actual = module.clone()
    selected_clones = {op for i, op in enumerate(actual.walk()) if i in selected}
    marker = builtin.DictionaryAttr(
        {
            "max_issues": builtin.IntegerAttr(max_issues, builtin.i64),
            "contract_sha256": builtin.StringAttr(contract_sha256),
        }
    )

    class Group(RewritePattern):
        @op_type_rewrite_pattern
        def match_and_rewrite(self, op: scf.ForOp, rewriter):
            if op not in selected_clones:
                return
            low, high, step = _bounds(op)
            extent = (high - low + step - 1) // step
            if extent <= max_issues:
                op.attributes[ISSUE_GROUP] = marker
                return
            whole, tail = divmod(extent, max_issues)
            zero, count, one, chunk = (_constant(v) for v in (0, whole, 1, max_issues))
            outer = Block(arg_types=[builtin.i64])
            inner = Block(arg_types=[builtin.i64])
            multiply = arith.MuliOp(outer.args[0], chunk.result)
            add_index = arith.AddiOp(multiply.result, inner.args[0])
            stride, offset = _constant(step), _constant(low)
            scale = arith.MuliOp(add_index.result, stride.result)
            index = arith.AddiOp(scale.result, offset.result)
            inner.add_ops((multiply, add_index, stride, offset, scale, index))
            mapping = {op.body.block.args[0]: index.result}
            for original in op.body.block.ops:
                if type(original) is not scf.YieldOp:
                    inner.add_op(original.clone(mapping))
            inner.add_op(scf.YieldOp())
            grouped = scf.ForOp(zero.result, chunk.result, one.result, [], Region(inner))
            grouped.attributes[ISSUE_GROUP] = marker
            outer.add_ops((grouped, scf.YieldOp()))
            loop = scf.ForOp(zero.result, count.result, one.result, [], Region(outer))
            replacements = [zero, count, one, chunk, loop]
            if tail:
                start, end, increment = (_constant(v) for v in (low + whole * max_issues * step, high, step))
                remainder = Block(arg_types=[builtin.i64])
                mapping = {op.body.block.args[0]: remainder.args[0]}
                for original in op.body.block.ops:
                    if type(original) is not scf.YieldOp:
                        remainder.add_op(original.clone(mapping))
                remainder.add_op(scf.YieldOp())
                tail_loop = scf.ForOp(start.result, end.result, increment.result, [], Region(remainder))
                tail_loop.attributes[ISSUE_GROUP] = marker
                replacements.extend((start, end, increment, tail_loop))
            rewriter.replace_op(op, replacements)

    PatternRewriteWalker(Group(), apply_recursively=False).rewrite_module(actual)
    verify_scf_commands(actual, max_operations=max_operations, allow_persistent_state=allow_persistent_state)
    return actual
