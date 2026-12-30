"""Schedule matrix products on a unit that keeps weights and partial sums in numbered slots.

``plan`` writes one product as commands on whole tiles and ``rotate_slots`` reorders them. No step names
a target: tile, slot counts, registers and wait times all come from the design.

    tile_load(register, memory)                                local memory -> register
    weight_fill(register, weight_slot)                         register -> weight slot
    product(register, weight_slot, accumulator, accumulate)    sums = register x weights (+ sums)
    readout(register, accumulator)                             sums -> one or more registers
    tile_store(register, memory)                               register -> local memory
    wait(cycles)                                               issue nothing for that long

Such a unit does not check for hazards: a command issued too early reads old data. :class:`Clock` finds
the earliest safe cycle of each command, and the waits follow from the order. A pass therefore only
picks an order. Merlin checks the printed waits with other code (:mod:`merlin.verification.slots`).

Tensors are stored tile by tile, ``[tiles, tiles, rows, columns]``, in the layout the unit reads.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product as every

from merlin.compiler.schedule.commands.ir import (
    DTYPE_BYTES, Call, CommandSchedule, Const, Ptr, TensorArg, concretize, instances,
)
from merlin.compiler.target.common.loops.scf_commands import map_schedules
from merlin.contracts.hardware.ports import RowPorts

#: The most commands one routine may hold; its commands are written out, not looped.
COMMAND_LIMIT = 100_000


class SlotsRefused(ValueError):
    """The design leaves open something the schedule needs, or cannot hold it."""


@dataclass(frozen=True)
class Unit:
    """One matrix unit whose weights and sums sit in slots, and its cycle counts."""

    mapping: str
    tile: tuple[int, int, int]  # m, k, n
    transposed: bool            # weight tiles are stored [n, k]
    weight_slots: int
    accumulators: int
    registers: int
    register_bytes: int
    result_registers: int       # registers one readout fills
    dtypes: tuple[str, str]     # operands, sums
    load_cycles: int
    store_cycles: int
    load_waits_for_readers: bool
    issue_period: int
    timing: dict
    ports: RowPorts


def _known(design, mapping):
    row = design.software.get("mappings", {}).get(mapping)
    if row is None or row["operation"] != "matmul":
        raise SlotsRefused(f"{design.name} has no matrix mapping {mapping}")
    if row["weight_slots"] is None:
        raise SlotsRefused(f"mappings.{mapping}.weight_slots is unknown")
    return row


def resolve(design, mapping: str) -> Unit:
    """The facts of ``mapping``, or why its products cannot be scheduled in slots."""
    row, state = _known(design, mapping), design.isa.get("state", {})
    timing = design.software.get("timing", {})
    if mapping not in timing.get("mappings", {}):
        raise SlotsRefused(f"timing.mappings.{mapping} is unknown")
    if row["operand_storage"] not in state or row["result_storage"] not in state:
        raise SlotsRefused(f"{mapping} does not keep its tiles in registers and slots")
    registers, instructions = state[row["operand_storage"]], {i["id"]: i for i in design.isa["instructions"]}
    stages = {stage["role"]: instructions[stage["instruction"]] for stage in row["stages"]}
    if missing := {"load_weights", "first_product", "next_product", "readout"} - stages.keys():
        raise SlotsRefused(f"{mapping} has no {sorted(missing)[0]} stage")

    def operand(instruction, access):
        found = [o for o in instruction["register_operands"]
                 if o["register_file"] == row["operand_storage"] and o["access"] == access]
        return found[0] if len(found) == 1 else None

    moves = {access: [i for i in timing["transfers"] if operand(instructions[i], access)] for access in ("read", "write")}
    if [len(names) for names in moves.values()] != [1, 1]:
        raise SlotsRefused(f"no single timed transfer fills and empties {row['operand_storage']}")
    (store,), (load,) = moves["read"], moves["write"]
    m, n, k = row["tile"]
    formats = design.numerics["formats"]
    reduction = design.numerics["reductions"][row["reduction"]]
    dtypes = tuple(formats[reduction[name]]["name"].split(".")[0] for name in ("operand", "result"))
    register_bytes = registers["rows"] * registers["lanes"] * formats[registers["format"]]["bits"] // 8
    span = operand(stages["readout"], "write")["span"]
    if any(dtype not in DTYPE_BYTES for dtype in dtypes):
        raise SlotsRefused(f"schedules cannot store {dtypes}")
    if {m * k * DTYPE_BYTES[dtypes[0]], k * n * DTYPE_BYTES[dtypes[0]]} != {register_bytes} or (
            m * n * DTYPE_BYTES[dtypes[1]] != span * register_bytes):
        raise SlotsRefused(f"a tile of {mapping} does not fill whole registers")
    ports = RowPorts.read(design.isa, design.software["programming"])
    if ports.file != row["operand_storage"] or span > ports.banks:
        raise SlotsRefused(f"not enough independent register banks for {mapping}")
    return Unit(mapping, (m, k, n), row["transpose_weights"], row["weight_slots"], state[row["result_storage"]]["count"],
                registers["count"], register_bytes, span, dtypes, timing["transfers"][load], timing["transfers"][store],
                operand(instructions[load], "write")["wait_for_readers"], timing["issue_period"],
                timing["mappings"][mapping], ports)


# ---- when a command may issue ----------------------------------------------------------------------


class Clock:
    """The first cycle each command may issue, given what was issued before it.

    Every rule is a least distance from an earlier command, so issuing later is always safe.
    """

    def __init__(self, unit: Unit):
        self.unit, self.idle = unit, 0
        self.ready: dict[tuple, int] = {}  # resource -> first cycle it can be used again
        self.live: list[int] = []          # when each product in flight finishes

    def effects(self, call: Call):
        """The resources ``call`` waits for, those it holds and for how long, and when it is finished."""
        unit, timing, args = self.unit, self.unit.timing, dict(call.args)
        rows, register = timing["rows"], args.get("register")
        shared = timing["read_ports"] < 2  # one port feeds both the weights and the product
        if call.instr == "tile_load":
            done = unit.load_cycles
            waits = [("transfer",), ("written", register)] + [("read", register)] * unit.load_waits_for_readers
            holds = {("transfer",): done, ("written", register): max(done, unit.ports.load_write + rows)}
        elif call.instr == "tile_store":
            done = unit.store_cycles
            waits, holds = [("transfer",), ("written", register)], {("transfer",): done, ("read", register): max(done, unit.ports.store_read + rows)}
        elif call.instr == "weight_fill":
            port, slot, done = ("product",) if shared else ("fill",), args["weight_slot"], rows + 1
            waits = [port, ("written", register), ("refill", slot)]
            # A streaming consumer can follow the first row while the fill port stays busy.
            first = rows if timing["serialize_weight_fill"] else 1
            holds = {port: rows, ("read", register): done, ("weights", slot): first}
        elif call.instr == "product":
            slot, sums, launched = args["weight_slot"], args["accumulator"], timing["last_row_launch"] + 1
            done = timing["last_result_cycles"] + 1
            # Sums leave one row per cycle, so the next user may follow one row behind.
            first = timing["first_result_cycles"] if timing["row_ii"] == 1 else done
            waits = [("product",), ("written", register), ("weights", slot), ("sums", sums)]
            holds = {("product",): launched, ("read", register): launched + 1,
                     ("refill", slot): timing["weight_read_cycles"], ("sums", sums): first}
            if args["accumulate"] and unit.ports.shared_accumulator_read:
                waits.append(("acc_read", sums))
                holds["acc_read", sums] = launched
        elif call.instr == "readout":
            done = rows + unit.ports.result_write
            targets = [(register + part) % unit.registers for part in range(unit.result_registers)]
            waits = [("readout",), ("sums", args["accumulator"]),
                     *((kind, target) for target in targets for kind in ("written", "read"))]
            holds = {("readout",): rows, **{("written", target): done for target in targets}}
            if unit.ports.shared_accumulator_read:
                key = ("acc_read", args["accumulator"])
                waits.append(key)
                holds[key] = rows
        else:
            raise SlotsRefused(f"{call.instr} is not a command on tiles")
        return waits, holds, done

    def banks(self, call: Call):
        """Reserve the stream on its physical port from the first through the last row."""
        unit, ports = self.unit, self.unit.ports
        reg = dict(call.args)["register"]
        start = {"tile_load": ports.load_write, "tile_store": ports.store_read,
                 "weight_fill": ports.operand_read, "product": ports.operand_read,
                 "readout": ports.result_write}[call.instr]
        access = "bank_write" if call.instr in ("tile_load", "readout") else "bank_read"
        span = unit.result_registers if call.instr == "readout" else 1
        duration = unit.timing["last_row_launch"] + 1 if call.instr == "product" else unit.timing["rows"]
        for part in range(span):
            yield (access, (reg + part) % ports.banks), start, duration

    def earliest(self, call: Call) -> int:
        at, depth = max(self.ready.get(name, 0) for name in self.effects(call)[0]), self.unit.timing["tracker_depth"]
        for port, offset, _ in self.banks(call):
            at = max(at, self.ready.get(port, 0) - offset)
        if call.instr == "product" and len(self.live) >= depth:
            at = max(at, sorted(self.live)[-depth])
        return at

    def issue(self, call: Call, at: int) -> None:
        _, holds, done = self.effects(call)
        for port, offset, duration in self.banks(call):
            holds[port] = offset + duration
            done = max(done, offset + duration)
        for name, cycles in holds.items():
            self.ready[name] = max(self.ready.get(name, 0), at + cycles)
        if call.instr == "product":
            self.live = [end for end in self.live if end > at] + [at + self.unit.timing["last_result_cycles"]]
        self.idle = max(self.idle, at + done)


def timed(calls, unit: Unit) -> tuple[tuple[Call, ...], int]:
    """``calls`` with the waits they need, and the cycle at which everything has finished."""
    clock, result, now = Clock(unit), [], 0

    def wait_until(cycle):
        nonlocal now
        if cycle > now:  # a wait takes one issue period itself
            stall = max(0, cycle - now - unit.issue_period)
            result.append(_call("wait", {"cycles": stall}, unit))
            now += unit.issue_period + stall

    for call in calls:
        wait_until(clock.earliest(call))
        clock.issue(call, now)
        result.append(_call(call.instr, dict(call.args), unit))
        now += unit.issue_period
    wait_until(clock.idle)
    return tuple(result), now


def _call(name, args, unit):
    on_unit = name in ("weight_fill", "product", "readout")
    return Call(name, tuple((key, Const(value) if type(value) is int else value) for key, value in args.items()),
                unit.mapping if on_unit else None)


# ---- the plan --------------------------------------------------------------------------------------


def plan(shape: tuple[int, int, int], design, mapping: str, *, name: str = "product") -> CommandSchedule:
    """``[m, k] x [k, n]`` one tile at a time, through one weight slot and one accumulator.

    K steps stay in order, because the rounding of each partial sum depends on it.
    """
    unit = resolve(design, mapping)
    if any(size < 1 or size % tile for size, tile in zip(shape, unit.tile, strict=True)):
        raise SlotsRefused(f"{shape} is not a whole number of {unit.tile} tiles; pad it first")
    (tm, tk, tn), (m, k, n) = unit.tile, (size // tile for size, tile in zip(shape, unit.tile, strict=True))
    if m * n * (5 * k + 1 + unit.result_registers) > COMMAND_LIMIT:
        raise SlotsRefused(f"{shape} needs more than {COMMAND_LIMIT} commands")
    weights = (tn, tk) if unit.transposed else (tk, tn)
    operand, result = unit.dtypes
    tensors = (TensorArg("lhs", (m, k, tm, tk), operand, "read"), TensorArg("rhs", (k, n, *weights), operand, "read"),
               TensorArg("out", (m, n, tm, tn), result, "write"))
    size, calls = unit.register_bytes, []
    for j, i in every(range(n), range(m)):
        for step in range(k):
            calls += [Call("tile_load", (("register", 0), ("memory", Ptr("lhs", Const((i * k + step) * size))))),
                      Call("tile_load", (("register", 1), ("memory", Ptr("rhs", Const((step * n + j) * size))))),
                      Call("weight_fill", (("register", 1), ("weight_slot", 0))),
                      Call("product", (("register", 0), ("weight_slot", 0), ("accumulator", 0), ("accumulate", int(step > 0))))]
        calls.append(Call("readout", (("register", 2), ("accumulator", 0))))
        calls += [Call("tile_store", (("register", 2 + part), ("memory", Ptr(
            "out", Const(((i * n + j) * unit.result_registers + part) * size))))) for part in range(unit.result_registers)]
    return CommandSchedule(name, tensors, timed(calls, unit)[0])


# ---- the pass --------------------------------------------------------------------------------------


def rotate_slots(text: str, design) -> str:
    """Use every weight slot and accumulator in turn, so one tile loads while another computes.

    With two weight slots, tile 1 fills slot 1 during product 0:

        fill 0 | product 0 | fill 0 | product 1          one slot: a fill waits for the last product
        fill 0 | product 0 | product 1 | product 2       two slots
                 fill 1      fill 0      fill 1

    How far ahead to load, and whether to read a sum before or after the next product, depends on the
    unit's cycle counts. So the pass times every order the slots allow and keeps the shortest.
    """
    return map_schedules(text, lambda schedule: _rotate(schedule, design))


def _rotate(schedule, design):
    units = {call.unit for call, _ in instances(schedule) if call.unit}
    if not units:  # these commands name no slots
        rows = {name: _known(design, name) for name, row in design.software.get("mappings", {}).items()
                if row["operation"] == "matmul"}
        if any(row["weight_slots"] > 1 for row in rows.values()):
            raise SlotsRefused("the schedule does not name the weight slots it uses")
        return schedule
    if len(units) != 1:
        raise SlotsRefused(f"the schedule mixes the units {sorted(units)}")
    unit = resolve(design, units.pop())
    calls = [Call(call.instr, tuple(_concrete(call, at))) for call, at in instances(schedule) if call.instr != "wait"]
    stages = _stages(calls, unit)
    if stages is None:
        return schedule
    best, shortest = None, _length(schedule, unit)
    slots, sums = range(unit.weight_slots), range(unit.accumulators)
    for ahead, late, lead, stores_first in every(slots, sums, range(unit.weight_slots + 1), (False, True)):
        renamed = _renamed(_ordered(stages, ahead, late, lead, stores_first), unit)
        if renamed is None:
            continue
        body, cycles = timed(renamed, unit)
        if cycles < shortest:
            best, shortest = body, cycles
    return schedule if best is None else replace(schedule, body=best)


def _concrete(call, at):
    for name, value in concretize(call, at).items():
        yield name, Ptr(value.tensor, Const(value.offset)) if hasattr(value, "tensor") else value


def cycles(schedule: CommandSchedule, design) -> int:
    """How long one schedule takes as written, until its last result is stored."""
    unit, = {call.unit for call, _ in instances(schedule) if call.unit}
    return _length(schedule, resolve(design, unit))


def _length(schedule, unit):
    clock, now = Clock(unit), 0
    for call, at in instances(schedule):
        args = dict(_concrete(call, at))
        if call.instr == "wait":
            now += unit.issue_period + args["cycles"]
            continue
        concrete = Call(call.instr, tuple(args.items()))
        if (first := clock.earliest(concrete)) > now:
            raise SlotsRefused(f"{call.instr} issues at cycle {now}, before cycle {first}")
        clock.issue(concrete, now)
        now += unit.issue_period
    return max(now, clock.idle)


@dataclass(frozen=True)
class _Stage:
    """One product with the loads it needs first and the stores its sums need afterwards."""

    loads: tuple[Call, ...]
    fills: tuple[Call, ...]
    product: Call
    stores: tuple[Call, ...]


def _stages(calls, unit):
    """``calls`` with every value named by the command that made it, split at the products.

    None when a stage reads a value in a way the pass does not follow.
    """
    registers, weights, sums, serial = {}, {}, {}, 0
    stages, loads, fills = [], {}, {}
    for call in calls:
        args = dict(call.args)
        if call.instr == "tile_load":
            registers[args["register"]] = args["register"] = serial
            loads[serial] = replace(call, args=tuple(args.items()))
        elif call.instr == "weight_fill":
            args["register"] = registers.get(args["register"])
            weights[args["weight_slot"]] = args["weight_slot"] = serial
            fills[serial] = replace(call, args=tuple(args.items()))
        elif call.instr == "product":
            args["register"], args["weight_slot"] = registers.get(args["register"]), weights.get(args["weight_slot"])
            if not args["accumulate"]:
                sums[args["accumulator"]] = serial
            args["accumulator"] = sums.get(args["accumulator"])
            # A prefetched operand belongs to its first consumer, even across other products.
            fill = fills.pop(args["weight_slot"], None)
            inputs = {args["register"]}
            if fill:
                inputs.add(dict(fill.args)["register"])
            needed = tuple(loads.pop(i) for i in sorted(inputs & loads.keys()))
            stages.append(_Stage(needed, (fill,) if fill else (), replace(call, args=tuple(args.items())), ()))
        elif call.instr in ("readout", "tile_store"):
            if not stages:
                return None
            if call.instr == "readout":
                args["accumulator"] = sums.get(args["accumulator"])
                if args["accumulator"] != dict(stages[-1].product.args)["accumulator"]:
                    return None  # an earlier sum, so the order was already changed
                first, args["register"] = args["register"], serial
                registers |= {(first + part) % unit.registers: (serial, part) for part in range(unit.result_registers)}
            else:
                args["register"] = registers.get(args["register"])
            stages[-1] = replace(stages[-1], stores=(*stages[-1].stores, replace(call, args=tuple(args.items()))))
        else:
            return None
        if None in args.values():
            return None
        serial += 1
    return None if loads or fills else stages


def _ordered(stages, ahead, late, lead, stores_first):
    """Fill weights ``ahead`` products early and store sums ``late`` products afterwards.

    The tile loads into registers go ``lead`` products further ahead than the fills.
    """
    keyed = []
    for i, stage in enumerate(stages):  # (the product it follows, place after it, stage, place in the stage)
        keyed += [((i, 0, i, 0), (stage.product,)), ((i + late, 1 if stores_first else 3, i, 0), stage.stores),
                  ((i - 1 - ahead - lead, 2, i, 0), stage.loads), ((i - 1 - ahead, 2, i, 1), stage.fills)]
    return [call for _, calls in sorted(keyed, key=lambda row: row[0]) for call in calls]


def _renamed(order, unit):
    """Give each value the next free register or slot in turn, or None when they run out."""
    last = {}
    for index, call in enumerate(order):
        for name, value in dict(call.args).items():
            if name in ("register", "weight_slot", "accumulator"):
                last[name, value[0] if type(value) is tuple else value] = index
    pools = {"register": unit.registers, "weight_slot": unit.weight_slots, "accumulator": unit.accumulators}
    used, turn, given = {name: {} for name in pools}, dict.fromkeys(pools, 0), {}
    result = []
    for index, call in enumerate(order):
        args = dict(call.args)
        for name in pools.keys() & args.keys():
            value, part = args[name] if type(args[name]) is tuple else (args[name], 0)
            if (name, value) not in given:
                width = unit.result_registers if name == "register" and call.instr == "readout" else 1
                for shift in range(pools[name]):
                    wanted = [(turn[name] + shift + p) % pools[name] for p in range(width)]
                    if all(used[name].get(w, -1) < index for w in wanted):
                        break
                else:
                    return None
                given[name, value], turn[name] = wanted[0], wanted[-1] + 1
                used[name] |= dict.fromkeys(wanted, last[name, value])
            args[name] = (given[name, value] + part) % pools[name]
        result.append(replace(call, args=tuple(args.items())))
    return result
