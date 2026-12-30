"""Does a schedule with explicit waits compute its product on a unit that checks nothing?

Such a unit keeps weights and partial sums in numbered slots and starts every command when it is issued.
A command issued too early reads old data, and no hardware stops it. The replay follows two things:

* contents: which tile each register and slot holds, and which K steps each sum contains. K steps must be
  added in order, because each addition rounds;
* time: the cycle of every command, from the issue period and the ``wait`` commands alone. Each command
  must come late enough after the earlier ones that use the same register, slot or port.

Every time rule is a least distance, so extra instructions between these commands do no harm. Where the
tensors sit in local memory is not part of the schedule and is not checked.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from merlin.common.digest import canonical_sha256
from merlin.contracts.hardware.ports import RowPorts
from merlin.contracts.numerics.identity import contracts
from merlin.verification.schedule import ScheduleError

#: What each command takes; those of ``ON_UNIT`` also name the unit they run on.
OPERANDS = {"tile_load": {"register", "memory"}, "tile_store": {"register", "memory"}, "wait": {"cycles"},
            "weight_fill": {"register", "weight_slot"}, "readout": {"register", "accumulator"},
            "product": {"register", "weight_slot", "accumulator", "accumulate"}}
ON_UNIT = ("weight_fill", "product", "readout")


def _need(condition, message):
    if not condition:
        raise ScheduleError(message)


@dataclass(frozen=True)
class SlotMachine:
    """The facts a schedule with waits is judged against."""

    units: dict            # name -> its mapping, timing and storage
    issue_period: int
    register_file: str
    registers: dict
    register_bytes: int
    ports: RowPorts
    moves: dict            # tile_load, tile_store -> (cycles, waits for readers)

    @classmethod
    def of(cls, design):
        software, state = design.software, design.isa.get("state", {})
        timing, formats = software.get("timing"), design.numerics["formats"]
        _need(timing is not None, f"{design.name} needs waits but declares no timing")
        instructions = {row["id"]: row for row in design.isa["instructions"]}
        units, files = {}, set()
        arithmetic = contracts(design)
        for name, tracker in timing["mappings"].items():
            row = software["mappings"][name]
            if row["operation"] != "matmul" or row["operand_storage"] not in state or row["result_storage"] not in state:
                continue
            files.add(row["operand_storage"])
            stages = {stage["role"]: instructions[stage["instruction"]] for stage in row["stages"]}
            reduction = design.numerics["reductions"][row["reduction"]]
            destinations = [use for use in stages["readout"]["register_operands"]
                            if use["register_file"] == row["operand_storage"] and use["access"] == "write"]
            _need(len(destinations) == 1, f"{name} requires one register group for readout")
            units[name] = {
                "tile": row["tile"], "transposed": row["transpose_weights"], "weight_slots": row["weight_slots"],
                "accumulators": state[row["result_storage"]]["count"], "continues": "next_product" in stages,
                "result": destinations[0],
                "contract": arithmetic[name]["semantics_sha256"],
                "dtypes": tuple(formats[reduction[kind]]["name"].partition(".")[0] for kind in ("operand", "result")),
                "bytes": [formats[reduction[kind]]["bits"] // 8 for kind in ("operand", "result")], **tracker}
        _need(len(files) == 1, f"{design.name} has no register file that feeds a timed matrix unit")
        (register_file,), moves = files, {}
        for name, cycles in timing["transfers"].items():
            for use in instructions[name]["register_operands"]:
                if use["register_file"] == register_file:
                    kind = "tile_load" if use["access"] == "write" else "tile_store"
                    _need(kind not in moves, f"two instructions could be a {kind}")
                    moves[kind] = cycles, use["wait_for_readers"]
        bank = state[register_file]
        ports = RowPorts.read(design.isa, software["programming"])
        _need(ports.file == register_file, "register ports belong to another file")
        return cls(units, timing["issue_period"], register_file, bank,
                   bank["rows"] * bank["lanes"] * formats[bank["format"]]["bits"] // 8, ports, moves)

@dataclass
class _Tile:
    """A register or slot: what it holds, and until when it is being written and read."""

    holds: tuple | None = None
    written: int = 0
    read: int = 0


@dataclass
class _UnitState:
    weights: list
    sums: list
    port: dict = field(default_factory=lambda: {"fill": 0, "product": 0, "readout": 0})
    flying: list = field(default_factory=list)


class _SlotReplay:
    def __init__(self, machine, tensors, profile=None):
        self.profile = profile
        self.machine = machine
        _need(len(tensors) == 3 and len({t.name for t in tensors}) == 3, "expected three distinct matrix tensors")
        self.lhs, self.rhs, self.out = tensors
        self.registers = [_Tile() for _ in range(machine.registers["count"])]
        self.units = {name: _UnitState([_Tile() for _ in range(unit["weight_slots"])],
                                       [_Tile() for _ in range(unit["accumulators"])])
                      for name, unit in machine.units.items()}
        self.now = self.transfer = self.idle = self.commands = 0
        self.unit, self.stored = None, set()
        self.arithmetic: dict[tuple[int, int], str] = {}
        self.busy: dict[tuple[str, int], int] = {}

    # A product's tensors are stored tile by tile; every unit used must agree with that layout.
    def layout(self, name):
        if self.unit == name:
            return
        _need(name in self.machine.units, f"the design has no timed matrix unit {name}")
        unit = self.machine.units[name]
        m, n, k = unit["tile"]
        weights = (n, k) if unit["transposed"] else (k, n)
        shapes = [tensor.shape for tensor in (self.lhs, self.rhs, self.out)]
        _need(all(len(shape) == 4 for shape in shapes), "the tensors are not stored tile by tile")
        (tm, tk), (depth, tn) = shapes[0][:2], shapes[1][:2]
        _need(shapes == [(tm, tk, m, k), (tk, tn, *weights), (tm, tn, m, n)] and depth == tk
              and self.out.access == "write" and self.lhs.access == self.rhs.access == "read",
              "the tensors are not those of one matrix product")
        operand_type, result_type = unit["dtypes"]
        _need((self.lhs.dtype, self.rhs.dtype, self.out.dtype) == (operand_type, operand_type, result_type),
              f"{name} requires {operand_type} operands and a {result_type} result")
        sizes = [tensor.nbytes // (tensor.shape[0] * tensor.shape[1]) for tensor in (self.lhs, self.rhs, self.out)]
        operand, result = unit["bytes"]
        _need(sizes == [m * k * operand, k * n * operand, m * n * result], "the tensors have another number format")
        _need(sizes == [self.machine.register_bytes] * 2 + [unit["result"]["span"] * self.machine.register_bytes],
              "a tile does not fill whole registers")
        self.unit, self.depth = name, tk

    def after(self, ready, what):
        _need(self.now >= ready, f"issues at cycle {self.now}; {what} until cycle {ready}")

    def slot(self, tiles, index, what):
        _need(0 <= index < len(tiles), f"{what} {index} does not exist")
        return tiles[index]

    def step(self, name, arguments, unit):
        self.commands += 1
        _need(name in OPERANDS and arguments.keys() == OPERANDS[name] and (unit is not None) == (name in ON_UNIT),
              f"{name} is not a command of this unit")
        if name == "wait":
            _need(arguments["cycles"] >= 0, "waits a negative time")
            self.now += arguments["cycles"]
        else:
            if unit is not None:
                self.layout(unit)
                arguments |= {"unit": self.machine.units[unit], "state": self.units[unit]}
            getattr(self, name)(**arguments)
        self.now += self.machine.issue_period

    def finish(self):
        _need(self.unit is not None, "no product runs")
        parts = self.machine.units[self.unit]["result"]["span"]
        missing = self.out.shape[0] * self.out.shape[1] * parts - len(self.stored)
        _need(missing == 0, f"{missing} registers of the output are never stored")
        self.after(self.idle, "the last command still runs")
        # Commit to the exact numerical contract at each logical coordinate, independent of issue order.
        outputs = [[i, j, digest] for (i, j), digest in sorted(self.arithmetic.items())]
        return {"commands": self.commands, "cycles": self.now,
                "arithmetic": {"tiles": len(outputs), "contracts": sorted(set(self.arithmetic.values())),
                               "placement_sha256": canonical_sha256(outputs)}}

    def bank(self, register, access, offset, duration):
        index = register % self.machine.ports.banks
        key = access, index
        self.after(self.busy.get(key, 0) - offset, f"bank {index} {access} port is occupied")
        end = self.now + offset + duration
        self.busy[key] = end
        self.idle = max(self.idle, end)
        return end

    def move(self, kind, register, memory):
        cycles, waits = self.machine.moves[kind]
        tile, (base, offset) = self.slot(self.registers, register, "register"), memory
        tensor = next((t for t in (self.lhs, self.rhs, self.out) if t.name == base), None)
        _need(tensor is not None, f"unknown tensor {base}")
        size = self.machine.register_bytes
        _need(offset % size == 0 and 0 <= offset and offset + size <= tensor.nbytes, f"moves no whole tile of {base}")
        self.after(self.transfer, "another transfer runs")
        self.after(tile.written, f"register {register} is still being written")
        self.transfer = done = self.now + cycles
        self.idle = max(self.idle, done)
        if self.profile is not None:
            self.profile.record(tensor.name, "store" if tensor is self.out else "load", size)
        return tile, tensor, offset // size, done, waits

    def tile_load(self, register, memory):
        tile, tensor, index, done, waits = self.move("tile_load", register, memory)
        _need(tensor is not self.out, "loads the output")
        if waits:
            self.after(tile.read, f"register {register} is still being read")
        ready = self.bank(register, "write", self.machine.ports.load_write, self.machine.registers["rows"])
        tile.holds, tile.written = (tensor.name, *divmod(index, tensor.shape[1])), max(done, ready)

    def tile_store(self, register, memory):
        tile, tensor, index, done, _ = self.move("tile_store", register, memory)
        _need(tensor is self.out, "stores to an operand")
        ready = self.bank(register, "read", self.machine.ports.store_read, self.machine.registers["rows"])
        tile.read = max(tile.read, done, ready)
        _need(self.unit is not None, "stores before any product")
        parts = self.machine.units[self.unit]["result"]["span"]
        position, part = divmod(index, parts)
        coordinate = divmod(position, tensor.shape[1])
        _need(tile.holds is not None and tile.holds[:4] == ("sums", *coordinate, part),
              f"register {register} does not hold part {part} of output tile {divmod(position, tensor.shape[1])}")
        _need(index not in self.stored, "stores an output tile twice")
        digest = tile.holds[4]
        _need(self.arithmetic.setdefault(coordinate, digest) == digest,
              f"output tile {coordinate} combines different numerical contracts")
        self.stored.add(index)

    def weight_fill(self, register, weight_slot, unit, state):
        source, slot = self.slot(self.registers, register, "register"), self.slot(state.weights, weight_slot, "weight slot")
        self.after(source.written, f"register {register} is still being written")
        self.after(slot.read, f"weight slot {weight_slot} is still being read")
        self.after(slot.written, f"weight slot {weight_slot} is still loading")
        self.after(state.port["fill"], "another weight tile is loading")
        if unit["read_ports"] < 2:
            self.after(state.port["product"], "a product uses the only read port")
        _need(source.holds is not None and source.holds[0] == self.rhs.name, f"register {register} holds no weight tile")
        done = self.now + unit["rows"]
        self.bank(register, "read", self.machine.ports.operand_read, unit["rows"])
        slot.holds, slot.written, state.port["fill"] = source.holds, done, done
        source.read = max(source.read, done + 1)
        self.idle = max(self.idle, done + 1)

    def product(self, register, weight_slot, accumulator, accumulate, unit, state):
        source, slot = self.slot(self.registers, register, "register"), self.slot(state.weights, weight_slot, "weight slot")
        sums = self.slot(state.sums, accumulator, "accumulator")
        self.after(source.written, f"register {register} is still being written")
        if unit["serialize_weight_fill"]:
            self.after(slot.written, f"weight slot {weight_slot} is still loading")
        self.after(sums.written, f"the first row of accumulator {accumulator} is not there")
        self.after(state.port["product"], "another product is reading its rows")
        if unit["read_ports"] < 2:
            self.after(state.port["fill"], "a weight tile uses the only read port")
        state.flying = [end for end in state.flying if end > self.now]
        _need(len(state.flying) < unit["tracker_depth"], f"cycle {self.now} has {len(state.flying)} products in flight already")
        _need(source.holds is not None and source.holds[0] == self.lhs.name, f"register {register} holds no left tile")
        _need(slot.holds is not None, f"weight slot {weight_slot} is empty")
        (_, i, step), (_, weight_step, j) = source.holds, slot.holds
        _need(step == weight_step, f"multiplies K tile {step} of {self.lhs.name} with K tile {weight_step} of {self.rhs.name}")
        _need(accumulate in (0, 1), "accumulation is not decided")
        if accumulate:
            _need(unit["continues"], "the unit cannot add to a sum it holds")
            _need(sums.holds is not None and sums.holds[:2] == (i, j), f"accumulator {accumulator} holds another output")
        else:
            _need(sums.holds is None, f"overwrites accumulator {accumulator} before it is read out")
        held = sums.holds[2] if accumulate else 0
        _need(step == held, f"adds K tile {step} where K tile {held} is next")
        launched = self.now + unit["last_row_launch"] + 1
        self.bank(register, "read", self.machine.ports.operand_read, launched - self.now)
        if accumulate and self.machine.ports.shared_accumulator_read:
            self.after(sums.read, f"accumulator {accumulator} read port is occupied")
            sums.read = launched
        last = self.now + unit["last_result_cycles"]
        sums.holds = i, j, step + 1
        # One row of sums per cycle: the next user may follow a row behind. Slower rows need the whole tile.
        sums.written = self.now + unit["first_result_cycles"] if unit["row_ii"] == 1 else last + 1
        slot.read = max(slot.read, self.now + unit["weight_read_cycles"])
        source.read = max(source.read, launched + 1)
        state.port["product"] = launched
        state.flying.append(last)
        self.idle = max(self.idle, last + 1)

    def readout(self, register, accumulator, unit, state):
        sums = self.slot(state.sums, accumulator, "accumulator")
        self.after(sums.written, f"the first row of accumulator {accumulator} is not there")
        self.after(state.port["readout"], "another readout runs")
        _need(sums.holds is not None, f"accumulator {accumulator} is empty")
        i, j, steps = sums.holds
        _need(steps == self.depth, f"reads output tile {(i, j)} after {steps} of {self.depth} K tiles")
        done = self.now + unit["rows"]
        if self.machine.ports.shared_accumulator_read:
            self.after(sums.read, f"accumulator {accumulator} read port is occupied")
            sums.read = done
        for part in range(unit["result"]["span"]):
            index = register + part
            if self.machine.registers["wraps"]:
                index %= len(self.registers)
            tile = self.slot(self.registers, index, "register")
            self.after(max(tile.read, tile.written), f"register {index} is still in use")
            ready = self.bank(index, "write", self.machine.ports.result_write, unit["rows"])
            tile.holds, tile.written = ("sums", i, j, part, unit["contract"]), ready
        sums.holds, state.port["readout"] = None, done


def check(design, tensors, commands, *, profile=None) -> dict:
    """``commands`` are ``(call, its operands, the loop indices)``; returns how many there are and the cycles they take."""
    state = _SlotReplay(SlotMachine.of(design), tensors, profile)
    for call, operands, loops in commands:
        try:
            _need(not call.awaits and call.produces is None, "uses events")
            state.step(call.instr, {k: (v.tensor, v.offset) if hasattr(v, "tensor") else v for k, v in operands.items()}, call.unit)
        except ScheduleError as error:
            raise ScheduleError(f"{call.instr} in iteration {[*loops.values()]}: {error}") from None
    return state.finish()
