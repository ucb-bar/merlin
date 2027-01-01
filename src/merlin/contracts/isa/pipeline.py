"""In-order packet queues with explicit token edges and strided tile transfers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import prod
from typing import TYPE_CHECKING, Literal

from ..hardware.channels import Channel, ChannelTrace, Handshake
from ..views import Record
from .fields import OperandField

if TYPE_CHECKING:
    from ..model import Design


@dataclass(frozen=True)
class TileDMA:
    """Addresses and strides count whole local rows. Padding fills rows with zero."""

    local: str
    external: str
    columns: str
    rows: str
    stride: str
    byteorder: Literal["big", "little"]
    padding: tuple[str, str, str, str]  # top, bottom, left, right


@dataclass(frozen=True)
class Route:
    instruction: str
    engine: str
    action: Literal["read", "write", "execute", "complete"]
    storage: str | None = None
    select: tuple[str, int] | None = None
    layout: Literal["rectangle", "padded", "linear"] = "rectangle"


@dataclass(frozen=True)
class Queue:
    """Which queue accepts a packet, independently of the operation it performs."""

    name: str

    def read(self, packet: str, storage: str, *, select: tuple[str, int] | None = None,
             layout: Literal["rectangle", "padded", "linear"] = "rectangle") -> Route:
        return Route(packet, self.name, "read", storage, select, layout)

    def write(self, packet: str, storage: str, *, select: tuple[str, int] | None = None) -> Route:
        return Route(packet, self.name, "write", storage, select)

    def execute(self, packet: str) -> Route:
        return Route(packet, self.name, "execute")

    def complete(self, packet: str) -> Route:
        return Route(packet, self.name, "complete")


@dataclass(frozen=True)
class Pipeline:
    """A linear network. Each engine waits on and signals its two immediate neighbors."""

    engines: tuple[str, ...]
    waits: tuple[str, str]
    signals: tuple[str, str]
    dma: TileDMA
    routes: tuple[Route, ...]
    token_depth: int
    queue_depth: int

    def __post_init__(self) -> None:
        if type(self.token_depth) is not int or self.token_depth < 1:
            raise ValueError("expected positive token FIFO depth")
        if type(self.queue_depth) is not int or self.queue_depth < 1:
            raise ValueError("expected positive command FIFO depth")

    def record(self) -> Record:
        return {"engines": list(self.engines), "waits": list(self.waits), "signals": list(self.signals),
                "token_depth": self.token_depth, "queue_depth": self.queue_depth,
                "dma": {**asdict(self.dma), "padding": list(self.dma.padding)},
                "routes": [{**asdict(r), "select": list(r.select) if r.select else None} for r in self.routes]}

    @classmethod
    def read(cls, design: Design) -> Pipeline:
        try:
            row = design.software["programming"]["packet_pipeline"]
            dma = TileDMA(**{**row["dma"], "padding": tuple(row["dma"]["padding"])})
            routes = tuple(Route(**{**r, "select": tuple(r["select"]) if r["select"] is not None else None})
                           for r in row["routes"])
            result = cls(tuple(row["engines"]), tuple(row["waits"]), tuple(row["signals"]), dma, routes,
                         row.get("token_depth"), row.get("queue_depth"))
            result.validate(design)
        except (TypeError, KeyError, AttributeError) as error:
            raise ValueError("invalid packet pipeline") from error
        if result.record() != row:
            raise ValueError("unexpected packet pipeline fields")
        return result

    def validate(self, design: Design) -> None:
        modes = {m["id"]: m for m in design.isa["instructions"]}
        flags = (*self.waits, *self.signals)
        dma = self.dma
        geometry = (dma.local, dma.external, dma.columns, dma.rows, dma.stride, *dma.padding)
        if (len(self.engines) < 2 or len(set(self.engines)) != len(self.engines)
                or any(not name.isidentifier() for name in self.engines)
                or len(self.waits) != 2 or len(self.signals) != 2 or len(set(flags)) != 4
                or dma.byteorder not in ("little", "big") or len(dma.padding) != 4
                or len({*geometry, *flags}) != len(geometry) + len(flags)
                or sum(r.action == "complete" for r in self.routes) != 1):
            raise ValueError("invalid pipeline stages, controls or completion")
        seen: dict[str, set[tuple[str, int] | None]] = {}
        owners: dict[str, tuple[str, str]] = {}
        for r in self.routes:
            mode = modes.get(r.instruction)
            if not mode or r.engine not in self.engines or mode.get("byteorder") not in ("little", "big"):
                raise ValueError("unknown packet or engine")
            if mode.get("availability", "available") != "available":
                raise ValueError(f"{r.instruction}: unavailable packet route")
            operands = {f["name"]: OperandField(**f) for f in mode["operands"]}
            widths = {key: field.width for key, field in operands.items()}
            if any(widths.get(flag) != 1 for flag in flags):
                raise ValueError("expected one-bit packet handshake fields")
            previous = seen.setdefault(r.instruction, set())
            if r.select is not None:
                field, value = r.select
                if (field in flags or field not in widths or type(value) is not int
                        or not operands[field].accepts(value, xlen=mode["width"])):
                    raise ValueError("invalid packet selector")
            if r.select in previous or any(not s or not r.select or s[0] != r.select[0] for s in previous):
                raise ValueError("ambiguous packet routing")
            previous.add(r.select)
            if r.action in ("read", "write"):
                if not r.storage or r.storage not in design.software["memories"] or not set(geometry) <= widths.keys():
                    raise ValueError("unknown transfer storage or geometry")
                if owners.setdefault(r.storage, (r.engine, r.action)) != (r.engine, r.action):
                    raise ValueError("external image requires a single owner and direction")
                if r.layout not in ("rectangle", "linear", "padded") or r.action == "write" and r.layout == "padded":
                    raise ValueError("unsupported transfer layout")
            elif r.action not in ("execute", "complete") or r.storage is not None or r.layout != "rectangle":
                raise ValueError("invalid packet action")

        self._validate_programs(design)

    def _validate_programs(self, design: Design) -> None:
        """Join execute routes, selectors, dataflow engines and physical row types."""
        from ..kernels import kernels, validate_kernels

        validate_kernels(design)

        engines = design.software.get("dataflow", {}).get("engines", {})
        memories = design.software["memories"]
        load = {r.storage for r in self.routes if r.action == "read"}
        store = {r.storage for r in self.routes if r.action == "write"}
        execute = {r for r in self.routes if r.action == "execute"}
        covered = set()
        paths: list[tuple[set[str], set[str]]] = []

        def check_row(name: str, elements: int, bits: int | None = None) -> int:
            memory = memories[name]
            row = memory["address_unit"]["bytes"]
            width = design.numerics["formats"][memory["format"]]["bits"] * elements
            if (memory["row_elements"] != elements or row * 8 != width or memory["bytes"] % row
                    or bits is not None and width != bits):
                raise ValueError(f"{name}: transfer row and equation port geometry disagree")
            return int(memory["bytes"] // row)

        for kernel in kernels(design):
            program, rule = kernel.program, kernel.writeback
            if not program or not rule:
                continue
            routes = [r for r in execute if r.instruction == kernel.instruction
                      and (r.select is None or r.select == program.select)]
            if len(routes) != 1:
                raise ValueError(f"{kernel.name}: expected a unique execute route for its selector")
            route, = routes
            if kernel.name not in engines.get(route.engine, ()):
                raise ValueError(f"{kernel.name}: packet route and dataflow engine disagree")
            covered.add(route)
            if program.memory not in load or program.table.byteorder != self.dma.byteorder:
                raise ValueError(f"{kernel.name}: missing or incompatible address table transfer")
            check_row(program.memory, 1, program.table.width)
            for port, tensor in zip(kernel.inputs, kernel.equation.inputs, strict=True):
                check_row(port, prod(tensor.shape))
            elements = prod(kernel.equation.output.tensor.shape)
            count = check_row(rule.readout, elements, elements * rule.bits)
            state = memories[kernel.output]
            if count != state["bytes"] // state["address_unit"]["bytes"]:
                raise ValueError(f"{kernel.name}: state and readout address domains disagree")
            paths.append((set(kernel.inputs), {kernel.output, rule.readout}))
        if execute != covered:
            raise ValueError("execute route has no matching address program")

        # Intermediate results may reach another engine without a round trip.
        # Every update needs a possible seed and a path to an observable write.
        reachable = {name for name in load if name}
        observed = {name for name in store if name}
        changed = True
        while changed:
            before = len(reachable), len(observed)
            for inputs, outputs in paths:
                if inputs <= reachable:
                    reachable.update(outputs)
                if outputs & observed:
                    observed.update(inputs)
            changed = before != (len(reachable), len(observed))
        for inputs, outputs in paths:
            if inputs - reachable or not outputs & observed:
                raise ValueError(f"missing packet transfer path from {sorted(inputs)} to {sorted(outputs)}")

    def channels(self) -> tuple[Channel, ...]:
        return tuple(Channel(source, target, self.token_depth)
                     for left, right in zip(self.engines, self.engines[1:], strict=False)
                     for source, target in ((left, right), (right, left)))

    def trace(self) -> ChannelTrace:
        return ChannelTrace(*self.channels(), single_issue=True)

    def route(self, name: str, fields: dict[str, int]) -> tuple[Route, Handshake]:
        matches = [r for r in self.routes if r.instruction == name
                   and (not r.select or fields[r.select[0]] == r.select[1])]
        if len(matches) != 1:
            raise ValueError("unmodeled or ambiguous packet route")
        route, = matches
        stage = self.engines.index(route.engine)

        def neighbors(flags: tuple[str, str]) -> tuple[str, ...]:
            selected = [stage + delta for delta, flag in zip((-1, 1), flags, strict=True) if fields[flag]]
            if any(i < 0 or i >= len(self.engines) for i in selected):
                raise ValueError("dependency outside pipeline")
            return tuple(self.engines[i] for i in selected)

        return route, Handshake(route.engine, neighbors(self.waits), neighbors(self.signals))
