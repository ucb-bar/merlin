"""Author hardware dimensions once and derive the constants used by ISA and RTL checks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BankedMemory:
    size: int
    banks: int
    row_bytes: int
    rtl: str

    def __post_init__(self):
        if not all(type(v) is int and v > 0 for v in (self.size, self.banks, self.row_bytes)):
            raise ValueError("memory dimensions must be positive integers")
        if self.size % (self.banks * self.row_bytes):
            raise ValueError("each local memory bank must contain whole rows")

    @property
    def rows(self):
        return self.size // self.row_bytes

    @property
    def bank_rows(self):
        return self.rows // self.banks


@dataclass(frozen=True)
class Queue:
    depth: int
    reservations: int

    def __post_init__(self):
        if not all(type(v) is int and v > 0 for v in (self.depth, self.reservations)):
            raise ValueError("queue depth and reservation count must be positive integers")


@dataclass(frozen=True)
class DMA:
    max_bytes: int
    address_bits: int
    beat_bytes: int
    aligned_to: int

    def __post_init__(self):
        sizes = (self.max_bytes, self.address_bits, self.beat_bytes, self.aligned_to)
        if not all(type(n) is int and n > 0 for n in sizes):
            raise ValueError("DMA dimensions must be positive integers")


def configuration_record(target, *, parameters, domains, memories, queues, unresolved, dma=None, **constants):
    """Expand architectural choices and derived bank geometry into a data-only snapshot."""
    if dma is not None:
        constants.update(
            dma_max_bytes=dma.max_bytes,
            dma_address_bits=dma.address_bits,
            dma_beat_bytes=dma.beat_bytes,
            dma_aligned_to=dma.aligned_to,
        )
    parameters = dict(parameters)
    choices = {name: dict(role="architectural", values=list(values)) for name, values in domains.items()}
    for name, memory in memories.items():
        parameters[name + "_banks"] = memory.banks
        parameters[name + "_bank_rows"] = memory.bank_rows
        choices[name + "_bank_rows"] = dict(role="derived", values=[])
        constants[name + "_bytes"] = memory.size
        constants[name + "_rows"] = memory.rows
        constants[name + "_address_bits"] = (memory.rows - 1).bit_length()
    for name, queue in queues.items():
        constants[name + "_queue_depth"] = queue.depth
        constants[name + "_reservation_entries"] = queue.reservations
    return dict(
        schema="merlin.design.config",
        target=target,
        parameters=parameters,
        constants={k.upper(): v for k, v in (constants | parameters).items()},
        domains=choices,
        unresolved=list(unresolved),
    )


@dataclass(frozen=True)
class ControllerStream:
    modules: tuple[str, ...]
    selector: tuple[str, int, int]
    payload: tuple[tuple[str, str], ...]
    completions: tuple[tuple[str, str], ...] = ()
    clock: str = "clock"
    reset: str = "reset"
    busy: str = "io_busy"
    input: str = "io_in"
    output: str = "io_out"

    def record(self):
        if not self.modules or len(self.selector) != 3:
            raise ValueError("a controller stream requires modules and a selector field")
        port, offset, width = self.selector
        if not port or type(offset) is not int or type(width) is not int or offset < 0 or width <= 0:
            raise ValueError("expected selector port, bit offset and positive width")
        for pairs in (self.payload, self.completions):
            if len(dict(pairs)) != len(pairs) or not all(k and v for k, v in pairs):
                raise ValueError("expected unique controller ports and nonempty signals")
        return dict(
            modules=list(self.modules),
            selector=list(self.selector),
            payload=dict(self.payload),
            completions=dict(self.completions),
            clock=self.clock,
            reset=self.reset,
            busy=self.busy,
            input=self.input,
            output=self.output,
        )


@dataclass(frozen=True)
class RTL:
    name: str
    top: str
    commands: tuple[str, ...]
    controller: ControllerStream | None = None

    def record(self):
        data = dict(name=self.name, top=self.top, commands=list(self.commands))
        if self.controller is not None:
            data["controller_stream"] = self.controller.record()
        return data
