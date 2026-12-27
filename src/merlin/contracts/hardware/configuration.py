"""Author hardware dimensions once and derive the constants used by ISA and RTL checks."""

from __future__ import annotations

from dataclasses import dataclass

from ..views import Configuration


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

    @classmethod
    def from_lanes(cls, size: int, banks: int, lanes: int, bits: int, *, rtl: str) -> BankedMemory:
        """Dense rows of equal-width elements, including packed sub-byte formats."""
        if not all(type(n) is int and n > 0 for n in (lanes, bits)) or lanes * bits % 8:
            raise ValueError("a positive number of lanes must fill whole bytes")
        return cls(size, banks, lanes * bits // 8, rtl)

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


@dataclass(frozen=True)
class Domain:
    """The role and discrete choices of a configuration parameter."""

    role: str
    values: tuple = ()

    def __post_init__(self):
        if self.role not in ("architectural", "microarchitectural", "derived"):
            raise ValueError(f"unknown parameter role {self.role}")
        if self.role == "derived" and self.values:
            raise ValueError("derived parameters cannot declare independent choices")


def configuration_record(target: str, *, parameters: dict, domains: dict, unresolved: tuple[str, ...], memories: dict | None = None, queues: dict | None = None,
                         dma: DMA | None = None, export_parameters: dict | None = None, **constants: object) -> Configuration:
    """Expand architectural choices and derived bank geometry into a data-only snapshot."""
    if dma is not None:
        constants.update(
            dma_max_bytes=dma.max_bytes,
            dma_address_bits=dma.address_bits,
            dma_beat_bytes=dma.beat_bytes,
            dma_aligned_to=dma.aligned_to,
        )
    parameters = dict(parameters)
    choices = {}
    for name, domain in domains.items():
        if not isinstance(domain, Domain):
            domain = Domain("architectural", domain)
        if name not in parameters or domain.values and parameters[name] not in domain.values:
            raise ValueError(f"{name} must select a declared parameter value")
        choices[name] = dict(role=domain.role, values=list(domain.values))
    for name, memory in (memories or {}).items():
        parameters[name + "_banks"] = memory.banks
        parameters[name + "_bank_rows"] = memory.bank_rows
        choices[name + "_bank_rows"] = dict(role="derived", values=[])
        constants[name + "_bytes"] = memory.size
        constants[name + "_rows"] = memory.rows
        constants[name + "_address_bits"] = (memory.rows - 1).bit_length()
    for name, queue in (queues or {}).items():
        constants[name + "_queue_depth"] = queue.depth
        constants[name + "_reservation_entries"] = queue.reservations
    exported = parameters if export_parameters is None else {k: parameters[k] for k in export_parameters}
    return dict(
        schema="merlin.design.config",
        target=target,
        parameters=parameters,
        constants={k.upper(): v for k, v in (constants | exported).items()},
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
    register_arrays: tuple[str, ...] = ()
    packed_inputs: tuple[str, ...] = ()
    env_target: str | None = None

    def record(self):
        data = dict(name=self.name, top=self.top, commands=list(self.commands))
        if self.controller is not None:
            data["controller_stream"] = self.controller.record()
        if self.register_arrays:
            data["register_arrays"] = list(self.register_arrays)
        if self.packed_inputs:
            data["packed_inputs"] = list(self.packed_inputs)
        if self.env_target is not None:
            data["env_target"] = self.env_target
        return data
