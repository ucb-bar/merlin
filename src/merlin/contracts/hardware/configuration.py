"""Author hardware dimensions once and derive the constants used by ISA and RTL checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from json import dumps

from ..views import Configuration, requirements
from .storage import BankedMemory as BankedMemory  # noqa: PLC0414 - public re-export


@dataclass(frozen=True)
class Dimensions:
    """Base for profiles where every parameter counts physical units."""

    def __post_init__(self) -> None:
        for field in fields(self):
            size = getattr(self, field.name)
            if type(size) is not int or size <= 0:
                raise ValueError(f"{field.name} must be a positive integer")

    def configuration(self, target: str, *, xlen: int, unresolved: tuple[str, ...]) -> Configuration:
        """Use all declared dimensions as the hardware parameters of a single build."""
        return configuration_record(target, parameters=asdict(self), xlen=xlen, unresolved=unresolved)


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


def _key(value: object) -> str:
    # Match the snapshot's JSON types. In particular, True is not one lane.
    return dumps(value, sort_keys=True, allow_nan=False)


def check_selection(name: str, selected: object, role: str, options: object) -> None:
    if not isinstance(options, (list, tuple)):
        raise ValueError(f"{name}: expected a sequence of parameter choices")
    if role == "derived" and options:
        raise ValueError(f"{name}: derived parameters cannot declare independent choices")
    keys = {_key(value) for value in options}
    if len(keys) != len(options):
        raise ValueError(f"{name}: duplicate parameter choices")
    if options and _key(selected) not in keys:
        raise ValueError(f"{name}: selected configuration is outside its declared domain")


def _merge(fields: dict, extra: dict) -> None:
    for key, value in extra.items():
        if key in fields and _key(value) != _key(fields[key]):
            raise ValueError(f"{key}: conflicting configuration values")
        fields[key] = value


def check_constants(parameters: dict, constants: dict) -> None:
    """Names become uppercase hardware constants, so check every collision before exporting."""
    for group in (parameters, constants):
        if any(not isinstance(name, str) or not name for name in group):
            raise ValueError("expected named configuration fields")
        if len({name.upper() for name in group}) != len(group):
            raise ValueError("configuration names collide after uppercasing")
    exported = {name.upper(): value for name, value in constants.items()}
    _merge(exported, {name.upper(): value for name, value in parameters.items()})


def configuration_record(target: str, *, parameters: dict, unresolved: tuple[str, ...],
                         domains: dict | None = None, memories: dict | None = None, queues: dict | None = None,
                         dma: DMA | None = None, export_parameters: dict | None = None, **constants: object) -> Configuration:
    """Expand architectural choices and derived bank geometry into a data-only snapshot."""
    if dma is not None:
        _merge(constants, {
            "dma_max_bytes": dma.max_bytes,
            "dma_address_bits": dma.address_bits,
            "dma_beat_bytes": dma.beat_bytes,
            "dma_aligned_to": dma.aligned_to,
        })
    parameters = dict(parameters)
    choices = {}
    for name, domain in (domains or {}).items():
        if not isinstance(domain, Domain):
            domain = Domain("architectural", domain)
        if name not in parameters:
            raise ValueError(f"{name} must select a declared parameter value")
        check_selection(name, parameters[name], domain.role, domain.values)
        choices[name] = dict(role=domain.role, values=list(domain.values))
    for name, memory in (memories or {}).items():
        _merge(parameters, {name + "_banks": memory.banks, name + "_bank_rows": memory.bank_rows})
        _merge(choices, {name + "_bank_rows": {"role": "derived", "values": []}})
        _merge(constants, {
            name + "_bytes": memory.size,
            name + "_rows": memory.rows,
            name + "_address_bits": (memory.rows - 1).bit_length(),
        })
    for name, queue in (queues or {}).items():
        _merge(constants, {
            name + "_queue_depth": queue.depth,
            name + "_reservation_entries": queue.reservations,
        })
    check_constants(parameters, constants)
    if export_parameters is not None and set(export_parameters) - parameters.keys():
        raise ValueError("cannot export an unknown configuration parameter")
    exported = parameters if export_parameters is None else {k: parameters[k] for k in export_parameters}
    return dict(
        schema="merlin.design.config",
        target=target,
        parameters=parameters,
        constants={k.upper(): v for k, v in (constants | exported).items()},
        domains=choices,
        unresolved=requirements(unresolved),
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
