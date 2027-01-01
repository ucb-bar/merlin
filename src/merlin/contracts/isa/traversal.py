"""Bind logical projections to square tiles and physical DMA ports."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from ..formulas import Formula, all_of, ceil_div, minimum, negate
from ..iteration import Domain, Operand
from ..views import Record
from .effects import hardware_loop, tiled_rows
from .equations import Address, Bytes, LoopInputs, Scalar
from .launch_rows import RowUse
from .visits import VisitAxis

if TYPE_CHECKING:
    from .rocc import InstructionCatalog

Update = tuple[Formula, Scalar]  # A setting the launch replaces, and when it does.


@dataclass(frozen=True)
class TileGrid:
    domain: Domain[Formula]
    padding: tuple[Formula, ...]
    tile: Formula
    offset_limit: Scalar

    def __post_init__(self) -> None:
        if len(self.padding) != len(self.domain.extents):
            raise ValueError("expected one tail per loop")
        if not all(isinstance(n, Formula) for n in (*self.domain.extents, *self.padding, self.tile)):
            raise TypeError("tile grid requires symbolic extents, padding and tile size")

    def optional(self, operand: Operand, name: str, base: Formula, *, skip: Formula, stride: Formula,
                 pitch: Bytes, element: Bytes) -> TilePort:
        """A zero pointer or an explicit skip disables this port."""
        return self.port(operand, name, Address(base), stride=stride, pitch=pitch, element=element,
                         when=all_of(base != 0, negate(skip)))

    def port(self, operand: Operand, name: str, base: Address, *, stride: Formula, pitch: Bytes,
             element: Bytes, when: Formula, transpose: Formula | None = None, trim: bool = True,
             requires: Formula | None = None) -> TilePort:
        """Stride counts elements between rows of the outer layout. Pitch is local to a burst."""
        loops = self.domain.indexing.loops
        axes = self.domain.indexing.axes(operand)
        if len(axes) != 2:
            raise ValueError("a tiled port needs exactly two projected axes")
        row, col = (loops.index(axis) for axis in axes)
        return TilePort(self, (row, col), name, base, stride, pitch, element, when, transpose, trim, requires)


@dataclass(frozen=True)
class TilePort:
    grid: TileGrid
    axes: tuple[int, int]
    name: str
    base: Address
    stride: Formula
    pitch: Bytes
    element: Bytes
    when: Formula
    transpose: Formula | None
    trim: bool
    requires: Formula | None

    def __post_init__(self) -> None:
        if not isinstance(self.base, Address) or not isinstance(self.pitch, Bytes) or not isinstance(self.element, Bytes):
            raise TypeError("a port needs an address, byte pitch and element size")
        if not self.name or not isinstance(self.stride, Formula) or not isinstance(self.when, Formula):
            raise TypeError("expected a named port with symbolic stride and enable")
        if type(self.trim) is not bool or any(
            f is not None and not isinstance(f, Formula) for f in (self.transpose, self.requires)
        ):
            raise TypeError("expected a static trim choice and symbolic conditions")
        if type(self.element.value) is int and self.element.value == 0:
            raise ValueError("zero element size")

    def burst(self, limit: Scalar) -> Formula:
        if type(limit) is int and limit <= 0:
            raise ValueError("burst limit must be positive")
        rows, cols = (self.grid.domain.extents[i] for i in self.axes)
        t = self.transpose
        width = cols if t is None else t * rows + (1 - t) * cols
        return minimum(width, limit)

    def requests(self, burst: Scalar = 1) -> Formula:
        """One request per row group and contiguous burst, in the domain's axis order."""
        if type(burst) is int and burst <= 0:
            raise ValueError("burst size must be positive")
        row, col = self.axes

        def count(enabled: Formula, inner: int) -> Formula:
            for axis in sorted(self.axes):
                size = self.grid.domain.extents[axis]
                enabled = enabled * (ceil_div(size, burst) if axis == inner else size)
            return enabled

        t = self.transpose
        if t is None:
            return count(self.when, col)
        return self.when * (count(t, row) + count(1 - t, col))

    def regions(self, burst: Scalar = 1, *, spacing: Formula | None = None) -> Iterator[Record]:
        if type(burst) is int and burst <= 0:
            raise ValueError("burst size must be positive")
        address = self.base.value
        pitch = self.pitch.value
        if isinstance(address, int):
            address = Formula.constant(address)
        if isinstance(pitch, int):
            pitch = Formula.constant(pitch)
        grid, t = self.grid, self.transpose
        for swapped in ((False,) if t is None else (False, True)):
            row, col = self.axes[::-1] if swapped else self.axes
            yield from tiled_rows(
                self.name + (" transposed" if swapped else ""), address,
                groups=grid.domain.extents[row], columns=grid.domain.extents[col], tile=grid.tile,
                row_stride=pitch, group_stride=self.stride, element_bytes=self.element.value,
                row_tail=grid.padding[row] if self.trim else None, column_tail=grid.padding[col],
                burst_tiles=burst, offset_limit=grid.offset_limit,
                when=self.when if t is None else all_of(self.when, t if swapped else negate(t)),
                requires=self.requires, spacing=spacing,
            )


@dataclass(frozen=True)
class ProductStages:
    """Setup per product, first use per resident group and subsequent reuses."""

    setup: str
    first: str
    reuse: str
    resident_operand: Operand | None = None

    def __post_init__(self) -> None:
        if len(set(self.order)) != 3 or not all(name.isidentifier() for name in self.order):
            raise ValueError("expected distinct setup, first-use and reuse commands")

    @classmethod
    def bind(cls, isa: InstructionCatalog, setup: str, first: str, reuse: str) -> ProductStages:
        """Resolve the three ISA mnemonics to the names used by the controller."""
        try:
            setup, first, reuse = isa.issued(setup, first, reuse)
        except KeyError as error:
            raise ValueError(f"unknown product instruction {error.args[0]}") from error
        return cls(setup, first, reuse)

    @classmethod
    def resident(cls, isa: InstructionCatalog, setup: str | None = None) -> ProductStages:
        """Find the successor that fills a resident tile and the one that reads it.

        Without a setup command, take the only instruction that latches a successor.
        """
        if setup is None:
            latches = [op.name for op in isa.instructions if any(form.then for form in op.available.values())]
            if len(latches) != 1:
                raise ValueError(f"expected one instruction that latches a product, found {latches}")
            setup, = latches
        config = isa[setup].active_form
        if any(case.writes for case in config.cases):
            raise ValueError(f"{setup}: expected a product configuration")
        successors = config.then
        if len(successors) != 2 or len(set(successors)) != 2:
            raise ValueError(f"{setup}: expected two product successors")
        fills: dict[str, str] = {}
        reads: dict[str, set[str]] = {}
        order: dict[str, list[str]] = {}
        for name in successors:
            for case in isa[name].active_form.cases:
                inputs = case.result.tiles
                paths = [x.through for x in inputs if x.through]
                if paths:
                    if len(paths) != 1 or fills.setdefault(name, paths[0]) != paths[0]:
                        raise ValueError(f"{name}: ambiguous resident tile update")
                else:
                    stores = {x.memory for x in inputs}
                    order[name] = [x.memory for x in inputs]
                    reads[name] = reads.get(name, stores) & stores
        if len(fills) != 1 or len(reads) != 1 or fills.keys() == reads.keys():
            raise ValueError(f"{setup}: expected a unique fill and reuse pair")
        (first, tile), = fills.items()
        reuse, = reads
        if tile not in reads[reuse]:
            raise ValueError(f"{reuse}: product does not read the resident tile {tile}")
        operand: Operand = "rhs" if order[reuse].index(tile) else "lhs"
        return replace(cls.bind(isa, setup, first, reuse), resident_operand=operand)

    @property
    def order(self) -> tuple[str, str, str]:
        return self.setup, self.first, self.reuse

    def counted(self, total: Formula, groups: Formula) -> dict[str, Scalar]:
        return {self.setup: total, self.first: groups, self.reuse: total - groups}

    def uniform(self, groups: Formula, visits: Formula) -> dict[str, Scalar]:
        return {self.setup: groups * visits, self.first: groups, self.reuse: groups * (visits - 1)}

    def stationary(self, domain: Domain[Formula], operand: Operand,
                   *, enabled: Formula | None = None) -> dict[str, Scalar]:
        if self.resident_operand not in (None, operand):
            raise ValueError(f"the array keeps {self.resident_operand}, the loop says {operand}")
        visits = domain.reuse(operand)
        if enabled is None:
            return self.uniform(domain.volume(operand), visits)
        return {self.setup: domain.volume(operand, scale=enabled * visits),
                self.first: domain.volume(operand, scale=enabled),
                self.reuse: domain.volume(operand, scale=enabled * (visits - 1))}


@dataclass(frozen=True, kw_only=True)
class Launch:
    """One sequencer with explicit guards, ordered equations and both memory directions."""

    source: str
    inputs: LoopInputs
    counts: dict[str, Scalar] | tuple[VisitAxis, ...]
    when: Formula
    overwrites: tuple[Update, ...]
    reads: Record
    writes: Record
    constants: Record = field(default_factory=dict)
    equations: tuple[Record, ...] = ()
    local_rows: tuple[RowUse, ...] = ()
    product_when: Formula | None = None

    def expansion(self, rule: Record, stages: ProductStages) -> Record:
        if rule.get("kind") != "launch":
            raise ValueError("expected a launch protocol")
        visits: Record = {}
        order = []
        if isinstance(self.counts, tuple):
            if not self.counts:
                raise ValueError("a periodic product requires a visit axis")
            products = groups = Formula.constant(1)
            for i, axis in enumerate(self.counts):
                names = [f"visit_{i}_{j}" for j in range(1 + len(axis.pattern))]
                visits.update(zip(names, (axis.extent, *axis.pattern), strict=True))
                order.append(names)
                extent, *pattern = map(Formula.symbol, names)
                bound = VisitAxis(extent, tuple(pattern))
                products *= bound.total()
                groups *= bound.total(active_only=True)
            counts = stages.counted(products, groups)
        else:
            counts = self.counts

        values: Record = {}
        for group in (self.constants, self.inputs.values, *self.equations, visits):
            if repeated := values.keys() & group.keys():
                raise ValueError(f"controller equations redefine {sorted(repeated)}")
            values.update(group)
        expansion = hardware_loop(
            source=self.source, slots=rule["slots"], product_order=list(stages.order),
            configured_by=rule["configured_by"], resets=rule["resets"] or None,
            shape=list(self.inputs.shape), addresses=list(self.inputs.addresses) or None,
            strides=list(self.inputs.strides) or None, values=values, unrolls_when=self.when, unrolls_to=counts,
            overwrites=self.invalidated(),
        )
        if order:
            expansion["visit_axes"] = order
        if self.product_when is not None:
            expansion["product_when"] = str(self.product_when)
        if self.local_rows:
            expansion["local_rows"] = [use.record() for use in self.local_rows]
        return expansion

    def invalidated(self) -> dict[str, str]:
        """Settings that must be refreshed after the launch."""
        rules: dict[str, str] = {}
        for path, condition in self.overwrites:
            key = str(path)
            if key in rules or not all(part.isidentifier() for part in key.split(".")):
                raise ValueError(f"invalid or repeated setting {key}")
            if not isinstance(condition, Formula) and not (type(condition) is int and condition in (0, 1)):
                raise TypeError("expected an invalidation predicate")
            rules[key] = str(condition)
        return rules


@dataclass(frozen=True)
class Launches:
    """Join every sequencer to one expansion from the same ISA."""

    loops: dict[str, Launch]
    expansions: dict[str, Record]

    @classmethod
    def bind(cls, controllers: dict[str, Record], stages: ProductStages,
             **loops: Launch) -> Launches:
        launches = {key: rule for key, rule in controllers.items() if rule["kind"] == "launch"}
        if launches.keys() != loops.keys():
            raise ValueError("expected one expansion per product sequencer")
        return cls(loops, {key: loop.expansion(launches[key], stages) for key, loop in loops.items()})

    def reads(self, **commands: Record) -> Record:
        return self._combine(commands, {key: loop.reads for key, loop in self.loops.items()})

    def writes(self, **commands: Record) -> Record:
        return self._combine(commands, {key: loop.writes for key, loop in self.loops.items()})

    @staticmethod
    def _combine(commands: Record, loops: Record) -> Record:
        if repeated := commands.keys() & loops.keys():
            raise ValueError(f"duplicate memory effects for {sorted(repeated)}")
        return commands | loops


@dataclass(frozen=True)
class Bursts:
    """Bind tile ports to their commands once, then derive counts and exact footprints together."""

    ports: dict[str, tuple[TilePort, Scalar]]

    def __post_init__(self) -> None:
        if not self.ports:
            raise ValueError("expected a nonempty burst group")
        names: set[str] = set()
        grid = next(iter(self.ports.values()))[0].grid
        for command, (port, limit) in self.ports.items():
            if port.grid is not grid or not command.isidentifier() or not port.name.isidentifier() or port.name in names:
                raise ValueError("expected distinct named ports of one tile grid")
            if type(limit) is int and limit < 1:
                raise ValueError("expected a positive burst size")
            names.add(port.name)

    @property
    def equations(self) -> Record:
        return {p.name + "_blocks": p.burst(limit) for p, limit in self.ports.values()}

    @property
    def counts(self) -> Record:
        return {cmd: p.requests(Formula.symbol(p.name + "_blocks")) for cmd, (p, _) in self.ports.items()}

    def regions(self) -> Iterator[Record]:
        for port, _ in self.ports.values():
            yield from port.regions(Formula.symbol(port.name + "_blocks"))
