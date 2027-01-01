"""Per-core compiler inputs. A matching component suggests source to inspect, never a certified binary."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from math import prod
from types import EllipsisType

from merlin.common.digest import canonical_sha256

from ..indexed import Equation
from ..isa.collective import LocalBarrier
from ..isa.lane_memory import LaneFence, LaneTransfer
from ..isa.policy import form_restrictions
from ..isa.tile_words import overlapping
from ..kernels import identity, kernels
from ..model import Design
from ..numerics.identity import contracts
from ..views import Record, requirements
from .divergence import Warp
from .families import Family, describe, read_family
from .lanes import ScalableVector, VectorMode
from .systems import Backend, BlockCallback, Fabric, compiler_plan
from .tiles import OuterAccumulator, TileGeometry


@dataclass(frozen=True)
class VectorSlice:
    """Exact active shape of an indexed register equation on one engine."""

    engine: str
    mapping: str
    instruction: str
    element_bits: int
    length: int

    def requirement(self, modes: Mapping[str, VectorMode]) -> str | None:
        mode = modes.get(self.engine)
        if mode is None or mode.active is None:
            return "select a vector mode and active length"
        if (mode.element_bits, mode.active) != (self.element_bits, self.length):
            return (f"requires {self.length} active {self.element_bits}-bit elements, "
                    f"selected {mode.active} active {mode.element_bits}-bit elements")
        return None


@dataclass(frozen=True)
class Component:
    """Bind a reusable design or a provisional interface to one physical instance."""

    role: str
    commands: tuple[str, ...]
    equations: tuple[Equation, ...]
    parameters: tuple[tuple[str, int], ...] = ()
    requires: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()
    families: tuple[tuple[str, Family], ...] = ()
    modes: tuple[tuple[str, VectorMode], ...] = ()
    callback: BlockCallback | None = None
    slices: tuple[VectorSlice, ...] = ()
    tile: TileGeometry | None = None
    transfers: tuple[tuple[str, LaneTransfer], ...] = ()
    fences: tuple[tuple[str, LaneFence], ...] = ()
    barriers: tuple[tuple[str, LocalBarrier], ...] = ()
    _snapshot: str | None = None
    _mappings: tuple[tuple[str, str], ...] = ()
    _words: tuple[tuple[int, int], ...] = ()

    @property
    def bound(self) -> bool:
        return self._snapshot is not None

    def implements(self, design: Design) -> bool:
        """Compare implementation identity before applying any instance-specific modes."""
        return self._snapshot is not None and canonical_sha256(design.implementation()) == self._snapshot

    @classmethod
    def bind(cls, role: str, design: Design, *, parameters: tuple[tuple[str, int], ...] = (),
             requires: tuple[str, ...] = (), modes: Mapping[str, VectorMode] | None = None,
             callback: BlockCallback | None = None) -> Component:
        design.validate()
        implementation = design.implementation()
        blocked = dict(form_restrictions(design, exclude_hw_ctrl=False))
        available = [m for m in design.isa["instructions"] if m["id"] not in blocked]
        flow = design.software.get("dataflow", {})
        families = {k: read_family(v) for k, v in flow.get("families", {}).items()}
        slices = tuple(
            VectorSlice(engine, kernel.name, kernel.instruction,
                        design.numerics["formats"][kernel.equation.output.tensor.dtype]["bits"],
                        prod(kernel.equation.output.tensor.shape))
            for kernel in kernels(design) if kernel.registers
            for engine, mappings in flow.get("engines", {}).items()
            if kernel.name in mappings and isinstance(families.get(engine), ScalableVector)
        )
        return cls(
            role=role, commands=tuple(row["id"] for row in design.isa["instructions"]),
            equations=(), parameters=parameters, requires=requires,
            unresolved=tuple(gap for view in implementation.values() for gap in view["unresolved"]),
            families=tuple(families.items()), slices=slices,
            transfers=tuple((m["id"], LaneTransfer.read(m["lane_transfer"])) for m in available if "lane_transfer" in m),
            fences=tuple((m["id"], LaneFence.read(m)) for m in available if "lane_fence" in m),
            barriers=tuple((m["id"], LocalBarrier.read(m)) for m in available if "local_barrier" in m),
            modes=tuple((modes or {}).items()), callback=callback, _snapshot=canonical_sha256(implementation),
            _mappings=tuple((k, v["semantics_sha256"]) for k, v in contracts(design).items()),
            _words=tuple((m["mask"], m["match"]) for m in design.isa["instructions"] if m["width"] == 32),
        )

    @classmethod
    def outer(cls, role: str, vector: Component, unit: OuterAccumulator, *, engine: str | None = None,
              unresolved: tuple[str, ...]) -> Component:
        """Project a register-fed matrix unit onto one selected vector engine."""
        modes = dict(vector.modes)
        if engine is None and len(modes) == 1:
            engine = next(iter(modes))
        if engine is None or engine not in modes:
            raise ValueError("select the vector engine supplying the matrix operands")
        tile = unit.bind(vector.role, engine, modes[engine])
        return cls(role, unit.commands, (tile.projection(),), requires=(vector.role,), unresolved=unresolved, tile=tile)

    def __post_init__(self) -> None:
        if not self.role.isidentifier() or not self.commands or not all(self.commands):
            raise ValueError("expected a named component with command names")
        endpoints = [name for name, _ in (*self.transfers, *self.fences, *self.barriers)]
        if endpoints and (not self.bound or len(set(endpoints)) != len(endpoints)
                          or not set(endpoints) <= set(self.commands)):
            raise ValueError("memory endpoints require distinct bound instructions")
        if not self._snapshot and not self.unresolved:
            raise ValueError("a provisional interface must identify missing evidence")
        if self.tile and (self.commands != self.tile.unit.commands or self.requires != (self.tile.role,)
                          or self.equations != (self.tile.projection(),) or self.parameters or self._snapshot):
            raise ValueError("tile component must derive its contract from the register interface")
        for keys in (self.commands, self.requires, tuple(k for k, _ in self.parameters)):
            if len(keys) != len(set(keys)):
                raise ValueError("duplicate component declaration")
        families = dict(self.families)
        if len(families) != len(self.families) or len(dict(self.modes)) != len(self.modes):
            raise ValueError("duplicate engine family or selected mode")
        if self.callback is not None:
            engine = families.get(self.callback.engine)
            if not isinstance(engine, Warp) or engine.block is None:
                raise ValueError("block callback needs a warp engine with launch limits")
            if engine.threads(engine.block.max_warps).bit_length() > self.callback.index_bits:
                raise ValueError("callback index cannot represent the block size")
        for name, mode in self.modes:
            if not isinstance(mode, VectorMode) or families.get(name) != mode.engine:
                raise ValueError(f"{name}: mode requires a matching scalable vector engine")
        if families and any(isinstance(f, ScalableVector) for f in families.values()):
            reserved = {"active", "register_bits", "element_bits", "group", "dlen", "interleaved_banks"}
            if reserved.intersection(dict(self.parameters)):
                raise ValueError("declare vector geometry with vector_mode")
        if any(not k.isidentifier() or type(v) is not int for k, v in self.parameters):
            raise ValueError("expected named integer parameters")

    def vector_mode(
        self, engine: str | None = None, *, register_bits: int | None = None, element_bits: int | None = None,
        active: int | None = None, group: int | Fraction | None = None, dlen: int | None | EllipsisType = ...,
        interleaved_banks: int | None | EllipsisType = ...,
    ) -> Component:
        """Inherit omitted dimensions from the selected engine. Explicit dlen=None leaves its datapath open."""
        vectors = {k: f for k, f in self.families if isinstance(f, ScalableVector)}
        if engine is None:
            if len(vectors) != 1:
                raise ValueError("expected one unambiguous scalable vector engine")
            engine, = vectors
        if engine not in vectors:
            raise ValueError(f"{engine}: expected a scalable vector engine")
        modes = dict(self.modes)
        prior = modes.get(engine)
        if dlen is ...:
            dlen = prior.dlen if prior else None
        if interleaved_banks is ...:
            interleaved_banks = prior.interleaved_banks if prior and dlen is not None else None
        if prior:
            register_bits = prior.register_bits if register_bits is None else register_bits
            element_bits = prior.element_bits if element_bits is None else element_bits
            active = prior.active if active is None else active
            group = prior.group if group is None else group
        if register_bits is None or element_bits is None or active is None:
            raise ValueError("first vector selection needs register width, element width and active length")
        if type(active) is not int:
            raise ValueError("expected an integer active length")
        modes[engine] = vectors[engine].mode(
            register_bits=register_bits, element_bits=element_bits, group=1 if group is None else group,
            active=active, dlen=dlen, interleaved_banks=interleaved_banks,
        )
        return replace(self, modes=tuple(modes.items()))

    def selected_signatures(self) -> set[str]:
        """Exclude equations contradicted by all of their selected engine modes."""
        modes = dict(self.modes)
        blocked = {
            view.mapping for view in self.slices
            if view.engine in modes and view.requirement(modes)
        }
        for view in self.slices:
            if view.engine not in modes or view.requirement(modes) is None:
                blocked.discard(view.mapping)
        return {digest for key, digest in self._mappings if key not in blocked} | {identity(e) for e in self.equations}

    @property
    def signatures(self) -> set[str]:
        return {digest for _, digest in self._mappings} | {identity(e) for e in self.equations}

    def record(self) -> Record:
        return {"callback": self.callback.record() if self.callback else None,
                "outer_accumulator": self.tile.record() if self.tile else None,
                "lane_fences": {k: fence.record() for k, fence in self.fences},
                "barriers": {k: rule.record() for k, rule in self.barriers},
                "commands": list(self.commands), "equations": sorted(self.signatures), "mappings": dict(self._mappings),
                "families": {k: describe(v) for k, v in self.families},
                "vector_modes": {k: {"register_bits": v.register_bits, "element_bits": v.element_bits,
                                     "group": [v.group.numerator, v.group.denominator], "capacity": v.capacity,
                                     "active": v.active, "dlen": v.dlen,
                                     **({"interleaved_banks": v.interleaved_banks} if v.interleaved_banks else {})}
                                 for k, v in self.modes},
                "parameters": dict(self.parameters), "requires": sorted(self.requires),
                "implementation_sha256": self._snapshot, "unresolved": requirements(self.unresolved)}


@dataclass(frozen=True)
class Core:
    name: str
    components: tuple[Component, ...]

    def __post_init__(self) -> None:
        remaining = {c.role: set(c.requires) for c in self.components}
        if not self.name or len(remaining) != len(self.components):
            raise ValueError("expected a named core with unique component roles")
        modes = {c.role: dict(c.modes) for c in self.components}
        for c in self.components:
            if c.tile and modes.get(c.tile.role, {}).get(c.tile.engine) != c.tile.vector:
                raise ValueError(f"{self.name}: matrix operands need the co-located vector geometry")
        tiles = [word for c in self.components if c.tile and c.tile.unit.encoding for word in c.tile.unit.encoding.words]
        if overlapping(tiles, [word for c in self.components for word in c._words]):
            raise ValueError(f"{self.name}: a tile word repeats another instruction word")
        while remaining:
            ready = {role for role, deps in remaining.items() if not deps}
            if not ready:
                raise ValueError(f"{self.name}: missing or cyclic component dependencies {sorted(remaining)}")
            remaining = {role: deps - ready for role, deps in remaining.items() if role not in ready}

    def replicate(self, count: int) -> tuple[Core, ...]:
        if type(count) is not int or count <= 0:
            raise ValueError("expected a positive number of cores")
        return tuple(Core(f"{self.name}{index}", self.components) for index in range(count))

    def record(self) -> Record:
        rows = {c.role: c.record() for c in self.components}
        for row in rows.values():
            dependencies: set[str] = set()
            pending = set(row["requires"])
            while pending:
                key = pending.pop()
                dependencies.add(key)
                pending.update(set(rows[key]["requires"]) - dependencies)
            row["dependencies"] = sorted(dependencies)
        return rows


def _mode_signatures(row: Record) -> Record:
    """A register width change can retain operand types and grouping."""
    return {key: (mode["element_bits"], mode["group"], mode["active"]) for key, mode in row["vector_modes"].items()}


@dataclass(frozen=True)
class System:
    name: str
    cores: tuple[Core, ...]
    shared: tuple[Component, ...] = ()
    backends: tuple[Backend, ...] = ()
    coordinator: str | None = None
    fabric: Fabric | None = None
    lineage: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (not self.name or not self.cores or any(c.name == "shared" for c in self.cores)
                or len({c.name for c in self.cores}) != len(self.cores)):
            raise ValueError("expected a system with distinct core names")
        requirements(self.unresolved)

        if self.shared:
            Core("shared", self.shared)
            if {c.role for c in self.shared} & {c.role for core in self.cores for c in core.components}:
                raise ValueError("a shared role cannot also be core-local")
        if self.backends or self.coordinator or self.fabric:
            compiler_plan(self)

    def component(self, role: str) -> Component:
        """Select an unambiguous template, including identical replicated instances."""
        matches = [c for core in self.cores for c in core.components if c.role == role]
        matches.extend(c for c in self.shared if c.role == role)
        if not matches or any(c != matches[0] for c in matches):
            raise ValueError(f"{role}: missing or ambiguous component template")
        return matches[0]

    def derive(self, name: str, *, cores: tuple[Core, ...], add: tuple[Backend, ...] = (),
               shared: tuple[Component, ...] = (), fabric: Fabric | None = None,
               coordinator: str | None = None, unresolved: tuple[str, ...] = ()) -> System:
        child = replace(self, name=name, cores=cores, backends=self.backends + add,
                        shared=self.shared + shared, fabric=self.fabric if fabric is None else fabric,
                        coordinator=self.coordinator if coordinator is None else coordinator,
                        unresolved=self.unresolved + unresolved,
                        lineage=(*self.lineage, self.name))
        child.check_parent(self)
        return child

    @classmethod
    def single(cls, design: Design, role: str, *, core: str = "core",
               parameters: tuple[tuple[str, int], ...] = (), callback: BlockCallback | None = None) -> System:
        """Bind one component to its own compiler. The design supplies the target identity."""
        unit = Component.bind(role, design, parameters=parameters, callback=callback)
        return cls(design.name, (Core(core, (unit,)),), backends=(Backend(design.name, role),))

    def check_parent(self, parent: System) -> None:
        """Changing instance geometry is permitted. Dropping a parent's interface is not."""
        if self.lineage != (*parent.lineage, parent.name) or self.name in self.lineage:
            raise ValueError(f"expected a system derived from {parent.name}")
        if not set(parent.unresolved) <= set(self.unresolved):
            raise ValueError("missing inherited system limitations")
        if not set(parent.backends) <= set(self.backends) or any(c not in self.shared for c in parent.shared):
            raise ValueError("missing inherited backend or shared component")
        originals = [c for core in parent.cores for c in core.components]

        def interface(c: Component) -> Component:
            return replace(c, modes=(), parameters=())

        inherited = [interface(c) for c in originals]
        roles = {c.role for c in originals}
        children = [interface(c) for core in self.cores for c in core.components if c.role in roles]
        if any(c not in children for c in inherited) or any(c not in inherited for c in children):
            raise ValueError("changed or missing inherited component interface")

    def candidates(self, *operations: Equation | str) -> tuple[str, ...]:
        """Co-located math only. No claim about routing, ISA coverage or compiled execution."""
        if not operations:
            raise ValueError("expected at least one equation")
        wanted = {identity(op) if isinstance(op, Equation) else op for op in operations}
        return tuple(core.name for core in self.cores if wanted <= {
            signature for component in core.components for signature in component.selected_signatures()
        })

    def record(self) -> Record:
        row: Record = {"name": self.name, "cores": {core.name: core.record() for core in self.cores}}
        if self.lineage:
            row["inherits"] = list(self.lineage)
        if self.unresolved:
            row["unresolved"] = requirements(self.unresolved)
        if self.shared:
            row["shared"] = Core("shared", self.shared).record()
        if self.backends:
            row["compilers"] = compiler_plan(self)
        if self.fabric:
            row["fabric"] = asdict(self.fabric)
        return row

    def compare(self, base: System) -> Record:
        """Report all same-role witnesses. Never combine dependencies from different cores."""
        before, after = base.record(), self.record()
        changes = [key for key in ("compilers", "fabric", "shared", "unresolved") if before.get(key) != after.get(key)]
        work: list[Record] = []
        locations = dict(after["cores"])
        if self.shared:
            locations["shared"] = after["shared"]
        for core, components in locations.items():
            origins = before["cores"] if core != "shared" else {"shared": before.get("shared", {})}
            for role, row in components.items():
                sources = []
                for source, previous in origins.items():
                    if role not in previous:
                        continue
                    old = previous[role]
                    changed = sorted(key for key in row if row[key] != old[key])
                    parents = set(row["dependencies"]) | set(old["dependencies"])
                    invalidated = sorted(key for key in parents if previous.get(key) != components.get(key))
                    if {"commands", "requires", "callback"}.intersection(changed):
                        action = "replace_interface"
                    elif ("unresolved" in changes or invalidated or set(changed) - {"parameters", "vector_modes"}
                          or row["implementation_sha256"] is None or _mode_signatures(old) != _mode_signatures(row)):
                        action = "review_contract"
                    elif changed:
                        action = "retarget_geometry"
                    elif "compilers" in changes or "fabric" in changes:
                        action = "review_contract"
                    else:
                        action = "inspect_existing_source"
                    sources.append({"core": source, "action": action, "changed": changed,
                                    "changed_dependencies": invalidated,
                                    "shared_equations": sorted(set(old["equations"]) & set(row["equations"]))})
                work.append({"core": core, "role": role, "sources": sources})
        return {"schema": "merlin.component-comparison.v1", "base": before, "candidate": after,
                "system_changes": changes, "work": work, "requires_new_checks": ["placement", "emission", "numerical", "timing"]}
