"""Compiler ownership and ordered communication across a system's hardware roles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..views import Record
from .mailbox import Mailbox

if TYPE_CHECKING:
    from .components import Component, System


@dataclass(frozen=True)
class BlockCallback:
    """Runtime protocol for a block of warps. Fence names are paired with their storage scopes."""

    engine: str
    launch: str
    arguments: tuple[str, ...]
    index_bits: int
    barrier: str
    fences: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        names = (self.launch, self.barrier, *(key for key, _ in self.fences))
        scopes = [space for _, space in self.fences]
        if (not self.engine.isidentifier() or not self.arguments or type(self.index_bits) is not int
                or self.index_bits <= 0 or any(not x.isidentifier() for x in (*names, *self.arguments, *scopes))
                or len(set(names)) != len(names) or len(set(self.arguments)) != len(self.arguments)
                or len(set(scopes)) != len(scopes)):
            raise ValueError("invalid block callback signature or fence scopes")

    def record(self) -> Record:
        return {"engine": self.engine, "launch": self.launch, "arguments": list(self.arguments),
                "index_bits": self.index_bits, "barrier": self.barrier, "fences": dict(self.fences)}


@dataclass(frozen=True)
class Backend:
    """One OOT target. An extension vendors the compiler it inherits."""

    target: str
    role: str
    extends: str | None = None

    def __post_init__(self) -> None:
        if not self.target.isidentifier() or not self.role.isidentifier():
            raise ValueError("expected backend and role identifiers")
        if self.extends is not None and (not self.extends.isidentifier() or self.extends == self.target):
            raise ValueError("invalid base compiler")


@dataclass(frozen=True)
class Handoff:
    source: str
    destination: str
    events: tuple[str, ...]

    def __post_init__(self) -> None:
        if (self.source == self.destination or not self.events
                or any(not e.strip() for e in self.events)):
            raise ValueError("expected an ordered handoff between distinct roles")

    def check(self, observed: tuple[str, ...]) -> None:
        """The caller supplies one site-specific sequence, including both endpoints."""
        if observed != self.events:
            raise ValueError(f"{self.source} to {self.destination}: incorrect handoff order")


@dataclass(frozen=True)
class Collective:
    """A compiler profile in which every launched warp participates in both handoff barriers."""

    profile: str
    sha256: str
    site: str
    warps_per_core: str
    participants: str
    slot: str
    consumer: str
    instruction: str

    def __post_init__(self) -> None:
        fields = (self.site, self.warps_per_core, self.participants, self.slot)
        if (not self.profile or len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256)
                or not all(f.isidentifier() for f in fields) or len(set(fields)) != len(fields)
                or "." not in self.consumer or not self.instruction.isidentifier()):
            raise ValueError("invalid collective profile or operand names")


@dataclass(frozen=True)
class PostedRows:
    """One non-bypassing FIFO per contiguous bank. Idle can precede row visibility."""

    depth: int

    def __post_init__(self) -> None:
        if type(self.depth) is not int or self.depth < 1:
            raise ValueError("expected a positive posted row queue depth")


@dataclass(frozen=True)
class Fabric:
    """One shared address space, its command transport and its communication protocol."""

    memory: str
    size_bytes: int
    banks: int
    issuer: str
    transport: str
    pointer_bits: int
    handoffs: tuple[Handoff, ...]
    collective: Collective | None = None
    mailbox: Mailbox | None = None
    shared_store: str | None = None
    private_bytes: tuple[tuple[str, int], ...] = ()
    private_banks: tuple[tuple[str, int], ...] = ()
    posted_writes: PostedRows | None = None
    receiver_address_bits: int | None = None

    def __post_init__(self) -> None:
        if (not self.memory.isidentifier() or not self.transport.isidentifier() or not self.handoffs
                or any(type(x) is not int or x <= 0 for x in (self.size_bytes, self.banks, self.pointer_bits))
                or self.size_bytes % self.banks or self.pointer_bits % 8):
            raise ValueError("invalid shared storage or command transport")
        if (self.shared_store is not None or self.private_bytes) and (
                not self.mailbox or self.shared_store is not None and not self.shared_store.isidentifier()
                or self.shared_store in dict(self.private_bytes)
                or len(dict(self.private_bytes)) != len(self.private_bytes)
                or any(not k.isidentifier() or type(v) is not int or v < 1 for k, v in self.private_bytes)):
            raise ValueError("expected disjoint named private and shared receiver memories")
        if (len(dict(self.private_banks)) != len(self.private_banks)
                or any(k not in dict(self.private_bytes) or type(n) is not int or n < 1 for k, n in self.private_banks)):
            raise ValueError("expected a unique positive bank count for each named private store")
        if self.posted_writes is not None and (not isinstance(self.posted_writes, PostedRows) or not self.shared_store):
            raise ValueError("posted writes require a shared receiver row store")
        if self.receiver_address_bits is not None and (
                not self.mailbox or type(self.receiver_address_bits) is not int
                or not 0 < self.receiver_address_bits <= self.mailbox.port.payload_bits):
            raise ValueError("expected a receiver address width within the mailbox payload")
        if len({(h.source, h.destination) for h in self.handoffs}) != len(self.handoffs):
            raise ValueError("ambiguous handoff")


    def receiver_storage(self) -> Record:
        """Use the receiver row format while replacing capacity at the physical instance."""
        limits = dict(self.private_bytes)
        partitions = dict(self.private_banks)
        if self.shared_store:
            limits[self.shared_store] = self.size_bytes
        if not self.mailbox:
            return {}
        stores = {}
        for name, capacity, row_bytes, banks in self.mailbox.port.stores:
            size = limits.pop(name, capacity)
            shared = name == self.shared_store
            if shared and banks is not None and banks != self.banks:
                raise ValueError(f"{name}: shared store and fabric bank counts differ")
            count = self.banks if shared else partitions.get(name, banks)
            if size % row_bytes or size // row_bytes % (count or 1):
                raise ValueError(f"{name}: capacity must contain whole rows in every bank")
            stores[name] = {"bytes": size, "standalone_bytes": capacity, "row_bytes": row_bytes, "banks": count,
                            "rows": size // row_bytes, "shared_with": self.memory if shared else None}
        if limits:
            raise ValueError(f"unknown receiver storage {sorted(limits)}")
        return stores


def compiler_plan(system: System) -> Record:
    """Determine root compilers independently at each location, before opening repositories."""
    locations = {core.name: core.components for core in system.cores}
    if system.shared:
        locations["shared"] = system.shared
    owners = {b.role: b for b in system.backends}
    parents = {b.target: b.extends for b in system.backends}
    roles = {c.role for components in locations.values() for c in components}
    if len(owners) != len(system.backends) or set(owners) != roles:
        raise ValueError("each hardware role needs exactly one backend")
    if any(parents[b.target] != b.extends for b in system.backends):
        raise ValueError("inconsistent base compiler")
    chains: dict[str, list[str]] = {}
    for name in parents:
        chain: list[str] = []
        current: str | None = name
        while current is not None:
            if current in chain or current not in parents:
                raise ValueError("cyclic or missing base compiler")
            chain.append(current)
            current = parents[current]
        chains[name] = chain

    def roots(components: tuple[Component, ...]) -> list[str]:
        targets = {owners[c.role].target for c in components}
        inherited = {base for t in targets for base in chains[t][1:]}
        if not inherited <= targets:
            raise ValueError("compiler extension requires its base at the same location")
        return sorted(targets - inherited)

    bindings = {location: roots(components) for location, components in locations.items()}
    needed = sorted({target for group in bindings.values() for target in group})
    if system.coordinator is not None and (not system.coordinator.isidentifier() or system.coordinator in parents):
        raise ValueError("system coordinator must be distinct from compute backends")
    if fabric := system.fabric:
        local = {c.role for core in system.cores for c in core.components}
        if fabric.issuer not in local:
            raise ValueError("unknown command issuer")
        if box := fabric.mailbox:
            box.check_issuer(system.component(fabric.issuer), fabric.pointer_bits)
            fabric.receiver_storage()
            if not any(owners[c.role].target == box.port.target and c.commands == box.port.commands
                       for components in locations.values() for c in components if c.role != fabric.issuer):
                raise ValueError("missing matching gateway receiver")
        if rule := fabric.collective:
            issuer = system.component(fabric.issuer)
            if not system.coordinator or not issuer.callback:
                raise ValueError("a collective requires a coordinator and a launch callback")
            if rule.instruction not in dict(issuer.barriers):
                raise ValueError("collective requires an available barrier instruction")
            copies = sum(issuer in core.components for core in system.cores)
            limits = getattr(dict(issuer.families).get(issuer.callback.engine), "block", None)
            if limits and copies > 1 and (
                    limits.barrier_scope != "cluster" or limits.max_participants < copies * limits.max_warps):
                raise ValueError("the barrier does not cover every warp of the cluster")
        for link in fabric.handoffs:
            if {link.source, link.destination} - roles:
                raise ValueError("unknown handoff endpoint")
    return {"owners": {k: v.target for k, v in owners.items()}, "locations": bindings,
            "roots": {k: chains[k] for k in needed}, "coordinator": system.coordinator}
