"""Replay observed word publication and private read reuse.

Each memory operation touches only its active bytes. No eviction, prefetch,
coherence or propagation delay is inferred from a cache geometry. This model
is opt-in for traces with evidence of private copies and explicit publication.
"""

from collections import ChainMap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

Key = tuple[str, int]


@dataclass(frozen=True)
class Store:
    """One lane's posted bytes in physical address order."""

    serial: int
    space: str
    address: int
    data: bytes

    @property
    def keys(self) -> tuple[Key, ...]:
        return tuple((self.space, self.address + i) for i in range(len(self.data)))


class Visibility:
    """Supply the same backing to independent cores that share these address spaces."""

    def __init__(self, *spaces: str):
        if (not spaces or any(not isinstance(s, str) or not s.isidentifier() for s in spaces)
                or len(set(spaces)) != len(spaces)):
            raise ValueError("expected distinct private address spaces")
        self.spaces = frozenset(spaces)
        self.data: dict[Key, int] = {}


class PrivateView:
    """One core's read copies and write forwarding, with explicit external acceptance."""

    def __init__(self, backing: Visibility):
        self.backing = backing
        self._serial = 0
        self._copies: dict[Key, int] = {}
        self._stores: dict[int, Store] = {}

    @property
    def visible(self) -> Mapping[Key, int]:
        return ChainMap(self._copies, self.backing.data)

    @property
    def pending(self) -> tuple[Store, ...]:
        return tuple(self._stores.values())

    @property
    def issued(self) -> int:
        return self._serial

    def access(self, lanes: Sequence[tuple[str, int, bytes]], *, write: bool) -> None:
        """Record successful accesses together, after validating every lane."""
        if type(write) is not bool or not lanes or any(
                type(address) is not int or address < 0 or not isinstance(data, bytes) or not data
                for _, address, data in lanes):
            raise ValueError("expected addressed bytes from at least one active lane")
        if any(space not in self.backing.spaces for space, _, _ in lanes):
            raise ValueError("access outside the observed private spaces")
        for space, address, data in lanes:
            if write:
                self._serial += 1
                self._stores[self._serial] = Store(self._serial, space, address, data)
            self._copies.update(((space, address + j), byte) for j, byte in enumerate(data))

    def publish(self, store: Store) -> None:
        """Observe external acceptance. Disjoint writes can pass one another."""
        if not isinstance(store, Store) or self._stores.get(store.serial) is not store:
            raise ValueError("unissued or already published store")
        keys = set(store.keys)
        if any(older.serial < store.serial and not keys.isdisjoint(older.keys) for older in self.pending):
            raise ValueError("publication passed an older overlapping write")
        self.backing.data.update(zip(store.keys, store.data, strict=True))
        del self._stores[store.serial]

    def maintain(self, through: int, release: tuple[str, ...], acquire: tuple[str, ...]) -> None:
        """A release response must follow publication. An acquire discards clean copies."""
        if any(s.serial <= through and s.space in release for s in self.pending):
            raise ValueError("release completion precedes external publication")
        if acquire:
            dirty = {key for store in self.pending for key in store.keys}
            self._copies = {k: v for k, v in self._copies.items() if k[0] not in acquire or k in dirty}

    def finish(self) -> None:
        if self._stores:
            raise ValueError("unfinished external publication")
