"""Generate a bounded producer/consumer litmus from lane transfers and fence effects."""

from dataclasses import dataclass
from itertools import product

from merlin.contracts.isa.lane_memory import AccessBinding
from merlin.contracts.model import Design
from merlin.contracts.views import Record
from merlin.verification.visibility import Visibility
from merlin.verification.warp_block import WarpBlock

from .warp_fences import probe_fence
from .warp_memory import access_word, flat_regions


@dataclass(frozen=True)
class _Pair:
    load: Record
    store: Record
    address: int
    size: int


def _pair(design: Design, name: str) -> _Pair:
    transfers = [(m, AccessBinding.read(m).rule) for m in design.isa["instructions"]
                 if "lane_transfer" in m and m.get("availability", "available") == "available"]
    pairs = []
    for (load, read), (store, write) in product(transfers, repeat=2):
        if read.direction != "load" or write.direction != "store" or read.size != write.size:
            continue
        if read.space.byteorder != write.space.byteorder:
            continue
        for a, b in product(flat_regions(read.space), flat_regions(write.space)):
            address = max(a[1], b[1])
            if a[0] == b[0] == name and min(a[2], b[2]) >= address + read.size:
                pairs.append(_Pair(load, store, address, read.size))
    if not pairs:
        raise ValueError("no ordinary aligned region with matching loads and stores")
    return max(pairs, key=lambda p: (p.size, p.address != 0))


def _setup(block: WarpBlock, mode: Record, address: int) -> int:
    cpu = block.warps[0].cpu
    access = AccessBinding.read(mode)
    word, args = access_word(cpu, mode, access, 0)
    cpu.registers[access.bank, args[access.rule.space.base]] = (address,) * cpu.warp.width
    cpu.registers[access.bank, args[access.data]] = (1,) * cpu.warp.width
    return word


def _trial(design: Design, name: str, pair: _Pair, warm: bool, delayed: bool,
           release: int | None, acquire: int | None) -> Record:
    backing = Visibility(name)
    backing.data.update({(name, pair.address + i): 0 for i in range(pair.size)})
    writer, reader = (WarpBlock(design, [1], visibility=backing) for _ in range(2))
    load = _setup(reader, pair.load, pair.address)
    store = _setup(writer, pair.store, pair.address)

    def read() -> int:
        observed = reader.issue(0, load, 8)
        if not isinstance(observed, tuple) or len(observed) != 1:
            raise ValueError("expected one active lane")
        return observed[0].value

    if warm and read() != 0:
        raise ValueError("failed to prime private read")
    writer.issue(0, store, 0)
    view, = writer.views
    post, = view.pending
    if not delayed or release is not None:
        view.publish(post)
    if release is not None:
        probe_fence(writer, release)
    if acquire is not None:
        probe_fence(reader, acquire)
    observed = read()
    expected = int((not delayed or release is not None) and (not warm or acquire is not None))
    if observed != expected:
        raise ValueError("visibility differs from the requested event order")
    if view.pending:
        view.publish(post)
    writer.finish()
    reader.finish()
    return {"warm": warm, "delayed": delayed, "read": observed, "load": hex(load), "store": hex(store)}


def qualify_visibility(design: Design, fences: dict[str, Record]) -> dict[str, Record]:
    """Report only the effects exhibited by actual words. No inferred cache topology."""
    effects: dict[str, dict[str, int]] = {}
    modes = {m["id"]: m for m in design.isa["instructions"]}
    for name, fence in fences.items():
        if fence["status"] != "checked_cpu":
            continue
        for case in fence.get("cases", [fence]):
            rule = case.get("effects", modes[name]["lane_fence"])
            for field, role in (("flush", "release"), ("acquire", "acquire")):
                for space in rule.get(field, ()):
                    effects.setdefault(space, {}).setdefault(role, int(case["word"], 16))

    rows: dict[str, Record] = {}
    for space, words in effects.items():
        row: Record = {"scope": "hypothetical_private_views", "device_executed": False,
                       "missing": sorted({"release", "acquire"} - words.keys())}
        rows[space] = row
        try:
            pair = _pair(design, space)
            variants = []
            releases = (None, words["release"]) if "release" in words else (None,)
            acquires = (None, words["acquire"]) if "acquire" in words else (None,)
            for release, acquire in product(releases, acquires):
                trials = [_trial(design, space, pair, warm, delayed, release, acquire)
                          for warm, delayed in product((False, True), repeat=2)]
                variants.append({"release": hex(release) if release is not None else None,
                                 "acquire": hex(acquire) if acquire is not None else None,
                                 "fresh": sum(t["read"] for t in trials), "trials": trials})
            row.update(status="partial" if row["missing"] else "checked_cpu", address=pair.address,
                       width=pair.size, load=pair.load["id"], store=pair.store["id"], variants=variants)
        except ValueError as error:
            row.update(status="blocked", reason=str(error))
    return rows
