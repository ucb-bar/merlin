"""Reconstruct a polled command stream from accepted single-lane transfers."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from merlin.common.digest import canonical_sha256
from merlin.contracts.hardware.components import System
from merlin.contracts.hardware.mailbox import Access
from merlin.contracts.isa.encoding import decode, encode
from merlin.contracts.isa.lane_memory import AccessBinding, LaneFence
from merlin.contracts.isa.lane_ops import displacement
from merlin.contracts.isa.plane_transfer import PlaneTransfer
from merlin.contracts.isa.policy import form_restrictions, require_form
from merlin.contracts.model import Design
from merlin.contracts.views import Record

from .command_stream import Abstained, Machine
from .lane_registers import warp_of
from .launch_rows import project, screen
from .warp_memory import Access as LaneAccess


@dataclass(frozen=True)
class Accepted:
    """A completed issuer instruction. Fence completion must be supplied independently."""

    core: int
    warp: int
    lane: int
    word: int
    transfers: tuple[LaneAccess, ...] = ()
    drained: tuple[str, ...] = ()
    flushed: tuple[str, ...] = ()
    acquired: tuple[str, ...] = ()


def observe(system: System, issuer: Design, receiver: Design, events: tuple[Accepted, ...]) -> list[Record]:
    """One complete ordered interval, including all accesses from competing writers.

    At present only a single owner can be certified. The caller must establish
    that all lanes and cores accessing this register page are represented.
    """
    if not system.fabric or not (box := system.fabric.mailbox):
        raise ValueError("expected a mailbox on this system")
    owner = system.component(system.fabric.issuer)
    if not owner.implements(issuer):
        raise ValueError("issuer differs from the selected hardware")
    warp = warp_of(issuer)
    available = {i for i, core in enumerate(system.cores) if owner in core.components}
    modes = issuer.isa["instructions"]
    by_name = {m["id"]: m for m in modes}
    rules = dict(form_restrictions(issuer, exclude_hw_ctrl=False))
    stream = []
    for event in events:
        source = event.core, event.warp, event.lane
        if (any(type(index) is not int or index < 0 for index in source)
                or source != (events[0].core, events[0].warp, events[0].lane)):
            raise ValueError("expected a single serialized issuer of the shared register page")
        if (event.core not in available or warp.block is None or event.warp >= warp.block.max_warps
                or event.lane >= warp.width):
            raise ValueError("issuer coordinates exceed the selected system")
        name, args = decode(modes, event.word)
        require_form(rules, name)
        if event.word != encode(modes, name, args):
            raise ValueError("noncanonical issuer word")
        if name in box.fences:
            barrier = LaneFence.read(by_name[name])
            if (event.transfers or sorted(barrier.drains) != sorted(event.drained)
                    or sorted(barrier.flush) != sorted(event.flushed)
                    or sorted(barrier.acquire) != sorted(event.acquired)):
                raise ValueError(f"{name}: drain, flush or acquire evidence differs from the fence")
            stream.append(Access(name))
            continue
        if (name not in (box.load, box.store) or len(event.transfers) != 1
                or event.drained or event.flushed or event.acquired):
            raise ValueError("expected a single lane mailbox transfer")
        lane, = event.transfers
        binding = AccessBinding.read(by_name[name])
        if (lane.lane != event.lane or lane.size != binding.rule.size or lane.size * 8 != box.word_bits
                or lane.space != binding.rule.space.name or lane.write != (name == box.store)
                or lane.write != (binding.rule.direction == "store")):
            raise ValueError("observed transfer disagrees with the issuer opcode")
        offset = box.page.offset(lane.space, lane.address, lane.size)
        # Recover the only possible base value at the observed address.
        # Hardwired zero and a data port aliasing that base constrain the bus.
        base_port = args[binding.rule.space.base]
        data_port = args[binding.data]
        base = (lane.address - displacement(by_name[name], args)) % (1 << issuer.isa["xlen"])
        if binding.zero and base_port == 0 and base:
            raise ValueError("observed address contradicts a hardwired zero base")
        if lane.write and ((binding.zero and data_port == 0 and lane.value)
                           or (data_port == base_port and lane.value != base % (1 << box.word_bits))):
            raise ValueError("observed write contradicts the data register")
        stream.append(Access(name, offset, lane.value))
    return box.port.decode(receiver, box.completed(tuple(stream)))


def packet_bounds(system: System, sources: Sequence[Design], packets: list[list[int]],
                  *, write_trace: Record | None = None, order_trace: Record | None = None) -> Record:
    """Screen receiver row operands against the selected instance, without simulating commands."""
    if not system.fabric or not (box := system.fabric.mailbox):
        raise ValueError("selected system has no polled command interface")
    if not isinstance(packets, list) or not packets or any(
        not isinstance(packet, list) or not packet or any(type(v) is not int for v in packet) for packet in packets
    ):
        raise ValueError("expected nonempty gateway packets [header, payload, ...] of unsigned integers")
    receiver = next((d for d in sources if box.port.matches(d)), None)
    if receiver is None:
        raise ValueError("missing gateway receiver ISA")
    decoded = box.port.inspect(receiver, tuple(tuple(p) for p in packets))
    limits = system.fabric.receiver_storage()
    projections = dict(project(receiver, decoded))
    bounds = {
        f"{mode['id']}.{form['name']}": [
            (port["register"], f["name"], f["row_store"], f["exclusive_end"])
            for port in form["registers"] for f in port["fields"] if "row_store" in f
        ]
        for mode in receiver.isa["instructions"] for form in mode.get("payloads", ())
    }
    planes: list[Record] = []
    controls: Counter[str] = Counter()
    settings: list[Record] = []
    unavailable: list[Record] = []
    machine = Machine(receiver)
    unresolved: Counter[str] = Counter()
    violations: Counter[str] = Counter()
    examples: list[Record] = []
    peak: dict[str, int] = {}
    forms: Counter[str] = Counter()
    posted = system.fabric.posted_writes
    shared = system.fabric.shared_store
    destinations: list[tuple[int, range]] = []
    full_rows = True
    for index, packet in enumerate(decoded):
        key = f"{packet['instruction']}.{packet['form']}"
        forms[key] += 1
        if "unavailable" in packet:
            unavailable.append({"index": index, "command": key, "reason": packet["unavailable"]})
            machine = Machine(receiver)
            continue
        for register, field, store, exclusive in bounds[key]:
            value = packet["fields"][register][field]
            limit = limits[store]["rows"] - int(not exclusive)
            if value > limit:
                # Report what a minimal-width assignment would retain, never authorize it.
                settings.append({"index": index, "command": key, "register": register, "field": field,
                                 "store": store, "value": value, "maximum": limit, "exclusive_end": exclusive,
                                 "low_bits": value & ((1 << limit.bit_length()) - 1)})
        values = {k: v for r in packet["fields"].values() for k, v in r.items()}
        rule = machine.issue_effects.get(key)
        if rule and key not in machine.commands:
            if rule["kind"] in ("translation_flush", "queue_vacancy", "counter_access"):
                controls[rule["kind"]] += 1
                continue
            if rule["kind"] == "load_plane":
                full_rows = False
                try:
                    transfer = PlaneTransfer.resolve(rule, values, address_bits=system.fabric.receiver_address_bits)
                except ValueError as error:
                    unresolved[f"{key}: {error}"] += 1
                    machine = Machine(receiver)
                else:
                    planes.append({"index": index, **transfer.record()})
                continue
        if index in projections and key not in machine.commands:
            unresolved[f"{key}: local row projection only, controller execution unchecked"] += 1
            machine = Machine(receiver)
            continue
        touch = machine.touch(key, values)
        problem = touch.problem or next((v for v in machine.last.values() if isinstance(v, str)), None)
        if problem:
            unresolved[f"{key}: {problem}"] += 1
            # Unknown commands may overwrite settings. Keep earlier facts,
            # but do not carry last-writer assumptions across the gap.
            machine = Machine(receiver)
            continue
        try:
            reads = touch.rows(*touch.reads)
            writes = touch.rows(*touch.writes)
        except Abstained as error:
            unresolved[f"{key}: {error}"] += 1
            continue
        if shared and touch.op != "config":
            dest = touch.write
            if (touch.op != "move" or reads or not dest or dest.name != shared or len(writes) != 1
                    or dest.transposed or dest.bands or dest.stride not in (None, 1) or dest.accumulate
                    or dest.columns != dest.width or dest.rows != len(writes[0][1])):
                full_rows = False
            else:
                destinations.append((index, writes[0][1]))
        outside = False
        for direction, ranges in (("read", reads), ("write", writes)):
            for bank, rows in ranges:
                if bank not in limits or rows.stop <= rows.start:
                    unresolved[f"{key}: no bounded {direction} in {bank}"] += 1
                    continue
                peak[bank] = max(peak.get(bank, 0), rows.stop)
                if rows.start >= 0 and rows.stop <= limits[bank]["rows"]:
                    continue
                outside = True
                if len(examples) < 8:
                    examples.append({"index": index, "command": key, "direction": direction, "store": bank,
                                     "rows": [rows.start, rows.stop], "limit": limits[bank]["rows"]})
        if outside:
            violations[key] += 1
    launches = screen(projections, limits, shared, destinations)
    status = "within_declared_rows" if peak else "no_row_access"
    if unresolved or launches["incomplete"]:
        status = "partial"
    if unavailable:
        status = "unavailable"
    if violations or settings or launches["outside"]:
        status = "out_of_range"
    if projections:
        launches["batch_sha256"] = canonical_sha256({
            "system": system.record(), "receiver": receiver.sha256, "packets": packets,
            "projections": list(projections.values()),
        })
    if order_trace is not None:
        from .row_order import reconcile as check_order

        if not projections or status in ("unavailable", "out_of_range"):
            raise ValueError("row order requires a compatible instance and a projected launch")
        launches["order"] = check_order(projections, batch=launches["batch_sha256"], trace=order_trace)
    visibility: Record = {"status": "unmodeled"}
    if posted and shared:
        from merlin.contracts.hardware.placement import RowLayout

        from .posted import reconcile

        batch = canonical_sha256({"system": system.record(), "receiver": receiver.sha256, "packets": packets})
        spans = sorted((rows.start, rows.stop) for _, rows in destinations)
        disjoint = all(end <= start for (_, end), (start, _) in pairwise(spans))
        eligible = full_rows and bool(destinations) and disjoint and status == "within_declared_rows"
        visibility = {"store": shared, "batch_sha256": batch, "idle_implies_visibility": False,
                      "status": "needs_row_trace" if eligible else "unsupported_batch"}
        if write_trace is not None and eligible:
            rows = limits[shared]["rows"]
            layout = RowLayout(rows, rows // system.fabric.banks)
            visibility.update(reconcile(posted, layout, destinations, batch=batch, trace=write_trace))
    if write_trace is not None and "trace_sha256" not in visibility:
        raise ValueError("write trace requires a bounded batch of full row moves to a posted destination")
    return {"launch_rows": launches, "scope": "declared_receiver_rows", "packets_sha256": canonical_sha256(packets),
            "visibility": visibility, "non_row_controls": dict(controls),
            "plane_transfers": {"requests": len(planes), "completion_checked": False,
                                "payload_bytes": sum(p["destination"][1] - p["destination"][0] for p in planes),
                                "examples": planes[:8], "ordered_sha256": canonical_sha256(planes)},
            "receiver_sha256": receiver.sha256, "forms": dict(forms), "packets": len(decoded),
            "status": status,
            "invalid_row_settings": settings, "unavailable": unavailable,
            "capacity": limits, "exclusive_high_water": peak, "outside": dict(violations), "examples": examples,
            "unresolved": dict(unresolved), "controller_interiors_checked": False, "device_executed": False}
