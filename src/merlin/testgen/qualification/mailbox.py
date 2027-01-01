"""Exercise the two instruction sets on opposite sides of a polled command port."""

from dataclasses import asdict

from merlin.common.digest import canonical_sha256
from merlin.contracts.hardware.components import System
from merlin.contracts.hardware.mailbox import Mailbox
from merlin.contracts.hardware.placement import RowLayout
from merlin.contracts.hardware.systems import Fabric
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.lane_memory import LaneFence
from merlin.contracts.isa.policy import form_restrictions
from merlin.contracts.model import Design
from merlin.contracts.views import Record
from merlin.verification.lane_registers import LaneRegisters
from merlin.verification.mailbox import Accepted, observe
from merlin.verification.posted import RowWrite, check_writes
from merlin.verification.warp_memory import WarpMemory

from .guards import wire_event
from .warp_memory import access_word


def sample_frames(box: Mailbox, issuer: Design, receiver: Design, *, core: int = 0) -> tuple[tuple[Accepted, ...], list[str]]:
    """Use lane zero. Inject busy followed by idle, without simulating the receiver."""
    cpu, memory = LaneRegisters(issuer), WarpMemory(issuer, mailbox=box)
    modes = {row["id"]: row for row in cpu.modes}
    headers = box.port.enabled
    excluded = dict(form_restrictions(receiver, exclude_hw_ctrl=False))
    events = []
    forms = []

    def transfer(name: str, offset: int, value: int) -> None:
        binding = memory.bindings[name]
        space = binding.rule.space
        word, args = access_word(cpu, modes[name], binding, offset)
        cpu.registers = {
            (binding.bank, args[space.base]): (box.page.base,) * cpu.warp.width,
            (binding.bank, args[binding.data]): (value if name == box.store else None,) * cpu.warp.width,
        }
        if name == box.load:
            raw = value.to_bytes(binding.rule.size, space.byteorder)
            for i, byte in enumerate(raw):
                memory.data[space.name, box.page.base + offset + i] = byte
        access = memory.transfer(cpu, 1, word)
        events.append(Accepted(core, 0, 0, word, access))

    for mode in receiver.isa["instructions"]:
        name = mode["id"]
        for form in mode.get("payloads", ()):
            key = f"{name}.{form['name']}"
            if name not in headers or key in excluded:
                continue
            sample, _ = wire_event(receiver.isa["instructions"], key, form, {})
            for offsets, register in zip(box.payloads, box.port.registers, strict=True):
                value = sample["registers"].get(register, 0)
                for offset in offsets:
                    value, part = divmod(value, 1 << box.word_bits)
                    transfer(box.store, offset, part)
            transfer(box.store, box.submit, headers[name])
            forms.append(key)
    for name in box.fences:
        fence = LaneFence.read(modes[name])
        events.append(Accepted(core, 0, 0, encode(cpu.modes, name, {}),
                               drained=fence.drains, flushed=fence.flush, acquired=fence.acquire))
    transfer(box.load, box.busy, next(k for k in box.busy_values if k))
    transfer(box.load, box.busy, 0)
    return tuple(events), forms


def _probe_posted(fabric: Fabric) -> Record:
    """A controlled full-bank queue and two consumers at opposite sides of visibility."""
    if not (queues := fabric.posted_writes) or not fabric.shared_store:
        return {}
    rows = fabric.receiver_storage()[fabric.shared_store]["rows"]
    width = rows // fabric.banks
    layout = RowLayout(rows, width)
    count = min(width, queues.depth, 32)
    # Exercise independent grants on the first and last bank, including a one-bank design.
    ranges = [(i, range(i * width, i * width + count)) for i in sorted({0, fabric.banks - 1})]
    writes = [RowWrite(cmd, row, i, count + i, 2 * count + i)
              for cmd, span in ranges for i, row in enumerate(span)]
    early = check_writes(queues, layout, ranges, writes, idle=count, use=count)
    late = check_writes(queues, layout, ranges, writes, idle=count, use=3 * count - 1)
    if early["status"] != "early_use" or late["status"] != "visible_at_use":
        raise ValueError("idle and visible rows were not distinguished")
    return {"posted_writes": {"scope": "synthetic_bank_trace", "depth": queues.depth,
                              "covered_depth": count, "immediate_use": early, "delayed_use": late}}


def qualify_mailbox(system: System, issuer: Design, receiver: Design) -> Record:
    if not system.fabric or not (box := system.fabric.mailbox):
        raise ValueError("expected a mailbox on this system")
    owner = system.component(system.fabric.issuer)
    core = next(i for i, c in enumerate(system.cores) if owner in c.components)
    events, expected = sample_frames(box, issuer, receiver, core=core)
    packets = observe(system, issuer, receiver, events)
    if expected != [f"{p['instruction']}.{p['form']}" for p in packets]:
        raise ValueError("recovered gateway packet forms differ from the source commands")
    return {**_probe_posted(system.fabric), "scope": "encoded_transport", "status": "checked_cpu", "forms": expected,
            "unavailable": dict(box.port.unavailable),
            "events": len(events), "issuer_sha256": issuer.sha256, "receiver_sha256": receiver.sha256,
            "local_base": box.page.base, "physical_base": box.page.prefix | box.page.base,
            "completion": "injected_fences_busy_then_idle", "receiver_executed": False,
            "trace_sha256": canonical_sha256([asdict(e) for e in events])}
