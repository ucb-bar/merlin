"""Check that scheduled MLIR puts each launch between the two handoffs its system declares."""

from hashlib import sha256

from xdsl.dialects.bufferization import Bufferization
from xdsl.dialects.builtin import IntegerAttr, StringAttr, i32
from xdsl.ir import Operation
from xdsl.utils.exceptions import ParseError, VerifyException

from merlin.contracts.hardware.components import System
from merlin.contracts.hardware.divergence import Warp
from merlin.contracts.views import Record

from .handoff_flow import op_name, sequences
from .reference import parse


def _integer(op: Operation, key: str) -> int:
    attr = op.attributes.get(key)
    if not isinstance(attr, IntegerAttr) or attr.type != i32:
        raise ValueError(f"missing integer {key} on {op_name(op)}")
    return attr.value.data


def _string(op: Operation, key: str) -> str:
    attr = op.attributes.get(key)
    if not isinstance(attr, StringAttr) or not attr.data:
        raise ValueError(f"missing string {key} on {op_name(op)}")
    return attr.data


def check_collectives(system: System, text: str) -> Record:
    """Check a single launch bracketed by two declared handoffs, independently at every site."""
    fabric = system.fabric
    if not fabric or not (rule := fabric.collective) or not system.coordinator:
        raise ValueError("system has no collective profile")
    try:
        module = parse(text, dialects=(Bufferization,))
        module.verify()
    except (ParseError, VerifyException) as error:
        raise ValueError(f"invalid handoff MLIR: {error}") from error
    key = system.coordinator + ".profile"
    if _string(module, key) != rule.profile or _string(module, key + "_sha256") != rule.sha256:
        raise ValueError("collective profile mismatch")
    issuer = system.component(fabric.issuer)
    callback = issuer.callback
    if not callback:
        raise ValueError("missing launch signature")
    family = dict(issuer.families).get(callback.engine)
    if not isinstance(family, Warp) or not (limits := family.block):
        raise ValueError("missing warp geometry")
    copies = sum(issuer in core.components for core in system.cores)
    if copies > 1 and limits.barrier_scope != "cluster":
        raise ValueError("core-local counters cannot synchronize a cluster")
    encoded = dict(issuer.barriers)[rule.instruction]
    slots = encoded.slots or limits.barrier_ids
    dialect = {backend.role: backend.target for backend in system.backends}
    local = dialect[fabric.issuer]
    handoffs = [h for h in fabric.handoffs if h.destination == fabric.issuer]
    if len(handoffs) != 1:
        raise ValueError("expected a single declared producer")
    inbound, = handoffs
    outbound = next((h for h in fabric.handoffs if (h.source, h.destination) ==
                     (fabric.issuer, inbound.source)), None)
    if (not outbound or len(inbound.events) < 3 or len(outbound.events) < 2
            or inbound.events[-1] != callback.launch or outbound.events[0] != callback.launch):
        raise ValueError("handoffs must meet at the launch")
    start, wait, *before = inbound.events
    remote = dialect[inbound.source]
    expected = [f"{remote}.{start}", f"{remote}.{wait}"]
    expected += [f"{local}.{e}" for e in (*before, *outbound.events[1:-1])]
    expected.append(rule.consumer)
    barrier = f"{local}.{callback.barrier}"
    launch = f"{local}.{callback.launch}"
    if expected.count(barrier) != 2 or expected.count(launch) != 1:
        raise ValueError("expected two barriers and a single launch")
    evidence: list[Record] = []
    seen: set[tuple[Operation, ...]] = set()
    checked = 0
    anchors = {expected[0], expected[1], launch, barrier}
    for function, segment in sequences(module, expected, anchors):
        site = _string(segment[0], rule.site)
        if site != _string(segment[1], rule.site):
            raise ValueError("completion wait belongs to a different site")
        warps = _integer(segment[expected.index(launch)], rule.warps_per_core)
        limits.check(warps)
        total = copies * warps
        for step in segment:
            if op_name(step) == barrier:
                if not 0 <= _integer(step, rule.slot) < slots:
                    raise ValueError(f"invalid barrier slot for {rule.instruction}, expected 0 through {slots - 1}")
                if total > limits.max_participants or _integer(step, rule.participants) != total:
                    raise ValueError(f"expected {total} participating warps")
        checked += 1
        identity = segment[0], segment[expected.index(launch)], segment[-1]
        if identity in seen:
            continue
        seen.add(identity)
        evidence.append({"function": function.sym_name.data, "site": site, "cores": copies,
                         "warps_per_core": warps, "participants": total})
    return {"mlir_sha256": sha256(text.encode()).hexdigest(), "sites": evidence, "checked_sequences": checked,
            "scope": "reachable control-flow paths and declared occupancy", "buffer_identity_verified": False,
            "barrier": {"instruction": rule.instruction, "scope": limits.barrier_scope,
                        "physical_slots": limits.barrier_ids, "portable_slots": slots},
            "device_executed": False}
