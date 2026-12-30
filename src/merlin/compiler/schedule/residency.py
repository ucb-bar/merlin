"""Verify a storage lifetime projected from target-qualified effects."""

from dataclasses import dataclass
from struct import iter_unpack

from merlin.common.digest import sha256_bytes
from merlin.compiler.semantic.allocation_types import CandidateGraph, StorageBank, Value
from merlin.compiler.semantic.search.allocation import check_assignment
from merlin.contracts.isa.encoding import decode
from merlin.contracts.isa.policy import forbidden


@dataclass(frozen=True)
class StorageEffect:
    """One read or write in a target's canonical backing address units.

    For a retained read, the target must bind its graph operation and SSA
    value. For a write, completed_before establishes visibility. For a
    read it establishes release. Opaque writes can omit value.
    """

    issue: int
    mode: str
    start: int
    extent: int
    operation: int | None = None
    value: int | None = None
    completed_before: int | None = None
    port: int | None = None

    def __post_init__(self):
        if (self.mode not in ("read", "write")
                or any(type(field) is not int for field in (self.issue, self.start, self.extent))
                or min(self.issue, self.start) < 0 or self.extent <= 0):
            raise ValueError("storage effect requires an ordered, positive physical interval")
        for index in (self.operation, self.value, self.port):
            if index is not None and (type(index) is not int or index < 0):
                raise ValueError("storage effect indices must be nonnegative integers")
        if self.completed_before is not None and (
            type(self.completed_before) is not int or self.completed_before <= self.issue
        ):
            raise ValueError("completion must follow issue")


def _check_window(window, effects):
    issues = tuple(effect.issue for effect in effects)
    if tuple(sorted(set(issues))) != issues:
        raise ValueError("storage effects must be strictly ordered")
    for effect in effects:
        if (effect.start < window.start or effect.start % window.alignment
                or effect.start + effect.extent > window.capacity):
            raise ValueError("storage effect exceeds the qualified physical window")


def verify_group_storage(schedule, group, window: StorageBank, effects: tuple[StorageEffect, ...], *, extents):
    """Check whole-value private edges in one backing store against a projected trace.

    The target supplies exhaustive physical effects and exact representation
    sizes in the bank's units. This proves ordering and ownership only.
    Split ranges and values spanning multiple banks need separate proofs.
    """
    from merlin.compiler.schedule.program import group_ports

    required = group_ports(schedule, group)["required_lifetimes"]
    if not required or set(extents) != {row["value"] for row in required}:
        raise ValueError("each private value needs its own qualified extent")
    _check_window(window, effects)
    proofs = []
    for row in required:
        value = row["value"]
        extent = extents[value]
        if type(extent) is not int or extent <= 0:
            raise ValueError("a private value needs a positive extent")
        writes = [event for event in effects if event.value == value and event.mode == "write"]
        reads = [event for event in effects if event.value == value and event.mode == "read"]
        if len(writes) != 1 or [writes[0].operation, writes[0].port] != row["producer"]:
            raise ValueError("private write must match its unique producer and result port")
        writer, = writes
        if (any(r.operation is None or r.port is None for r in reads)
                or sorted([r.operation, r.port] for r in reads) != sorted(row["readers"])):
            raise ValueError("private reads must cover every consumer operand exactly once")
        if any((event.start, event.extent) != (writer.start, extent) for event in (writer, *reads)):
            raise ValueError("private operands must use the complete physical interval")
        if writer.completed_before is None or writer.completed_before > reads[0].issue:
            raise ValueError("private result is not ready before its first read")
        if any(r.completed_before is None for r in reads):
            raise ValueError("private reuse requires every reader's completion")
        release = max(r.completed_before for r in reads)
        for event in effects:
            if (event.value == value or event.start >= writer.start + extent
                    or event.start + event.extent <= writer.start or event.issue >= release):
                continue
            if event.completed_before is None or event.completed_before > writer.issue:
                raise ValueError("private storage aliases an outstanding access")
        proofs.append({**row, "start": writer.start, "extent": extent,
                       "ready": writer.completed_before, "release": release})
    return {"schedule_sha256": schedule.sha256, "path": list(group.path),
            "window": window.record(), "lifetimes": proofs}


def verify_retained_reads(schedule, request_id: str, window: StorageBank, effects: tuple[StorageEffect, ...]) -> dict:
    """Check both graph readers see one generation in a qualified target window.

    Only immutable-weight requests have a read-to-read witness here. The
    target owns the exhaustive projection of reads and writes to this window,
    the logical-to-physical representation, and the visibility semantics.
    This check is independent of the target's choice of addresses.
    """
    requests = {row["id"]: row for row in schedule.record()["residency_requests"]}
    request = requests.get(request_id)
    if request is None or request["kind"] != "retain_weight":
        raise ValueError("expected an admitted immutable-weight residency request")
    _check_window(window, effects)
    value = request["value"]
    reads = [[effect for effect in effects if effect.mode == "read" and effect.value == value
              and effect.operation == request[operation]]
             for operation in ("producer_operation", "consumer_operation")]
    if any(len(port) != 1 for port in reads):
        raise ValueError("retention needs exactly one bound read per endpoint")
    (first,), (second,) = reads
    if (first.start, first.extent) != (second.start, second.extent) or first.issue >= second.issue:
        raise ValueError("endpoints do not read the same ordered physical interval")

    writes = [effect for effect in effects if effect.mode == "write" and effect.issue < first.issue
              and effect.start < first.start + first.extent and effect.start + effect.extent > first.start]
    if not writes:
        raise ValueError("retained read has no reaching write")
    writer = writes[-1]
    if (writer.value != value or writer.start != first.start or writer.extent != first.extent
            or writer.completed_before is None or writer.completed_before > first.issue):
        raise ValueError("reaching write does not establish the complete visible retained value")

    # Project the write, all possible later clobbers, and both reads to the
    # existing serial allocation checker. Its independent physical
    # interference check catches both exact and partial overwrites.
    projected = [Value(0, "retained", window.name, writer.extent, (), None, "instruction")]
    addresses = {0: writer.start}
    for effect in effects:
        if not writer.issue < effect.issue <= second.issue:
            continue
        position = len(projected)
        if effect.mode == "write":
            projected.append(Value(position, "write", window.name, effect.extent, (), None, "instruction"))
            addresses[position] = effect.start
        elif effect in (first, second):
            projected.append(Value(position, "read", window.name, 0, (0,), None, "event"))
            addresses[position] = 0
    graph = CandidateGraph(tuple(projected), ())
    ok, reason = check_assignment(graph, tuple(addresses), addresses, (window,))
    if not ok:
        raise ValueError(f"retained read loses its physical lifetime: {reason}")
    return {"request": request_id, "schedule_sha256": schedule.sha256, "value": value, "window": window.record(),
            "write": writer.issue, "reads": [first.issue, second.issue], "start": first.start, "extent": first.extent}



def verify_ordered_weight_slots(schedule, design, mapping: str, image: bytes, *, visibility: str) -> list[dict]:
    """Verify a declared, isolated weight-slot stream against a homogeneous program.

    The caller qualifies issue-to-use visibility and that the mapping owns
    its slot namespace in this image. ISA register effects identify all
    writes by this mapping. Ambiguous slots or modeled effects are refused.
    This first adapter accepts no other compute mapping or host region.
    """
    if not isinstance(visibility, str) or not visibility.strip():
        raise ValueError("weight-slot proof requires qualified target visibility")
    program = schedule.record()
    steps = program["steps"]
    if (not steps or any(step.get("unit") != design.name or step.get("mapping") != mapping for step in steps)
            or not image or len(image) % 4):
        raise ValueError("weight-slot proof requires one isolated homogeneous device region and 32-bit words")
    requests = {item["consumer_operation"]: item for item in program["residency_requests"]
                if item["kind"] == "retain_weight"}
    table = design.software["mappings"][mapping]
    weight_slots = table.get("weight_slots")
    if type(weight_slots) is not int or weight_slots <= 0:
        raise ValueError("mapping has no declared weight-slot capacity")
    stages = {stage["role"]: stage for stage in table["stages"]}

    def binding(role):
        stage = stages.get(role, {})
        fields = [control["field"] for control in stage.get("controls", ()) if control["selector"] == "weight_slot"]
        if len(fields) != 1:
            raise ValueError(f"mapping has no unique {role} weight-slot control")
        return stage["instruction"], fields[0]

    push, push_field = binding("load_weights")
    first, first_field = binding("first_product")
    continuation, continuation_field = binding("next_product")
    product_ports = {first: first_field, continuation: continuation_field}
    all_instructions = {item["id"]: item for item in design.isa["instructions"]}
    slots = [r["register_file"] for r in all_instructions[push].get("register_operands", ())
             if r["field"] == push_field and r["access"] == "write" and r["span"] == 1]
    if len(slots) != 1:
        raise ValueError("weight push does not declare one uniquely identified write slot")
    register_file, = slots
    writers = {name for name, spec in all_instructions.items() if any(
        item["register_file"] == register_file and "write" in item["access"] for item in spec.get("register_operands", ())
    )}
    readers = set(product_ports)
    for name, field in product_ports.items():
        if not any(item["field"] == field and item["register_file"] == register_file
                   and item["access"] == "read" and item["span"] == 1
                   for item in all_instructions[name]["register_operands"]):
            raise ValueError("product slot control is not a declared read of the weight slot")
    namespace = f"{design.name}.{mapping}.{register_file}"
    window = StorageBank(namespace, namespace, weight_slots, "slot")
    raw = all_instructions.values()
    disallowed = forbidden(design)
    effects, latest = [], {}
    first_reads = {}
    current = 0
    for issue, (word,) in enumerate(iter_unpack("<I", image)):
        name, values = decode(raw, word)
        if name in disallowed:
            raise ValueError(f"forbidden instruction {name} in the retained-weight image")
        if name == push:
            slot = values[push_field]
            write = StorageEffect(issue, "write", slot, 1, completed_before=issue + 1)
            latest[slot] = len(effects)
            effects.append(write)
        elif name in writers:
            raise ValueError(f"unqualified write to the weight slot namespace at word {issue}")
        elif name in readers:
            if current >= len(steps):
                raise ValueError("binary executes more products than the scheduled region")
            slot = values[product_ports[name]]
            step = steps[current]
            if len(step["inputs"]) not in (2, 3) or name != (first if len(step["inputs"]) == 2 else continuation):
                raise ValueError("observed first or continuing product disagrees with the scheduled source")
            value = step["inputs"][1]
            write_index = latest.get(slot)
            if write_index is None:
                raise ValueError("observed weight slot read has no previous write")
            previous = effects[write_index]
            if previous.value is None:
                effects[write_index] = StorageEffect(previous.issue, "write", slot, 1, value=value,
                                                    completed_before=previous.completed_before)
            elif (previous.value != value or step["operation"] not in requests
                  or requests[step["operation"]]["producer_operation"] != first_reads.get(write_index)):
                raise ValueError("observed a weight read from an unselected slot generation")
            first_reads[write_index] = step["operation"]
            effects.append(StorageEffect(issue, "read", slot, 1, operation=step["operation"], value=value))
            current += 1
    if current != len(steps):
        raise ValueError("binary products do not cover every scheduled region step")
    if any(effect.mode == "write" and effect.value is None for effect in effects):
        raise ValueError("image includes a weight-slot write with no bound consumer")
    reports = [verify_retained_reads(schedule, request["id"], window, tuple(effects)) for request in requests.values()]
    return [report | {"image_sha256": sha256_bytes(image), "visibility": visibility} for report in reports]
