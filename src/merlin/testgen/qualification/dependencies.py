"""Observable producer/consumer chains for register-backed, explicitly issued designs."""

from merlin.contracts.isa.operands import references
from merlin.testgen.workload.study_geometry import connected_lanes
from merlin.verification.command_cases import Commands

from .native import delay


def _move(isa, memory, local, other, *, out, size=None):
    """Bind a whole register or a contiguous host span using the declared copy path."""
    path = isa.mover_for(memory, out=out)
    if not path:
        raise ValueError(f"missing transfer path for {memory}")
    draft, near, far = path
    draft.place(near, local)
    if size is None:
        draft.place(far, other)
    else:
        limits = isa.mover["store" if out else "load"]
        if (far["memory"] != "host" or far["rows"] != 1 or size > limits["max_row_bytes"]
                or size % limits["size_multiple"] or other % limits["address_multiple"]):
            raise ValueError("expected a contiguous host move")
        draft.assign(far["at"], other)
        draft.assign(far["columns"], size)
    return list(draft.commands())


def _chain(design, isa, mapping, consumer, high, host):
    stages = {s["role"]: s["instruction"] for s in mapping["stages"]}
    if not {"load_weights", "first_product", "readout"} <= stages.keys():
        raise ValueError("expected a product with explicit weight load and readout")
    load, product, readout = (stages[role] for role in ("load_weights", "first_product", "readout"))
    bank = mapping["operand_storage"]
    registers = design.isa["state"][bank]
    width = design.memory(bank)["address_unit"]["bytes"]
    paths = [isa.mover_for(bank, out=out) for out in (False, True)]
    if not all(paths) or paths[0][2]["memory"] != paths[1][2]["memory"]:
        raise ValueError("expected a shared staging memory")
    local = paths[0][2]["memory"]
    stride, excess = divmod(width, design.memory(local)["row_bytes"])
    if excess or not stride:
        raise ValueError("a register must occupy whole staging rows")

    def bind(key, *, source=None, destination=None):
        values = {}
        for reg in isa.forms[key]["register_operands"]:
            field, file = reg["field"], reg["register_file"]
            if file == bank:
                values[field] = source if reg["access"] == "read" else destination
            else:
                values[field] = design.isa["state"][file]["count"] - 1 if high else 0
        if values.keys() != isa.fields[key] or None in values.values():
            raise ValueError(f"{key}: expected a register-only form")
        return key, values

    # Keep distinct copies of the product and the lane result for independent readback.
    dest, = [r for r in isa.forms[readout]["register_operands"] if r["register_file"] == bank]
    span = dest["span"]
    if any(r["span"] != span or r["register_file"] != bank for r in isa.forms[consumer]["register_operands"]):
        raise ValueError("expected a shape-preserving register consumer")
    groups = [i for i in range(0, registers["count"] - span + 1, span) if i >= 2]
    if len(groups) < 2:
        raise ValueError("insufficient registers for two inputs and two readbacks")
    pair, out = (groups[-1], groups[-2]) if high else groups[:2]
    steps = [_move(isa, local, 0, host, out=False, size=2 * width)]
    for reg in (0, 1):
        steps.append(_move(isa, bank, reg * registers["rows"], reg * stride, out=False))
    steps.append([bind(load, source=1), bind(product, source=0), bind(readout, destination=pair),
                  bind(consumer, source=pair, destination=out)])
    for block, base in ((2 + span, out), (2, pair)):
        for i in range(span):
            steps.append(_move(isa, bank, (base + i) * registers["rows"], (block + i) * stride, out=True))
    # Drain the final local store before reading it back through the host transfer.
    store = steps[-1][-1][0]
    steps.append([delay(design.isa, design.software["timing"]["transfers"][store])])
    steps.append(_move(isa, local, 2 * stride, host + 2 * width, out=True, size=2 * span * width))
    return steps


def matrix_chains(design, host, *, high=False):
    """One tile, then a timed lane reading that tile on every declared input."""
    timing = design.software.get("timing", {})
    holds = timing.get("register_holds", {})
    if not holds:
        return
    for name, mapping in design.software["mappings"].items():
        if mapping["operation"] != "matmul" or mapping["operand_storage"] not in design.isa.get("state", {}):
            continue
        for lane, record, rule in connected_lanes(design, name):
            consumer = record.get("instruction", {}).get("id")
            if consumer in holds and rule.get("output", rule["format"]) == rule["format"]:
                yield name, lane, _chain(design, Commands(design), mapping, consumer, high, host)


def setting_chains(design, consumer, *, previous, address):
    """Seed an old value and load a new one before a declared reader at either bank limit."""
    isa = Commands(design)
    name, fields = consumer
    for mode in design.isa["instructions"]:
        effect = mode.get("issue_effect", {})
        if effect.get("kind") != "load_setting":
            continue
        setting, field = effect["setting"], effect["field"]
        for ref in references(isa.forms[name]["cases"]):
            if len(ref) != 4 or ref[:2] != ["last", setting] or ref[-1] != field or not isinstance(ref[2], str):
                continue
            selector = isa.forms[setting]["bank"]
            for bank in sorted({0, isa.limits[setting][selector]}):
                yield [(setting, {selector: bank, field: previous}),
                       (mode["id"], {effect["selector"]: bank, effect["base"]: address, effect["offset"]: 0}),
                       (name, {**fields, ref[2]: bank})]
