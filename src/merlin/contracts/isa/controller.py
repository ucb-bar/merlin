"""Complete hardware controller declarations from the encoded ISA and software mappings."""

from __future__ import annotations

from dataclasses import dataclass

from merlin.contracts.isa import pool_store
from merlin.contracts.isa.operands import InstructionCase, Tile, Value, references


def _expand(value, bank):
    if isinstance(value, dict):
        return {k: _expand(v, bank) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, bank) for v in value]
    return value.replace("{bank}", bank) if isinstance(value, str) else value


def _unique(values, what):
    first, *rest = values
    if any(v != first for v in rest):
        raise ValueError(f"ambiguous {what} across ISA cases")
    return first


def _tile(field, suffix):
    if not field.endswith(suffix):
        raise ValueError(f"{field} is not a local row")
    return field.removesuffix(suffix)


def _banked_load(cases, limits, bank, memories, suffix):
    """Compile a rectangular DMA from its host and local ports. Refuse mixed layouts."""
    def field(ref):
        if ref[0] == "this":
            return ref[1]
        if ref[0] == "last" and len(ref) == 4:
            return f"{bank}.{ref[-1]}"
        raise ValueError(f"unsupported banked operand {ref}")

    def condition(test):
        if test[0] in ("this", "last"):
            return field(test)
        if test[0] == "==" and type(test[2]) is int:
            return f"{field(test[1])} == {test[2]}"
        raise ValueError(f"unsupported transfer format selector {test}")

    def ports(case):
        src, = (p for p in case["reads"] if isinstance(p, dict))
        dst, = case["writes"]
        if src["memory"] != "host" or src["transposed"] or dst["transposed"]:
            raise ValueError("expected rectangular host load")
        return (field(src["at"]), field(src["stride"]), src["null_is_zero"],
                _tile(field(dst["at"]), suffix), field(dst["rows"]), field(dst["columns"]),
                field(dst["block_stride"]))

    address, stride, zero, tile, rows, columns, block = _unique(map(ports, cases), "transfer geometry")
    # Only distinguish formats when the selected case changes the physical width.
    widths = {}
    for case in cases:
        src, = (p for p in case["reads"] if isinstance(p, dict))
        dst, = case["writes"]
        fmt = src["format"] or memories[dst["memory"]]["format"]
        widths.setdefault(fmt, []).append(case)
    elements = []
    for fmt, variants in widths.items():
        if len(widths) == 1:
            elements.append({"format": fmt})
            break
        for case in variants:
            tests = [f"({condition(t)})" if truth else f"not ({condition(t)})" for t, truth in case["when"]]
            if not tests:
                raise ValueError("ambiguous transfer format")
            elements.append({"when": " and ".join(tests), "format": fmt})
    count = f"1 + ({rows} - 1) * ({stride} != 0)" if limits["broadcast_zero_stride"] else rows
    bound = f"{address} + (transfer_rows - 1) * {stride} + {columns} * element_bytes"
    host_guard = limits.get("host_requires", limits["requires"])
    read = {"values": {"transfer_rows": count}, "element_bytes": elements,
            "requires": f"{host_guard} and {rows} > 0 and {columns} > 0",
            "regions": [{"name": "operand tile", "address": address, "rows": "transfer_rows",
                         "row_stride": stride, "row_bytes": f"{columns} * element_bytes",
                         "requires": f"{bound} <= 1 << {limits['address_bits']}"}]}
    effect = {"writes": [tile], "block_stride": block,
              "requires": f"({limits['requires']}) and {block} >= {rows}",
              "copy_fields": [stride, *limits["copy_fields"]], "copy_when": limits["copy_when"]}
    if "window" in limits:
        effect["window"] = limits["window"]
    if any(c["writes"][0].get("accumulate", False) is not False for c in cases):
        if "accumulate_when" not in limits:
            raise ValueError("an accumulating transfer needs a read-modify-write condition")
        effect["accumulate_when"] = limits["accumulate_when"]
    if zero:
        read["when"] = f"{address} != 0"
        effect["copy_when"] = f"{address} != 0 and ({effect['copy_when']})"
    return effect, read


def controller_binding(doc, design, layouts):
    """Join each decoded instruction by encoding. Never guess an unobserved bank or role."""
    instructions = {i["id"]: i for i in design.isa["instructions"]}
    linked = {name: instructions[layout.spec]["payloads"] for name, layout in layouts.items() if layout.spec}
    selectors = {}
    for name, forms in linked.items():
        for form in forms:
            if bank := form.get("bank"):
                key = form["name"]
                if key in selectors:
                    raise ValueError(f"ambiguous configuration form {key}")
                selectors[key] = (name, bank)
    def resolve(ref):
        if ref[0] == "this":
            return ref[1]
        if ref[0] != "last" or len(ref) != 3:
            raise ValueError(f"unsupported operand {ref}")
        cmd, = [n for n, forms in linked.items() if any(f["name"] == ref[1] for f in forms)]
        prefix = f"{cmd}.{ref[1]}" if len(linked[cmd]) > 1 else cmd
        return f"{prefix}.{ref[2]}"

    writes = dict(doc.get("memory_writes", {}))
    loops = doc.get("hardware_loops", {})
    setup = {n for loop in loops.values() for n in loop["configured_by"]}
    weight_steps = {s["instruction"] for m in design.software["mappings"].values()
                    for s in m.get("stages", ()) if s["role"] == "load_weights"}
    effects = dict(doc.get("command_effects", {}))
    reads = dict(doc.get("memory_reads", {}))
    roles = {k: list(v) for k, v in doc.get("roles", {}).items()}
    explicit = {name for names in roles.values() for name in names}
    transfers = doc.get("transfer_limits", {})
    operations = doc.get("operation_effects", {})
    for name, forms in linked.items():
        if name in explicit:
            continue
        cases = [case for form in forms for case in form.get("cases", ())]
        ops = {case["op"] for case in cases}
        if name in loops:
            role = "compute"
        elif forms and all(f.get("availability") == "reserved" for f in forms):
            role = "control"
        elif name in setup:
            role = "config"
        elif layouts[name].spec in weight_steps:
            role = "move"
        elif ops == {"config"}:
            role = "config"
            effects.setdefault(name, {})
        elif any(isinstance(r, dict) and r.get("memory") == "host" for c in cases for r in c["reads"]):
            role = "load"
        elif any(isinstance(r, dict) and r.get("memory") == "host" for c in cases for r in c["writes"]):
            role = "store"
            if name in writes and name in effects:
                host = [p for case in cases for p in case["writes"] if p["memory"] == "host"]
                address = _unique([resolve(p["at"]) for p in host], "store address")
                stride = _unique([resolve(p["stride"]) for p in host], "store stride")
                regions = [{"address": address, "row_stride": stride, **r} for r in writes[name]["regions"]]
                writes[name] = pool_store.complete(dict(writes[name], regions=regions), cases, linked, resolve)
                source = _unique([resolve(c["reads"][0]["at"]) for c in cases], "store source")
                guard = pool_store.required([case["when"] for case in cases], resolve)
                writes[name]["requires"] = f"({writes[name].get('requires', '1')}) and ({guard})"
                effects[name] = dict(effects[name], reads=[_tile(source, doc["local_addresses"]["row"])],
                                     requires=f"({effects[name].get('requires', '1')}) and ({guard})")
        elif len(ops) == 1 and ops <= operations.keys():
            role = "compute"
            rule = operations[next(iter(ops))]
            suffix = doc["local_addresses"]["row"]
            lhs = _unique([c["reads"][0] for c in cases], "compute input")
            dest = _unique([c["writes"][0] for c in cases], "compute output")
            source = {"field": _tile(resolve(lhs["at"]), suffix), "row_stride": resolve(lhs["stride"])}
            if transpose := lhs["transposed"]:
                source["transposed"] = 1 if transpose is True else resolve(transpose)
            output = {"field": _tile(resolve(dest["at"]), suffix), "row_stride": resolve(dest["stride"])}
            inputs = [source, *rule.get("extra_reads", ())]
            accumulate = dest["accumulate"]
            if accumulate is not False:
                inputs.append(output if accumulate is True else {**output, "when": resolve(accumulate)})
            effects[name] = {"reads": inputs, "writes": [output], "requires": rule["requires"]}
        else:
            continue
        roles.setdefault(role, []).append(name)
        if len(forms) == 1 and (template := transfers.get(forms[0]["name"])):
            banks = {(ref[1], ref[2]) for ref in references(cases)
                     if len(ref) == 4 and ref[0] == "last" and ref[1] in selectors}
            if len(banks) != 1 or role != "load" or name in effects or name in reads:
                raise ValueError(f"{name}: expected a unique banked load")
            (form, index), = banks
            instruction, selector = selectors[form]
            bank = f"{instruction}.{form}.{selector}{index}"
            effects[name], reads[name] = _banked_load(cases, _expand(template, bank), bank,
                                                      design.software["memories"], doc["local_addresses"]["row"])
    return dict(doc, config_banks={f"{cmd}.{form}": key for form, (cmd, key) in selectors.items()},
                roles=roles, command_effects=effects, memory_reads=reads, memory_writes=writes)


@dataclass(frozen=True)
class ImmediateScan:
    selector: str
    immediate: str
    count: str
    addresses: tuple[str, str]
    effect: dict
    guards: dict


def immediate_rows(cases: list[InstructionCase], *, memories: dict, row_width: str, selector: str, disabled: str,
                   formats: set[str], operations: set[str]) -> ImmediateScan:
    """Derive row effects and selector values for scalar-immediate vector instructions.

    Accept an ISA case only when its positive selector implies every other
    selector test, the mode is disabled, and all cases use the same row ports.
    """
    def region(tile):
        if (not isinstance(tile, Tile) or tile.format not in formats or tile.memory not in memories
                or any(x is not False for x in (tile.transposed, tile.accumulate, tile.aligned, tile.null_is_zero))
                or any(x is not None for x in (tile.columns, tile.stride, tile.block_stride, tile.copy, tile.through))
                or not isinstance(tile.at, Value) or not isinstance(tile.rows, Value)):
            raise ValueError("unsupported immediate row layout")
        return dict(memory=memories[tile.memory], row=tile.at.field(), rows=tile.rows.field(), columns=row_width)

    choices, signatures = [], []
    for case in cases:
        (op, operands, dest), = case.writes
        source, scalar = operands
        if op not in operations or not isinstance(source, Tile) or not isinstance(scalar, Value):
            raise ValueError("unsupported immediate operation")
        read, write = region(source), region(dest)
        scan = ["forward_rows", ["this", read["row"]], ["this", write["row"]], ["this", read["rows"]]]
        tests, guarded = [], False
        capacity = None
        for expr, truth in case.tests:
            if expr == ["this", disabled] and truth is False:
                guarded = True
            elif (len(expr) == 5 and expr[:4] == scan
                  and type(expr[4]) is int and expr[4] > 0 and truth is True and capacity is None):
                capacity = expr[4]
            elif (len(expr) == 3 and expr[0] == "==" and expr[1] == ["this", selector]
                  and type(expr[2]) is int and type(truth) is bool):
                tests.append((expr[2], truth))
            else:
                raise ValueError("unsupported immediate guard")
        code, = [value for value, truth in tests if truth]
        if not guarded or code in choices or (code, False) in tests:
            raise ValueError("ambiguous or missing immediate guard")
        choices.append(code)
        if source.format != dest.format or read["rows"] != write["rows"]:
            raise ValueError("inconsistent immediate row transfer")
        signatures.append((read, write, scalar.field(), capacity))
    if not choices:
        raise ValueError("missing immediate operation")
    read, write, immediate, capacity = _unique(signatures, "immediate row operands")
    condition = " or ".join(f"{selector} == {code}" for code in choices)
    requires = f"not {disabled} and ({condition})"
    if capacity is not None:
        requires += f" and forward_rows({read['row']}, {write['row']}, {read['rows']}, {capacity})"
    effect = dict(requires=requires, reads=[read], writes=[write])
    return ImmediateScan(selector, immediate, read["rows"], (read["row"], write["row"]), effect,
                         {selector: choices, disabled: [0]})
