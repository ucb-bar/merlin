"""Minimum issue distances for settings, local registers and explicit delays."""

from .operands import commands, is_setting, references, tiles


def validate(isa, memories):
    forms = {name: (fields, form) for _, name, fields, form in commands(isa)}
    acquisitions = set()
    for name, (fields, form) in forms.items():
        if not (rule := form.get("issue_effect")):
            continue
        if rule["kind"] == "issue_gap":
            if rule["count"] not in fields:
                raise ValueError(f"{name}: unknown delay count")
        elif rule["kind"] == "clear_flag":
            if not isinstance(rule["flag"], str) or not rule["flag"]:
                raise ValueError(f"{name}: expected a mode flag")
        elif rule["kind"] == "load_plane":
            inputs = {rule[k] for k in ("selector", "base", "width", "pitch", "rows", "start", "gated")}
            if (not inputs <= fields or not rule["planes"] or len(set(rule["planes"])) != len(rule["planes"])
                    or not 0 < rule["alignment"] <= rule["capacity"]):
                raise ValueError(f"{name}: invalid plane layout")
            if acquire := rule.get("acquire"):
                target = forms.get(acquire["setting"])
                names = {acquire["enabled"], acquire["wait"], *acquire["selectors"], *acquire["unsupported"]}
                names.update(s for s in acquire["resident"] if s is not None)
                if (acquire["setting"] in acquisitions or not target or not is_setting(target[1]) or not names <= target[0]
                        or len(acquire["selectors"]) != len(rule["planes"])
                        or len(acquire["resident"]) != len(rule["planes"])
                        or type(rule["banks"]) is not int or rule["banks"] < 1
                        or rule["capacity"] % (rule["banks"] * rule["alignment"])):
                    raise ValueError(f"{name}: invalid plane acquisition")
                acquisitions.add(acquire["setting"])
        elif rule["kind"] == "load_setting":
            inputs = {rule[k] for k in ("base", "offset", "selector")}
            dest = forms.get(rule["setting"])
            if (not inputs <= fields or rule["memory"] not in memories or not dest
                    or not is_setting(dest[1]) or not dest[1].get("bank") or rule["field"] not in dest[0]
                    or any(type(rule[k]) is not int or rule[k] <= 0
                           for k in ("alignment", "address_bits", "bytes", "latency", "interval"))
                    or rule["bytes"] > rule["alignment"]):
                raise ValueError(f"{name}: invalid local setting load")
        else:
            raise ValueError(f"{name}: unsupported issue effect")


def address(rule, fields):
    raw = fields[rule["base"]] + fields[rule["offset"]]
    return (raw % (1 << rule["address_bits"])) // rule["alignment"] * rule["alignment"]


def _registers(isa, forms, holds):
    """Bind operands of timed files, including consumers that declare no hold of their own."""
    timed = {r["register_file"] for key, fields in holds.items()
             for r in forms[key][1]["register_operands"] if r["field"] in fields}
    for key, (_, form) in forms.items():
        for operand in form.get("register_operands", ()):
            bank, field = operand["register_file"], operand["field"]
            if bank not in timed:
                continue
            # A file may have a separate copy on each unit. Its selector belongs to the tile.
            copies = [t.get("copy") for t in tiles(form) if t["memory"] == bank and t["at"] == ["this", field]]
            copy = copies[0] if copies else None
            if any(c != copy for c in copies) or copy is not None and (
                    not isinstance(copy, list) or len(copy) != 2 or copy[0] != "this"):
                raise ValueError(f"{key}: expected one register copy selector for {field}")
            selector = copy[1] if copy else None
            yield key, (operand, isa["state"][bank], selector, holds.get(key, {}).get(field, 0))


def schedule(isa, commands_in_order, *, interlocked=False, timing=None, steps=None):
    """Earliest issue under declared holds. A wait earns no speculative DMA stalls.

    Steps are dynamic instruction positions, including scalar work between device commands.
    Completion, queue occupancy and port conflicts remain separate checks.
    """
    forms = {key: (name, form) for key, name, _, form in commands(isa)}
    timing = timing or {}
    period, transfers = timing.get("issue_period", 1), timing.get("transfers", {})
    operands = {}
    for key, operand in _registers(isa, forms, timing.get("register_holds", {})):
        operands.setdefault(key, []).append(operand)
    reads, writes, ready, available = {}, {}, {}, {}
    cycle, previous = 0, 0
    ordered = enumerate(commands_in_order) if steps is None else zip(steps, commands_in_order, strict=True)
    for step, (key, args) in ordered:
        if type(step) is not int or step < previous:
            raise ValueError("expected increasing instruction positions")
        cycle += (step - previous) * period
        previous = step + 1
        name, form = forms[key]
        rule = form.get("issue_effect", {})
        required = available.get(key, 0)
        for ref in references(form.get("cases", [])):
            if ref[0] == "last" and len(ref) == 4:
                bank = args[ref[2]] if isinstance(ref[2], str) else ref[2]
                required = max(required, ready.get((ref[1], bank), 0))
        destination = None
        if rule.get("kind") == "load_setting":
            destination = rule["setting"], args[rule["selector"]]
        elif is_setting(form) and form.get("bank"):
            destination = name, args[form["bank"]]
        if destination:
            required = max(required, ready.get(destination, 0))
        reservations = []
        for operand, state, selector, duration in operands.get(key, ()):
            first = args[operand["field"]]
            if type(first) is not int or not 0 <= first < state["count"]:
                raise ValueError(f"{key}: invalid register index for {operand['field']}")
            if operand.get("hardwired_zero") and first == 0:
                continue
            copy = form.get("fixed", {}).get(selector, args.get(selector))
            if selector and copy is None:
                raise ValueError(f"{key}: unknown register copy")
            if not state["wraps"] and first + operand["span"] > state["count"]:
                raise ValueError(f"{key}: register group crosses the storage boundary")
            writing = operand["access"] != "read"
            for index in range(first, first + operand["span"]):
                register = operand["register_file"], copy, index % state["count"]
                required = max(required, writes.get(register, 0))
                if writing and operand["wait_for_readers"]:
                    required = max(required, reads.get(register, 0))
                if duration:
                    reservations.append((writes if writing else reads, register, duration))
        if required > cycle and not interlocked:
            raise ValueError(f"{key}: issue at {cycle} before ready at {required}")
        issue = max(cycle, required)
        if destination:
            ready[destination] = issue + rule.get("latency", 1)
        for table, register, duration in reservations:
            table[register] = max(table.get(register, 0), issue + duration)
        available[key] = issue + max(rule.get("interval", 1), transfers.get(key, 1))
        yield dict(instruction=key, issue=issue, stalls=issue-cycle)
        cycle = issue + period + (args[rule["count"]] if rule.get("kind") == "issue_gap" else 0)
