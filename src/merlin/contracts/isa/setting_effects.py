"""Effects that advance issue or supply an operand setting from addressable local bytes."""

from .operands import commands, is_setting, references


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


def schedule(isa, commands_in_order, *, interlocked=False):
    """Earliest issue under the declared setting dependencies. Other device resources are outside this model."""
    forms = {key: (name, form) for key, name, _, form in commands(isa)}
    ready, available, cycle = {}, {}, 0
    for key, args in commands_in_order:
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
        if required > cycle and not interlocked:
            raise ValueError(f"{key}: issue at {cycle} before ready at {required}")
        issue = max(cycle, required)
        if destination:
            ready[destination] = issue + rule.get("latency", 1)
        available[key] = issue + rule.get("interval", 1)
        yield dict(instruction=key, issue=issue, stalls=issue-cycle)
        cycle = issue + 1 + (args[rule["count"]] if rule.get("kind") == "issue_gap" else 0)
