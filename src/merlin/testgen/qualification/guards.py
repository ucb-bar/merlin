"""Synthesize and replay ISA case predicates. These are decoder tests, never host memory accesses."""

from collections.abc import Sequence

from merlin.contracts.isa.encoding import decode, decode_payload, encode, encode_payload
from merlin.contracts.isa.operands import commands, references, satisfy
from merlin.contracts.views import Record


def _fields(layout: Sequence[Record], wanted: dict[str, int]) -> dict[str, int]:
    result = {}
    for field in layout:
        name = field["name"]
        step = field.get("step", 1)
        first = -(-field.get("minimum", 0) // step) * step
        result[name] = wanted.get(name, first)
    return result


def wire_event(
    modes: Sequence[Record], key: str, form: Record, wanted: dict[str, int],
) -> tuple[Record, dict[str, int]]:
    """Return only values reconstructed from the wire, including fixed fields."""
    instruction = key.split(".")[0]
    mode = next(m for m in modes if m["id"] == instruction)
    args = _fields(mode["operands"], {} if "registers" in form else wanted)
    word = encode(modes, instruction, args)
    _, values = decode(modes, word)
    event: Record = {"form": key, "word": word}
    if "registers" in form:
        payload = {reg["register"]: _fields(reg["fields"], wanted) for reg in form["registers"]}
        if selector := form.get("selector"):
            payload[selector["register"]][selector["field"]] = selector["value"]
        event["registers"] = encode_payload(mode, form["name"], payload)
        _, registers = decode_payload(mode, event["registers"])
        values = {k: v for fields in registers.values() for k, v in fields.items()}
    else:
        values.update(mode.get("fixed", {}))
        for domain in mode["operand_domains"]:
            # A zero split immediate represents zero for either signedness and any step.
            if all(values[k] == 0 for k in domain["fields"]) and domain["minimum"] <= 0 <= domain["maximum"]:
                values[domain["name"]] = 0
    if any(values.get(k) != v for k, v in wanted.items()):
        raise ValueError(f"{key} cannot represent the requested fields")
    return event, values


def _matches(case, context):
    # satisfy can assign unbound operands. Replay only accepts concrete, decoded field values.
    for ref in references(case["when"]):
        if ref[-1] not in context.get(tuple(ref[1:-1]), {}):
            raise ValueError(f"unbound predicate field {ref}")
    return satisfy(case, context)


def _witness(modes, settings, key, form, case, negative):
    requested = {(): {}}
    if not satisfy(case, requested):
        raise ValueError("no assignment found for this predicate")
    events, decoded = [], {}
    refs = dict.fromkeys(tuple(r[1:-1]) for r in references(case) if r[0] == "last")
    for ref in refs:
        writers = settings.get(ref[0], [])
        if len(writers) != 1:
            raise ValueError(f"expected a unique writer for {ref}")
        writer, setting = writers[0]
        fields = requested.get(ref, {}).copy()
        if setting.get("bank"):
            fields[setting["bank"]] = requested[()].get(ref[1], 0) if isinstance(ref[1], str) else ref[1]
        for rule in setting["cases"]:
            candidate = {(): fields.copy()}
            if rule["op"] != "config" or "updates" in rule or not satisfy(rule, candidate) or len(candidate) != 1:
                continue
            event, values = wire_event(modes, writer, setting, candidate[()])
            if _matches(rule, {(): values}):
                decoded[ref] = values
                events.append(event)
                break
        else:
            raise ValueError(f"no simple setting for {ref}")
    event, decoded[()] = wire_event(modes, key, form, requested[()])
    if not _matches(case, decoded):
        raise ValueError("decoded fields missed the requested predicate")
    if not negative and any(_matches(other, decoded) for other in form.get("forbidden", ())):
        raise ValueError("decoded example also triggers a forbidden predicate")
    return [*events, event]


def generate(isa):
    """Keep uncovered, forbidden and undescribed cases in the same denominator."""
    forms = list(commands(isa))
    settings = {}
    for key, name, _, form in forms:
        if any(c["op"] == "config" for c in form.get("cases", ())):
            settings.setdefault(name, []).append((key, form))
    for key, _, _, form in forms:
        for kind in ("cases", "forbidden"):
            for index, case in enumerate(form.get(kind, ())):
                row = {"form": key, "kind": kind, "index": index, "operation": case.get("op"),
                       "reason": case.get("why")}
                try:
                    events = _witness(isa["instructions"], settings, key, form, case, kind == "forbidden")
                    row.update(status="matched", events=events)
                except ValueError as error:
                    row.update(status="blocked", blocker=str(error))
                yield row
