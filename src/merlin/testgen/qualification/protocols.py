"""Check unused bit positions and controller transitions on encoded, non-executing examples."""

from merlin.contracts.isa.encoding import ReservedBitsError, decode, decode_payload, encode, unnamed
from merlin.contracts.isa.transitions import Controllers


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def _probe(layout, raw, read):
    policy = layout.get("padding")
    if policy is None:
        return {"unclassified": unnamed(layout).bit_count()}
    baseline = read(raw)
    for bit in _bits(policy["reserved_zero"]):
        try:
            read(raw ^ bit)
        except ReservedBitsError:
            continue
        raise ValueError(f"accepted reserved bit {bit:#x}")
    for bit in _bits(policy["ignored"]):
        if read(raw ^ bit) != baseline:
            raise ValueError(f"ignored bit {bit:#x} changes the decoded fields")
    counts = {"rejected": policy["reserved_zero"].bit_count(), "ignored": policy["ignored"].bit_count()}
    if sentinel := policy.get("all_ones"):
        if read(raw | sentinel) != read((raw | sentinel) & ~policy["reserved_zero"]):
            raise ValueError("sentinel changes the decoded fields")
        named_bit = next(_bits(sentinel & ~unnamed(layout)))
        try:
            read((raw | sentinel) ^ named_bit)
        except ReservedBitsError:
            counts["sentinels"] = 1
        else:
            raise ValueError("accepted a partial sentinel")
    return counts


def padding(isa, words):
    """Flip each unnamed bit separately, after selecting the appropriate payload form."""
    modes = isa["instructions"]
    for mode in modes:
        for form in mode.get("payloads") or [None]:
            key = mode["id"] + ("." + form["name"] if form else "")
            row = words[key]
            if row["status"] != "checked":
                continue
            sample = row["samples"][0]
            try:
                row["padding"] = {"word": _probe(mode, sample["word"], lambda w: decode(modes, w))}
                for reg in form["registers"] if form else ():
                    name, args = reg["register"], sample["registers"]
                    row["padding"][name] = _probe(reg, args[name], lambda v: decode_payload(mode, {**args, name: v}))
            except ValueError as error:
                row.update(status="blocked", reason=str(error))


class _Trace:
    def __init__(self, isa, words):
        self.machine = Controllers(isa)
        self.words = words
        self.events = []

    def send(self, command, *, high=False, channel=None, scalar_value=None):
        mode = self.machine.modes[command]
        key = command
        if mode.get("payloads"):
            key += "." + mode["payloads"][0]["name"]
        row = self.words[key]
        if row["status"] != "checked":
            raise ValueError(f"{key}: no checked encoding")
        sample = row["samples"][int(high)]
        word = sample["word"]
        fields = decode(self.machine.modes.values(), word)[1]
        raw = sample.get("registers")
        if raw is not None:
            for index, reg in enumerate(mode.get("register_operands", ()), 1):
                active = reg["field"] in raw
                fields[reg["field"]] = index if active else 0
                if reg.get("enable"):
                    fields[reg["enable"]["field"]] = int(active)
        if channel is not None:
            field, number = channel
            fields[field] = number
        word = encode(self.machine.modes.values(), command, fields)
        scalar = {}
        if scalar_value is not None:
            scalar = {fields[r["field"]]: scalar_value for r in mode.get("register_operands", ())}
        step = len(self.events)
        result = self.machine.issue_word(step, word, registers=raw, scalar=scalar)
        self.events.append({"step": step, "command": command, "word": word, "registers": raw,
                            "scalar": [[k, v] for k, v in scalar.items()], "transition": result})
        return result


def _launch(trace, name, rule):
    seen = []
    for slot in range(rule["slots"]):
        writers = {}
        for command in rule["configured_by"]:
            # An overwritten configuration must be attributed to its last writer.
            trace.send(command, high=slot == 0)
            writers[command] = len(trace.events)
            trace.send(command, high=slot != 0)
        result = trace.send(name)
        if result["slot"] != slot or result["unset"]:
            raise ValueError("incomplete or incorrectly selected slot")
        for key, writer in result["writers"].items():
            if writer != writers[key.partition(".")[0]]:
                raise ValueError(f"{key}: stale writer")
        seen.append(result)
    for slot, before in enumerate(seen):
        after = trace.send(name)
        if after["slot"] != slot or after["values"] != {**before["values"], **rule["resets"]}:
            raise ValueError("wrong slot or value on reuse")
        expected = {**before["writers"], **dict.fromkeys(rule["resets"])}
        if after["writers"] != expected:
            raise ValueError("reset did not clear exactly the retired writers")


def _wait(trace, name, rule):
    channel = rule["channel"]
    first, second = (channel, 0), (channel, 1)
    sources = sorted({key.partition(".")[0] for key in rule["initial"]})
    pending = {first: [], second: []}
    expected = dict(rule["initial"])
    writers = dict.fromkeys(expected)
    for port, value in ((first, None), (second, 7), (first, 11)):
        if value is not None:
            for source in sources:
                mode = trace.machine.modes[source]
                registers = {r["field"] for r in mode.get("register_operands", ())}
                trace.send(source, high=True, scalar_value=value)
                event = trace.events[-1]
                _, fields = decode(trace.machine.modes.values(), event["word"])
                for key in event["transition"]["fields"]:
                    field = key.partition(".")[2]
                    expected[key] = value if field in registers else fields[field]
                    writers[key] = event["step"]
        for issue in rule["issues"]:
            pending[port].append(len(trace.events))
            observed = trace.send(issue, channel=port)
            for key, actual in observed["values"].items():
                if actual != expected[key] or observed["writers"][key] != writers[key]:
                    raise ValueError(f"{issue}: stale setting {key}")
            if observed["unset"]:
                raise ValueError(f"{issue}: missing initial setting")
    for port, expected in ((first, pending[first]), (first, []), (second, pending[second])):
        if trace.send(name, channel=port)["issues"] != expected:
            raise ValueError("wait retired the wrong transfers")


def controllers(isa, words):
    """Probe slot wraparound and cross-channel waits. Never send boundary operands to hardware."""
    checks = {}
    for name, rule in isa.get("controllers", {}).items():
        trace = _Trace(isa, words)
        row = checks[name] = {"status": "checked", "events": trace.events}
        try:
            if rule["kind"] == "machine":
                rows = trace.machine.machines[name].synthesize()
                enabled = {r["command"] for r in rows if r["after"] is not None}
                row.update(scope="referenced input bit patterns", events=rows,
                           refused=sum(r["after"] is None for r in rows))
                if missing := set(trace.machine.machines[name].edges) - enabled:
                    raise ValueError(f"unreachable commands {sorted(missing)}")
            else:
                (_launch if rule["kind"] == "launch" else _wait)(trace, name, rule)
        except (ValueError, TimeoutError) as error:
            row.update(status="blocked", reason=str(error))
    return checks
