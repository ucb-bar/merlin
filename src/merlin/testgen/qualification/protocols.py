"""Check unused bit positions and controller transitions on encoded, non-executing examples."""

from itertools import product
from math import prod

from merlin.contracts.isa.encoding import (
    ReservedBitsError,
    decode,
    decode_payload,
    encode,
    encode_payload,
    unnamed,
)
from merlin.contracts.isa.fields import OperandField
from merlin.contracts.isa.transitions import Controllers, InvalidSettings, NoProgress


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
                    row["padding"][name] = _probe(
                        reg, args[name], lambda v, m=mode, payload=args, key=name: decode_payload(m, {**payload, key: v}),
                    )
            except ValueError as error:
                row.update(status="blocked", reason=str(error))


class _Trace:
    def __init__(self, isa, words):
        self.isa = isa
        self.machine = Controllers(isa)
        self.words = words
        self.events = []
        self.launch_fields = {}

    def packet(self, command, *, high=False, channel=None, overrides=None):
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
            if overrides:
                form, payload = decode_payload(mode, raw)
                for register in payload.values():
                    for name in register.keys() & overrides.keys():
                        register[name] = overrides[name]
                raw = encode_payload(mode, form, payload)
            for index, reg in enumerate(mode.get("register_operands", ()), 1):
                active = reg["field"] in raw
                fields[reg["field"]] = index if active else 0
                if reg.get("enable"):
                    fields[reg["enable"]["field"]] = int(active)
        elif overrides:
            fields.update(overrides)
        if channel is not None:
            field, number = channel
            fields[field] = number
        return encode(self.machine.modes.values(), command, fields), fields, raw

    def send(self, command, *, high=False, channel=None, scalar_value=None):
        mode = self.machine.modes[command]
        word, fields, raw = self.packet(command, high=high, channel=channel, overrides=self.launch_fields.get(command))
        scalar = {}
        if scalar_value is not None:
            scalar = {fields[r["field"]]: scalar_value for r in mode.get("register_operands", ())}
        step = len(self.events)
        result = self.machine.issue_word(step, word, registers=raw, scalar=scalar)
        self.events.append({"step": step, "command": command, "word": word, "registers": raw,
                            "scalar": [[k, v] for k, v in scalar.items()], "transition": result})
        return result


def _progress(trace, name):
    """Exercise every referenced combination before choosing a runnable slot probe."""
    domains = trace.machine.domains[name]
    if (any(r.stop > r.start + 4096 * r.step for r in domains.values())
            or prod(map(len, domains.values())) > 4096):
        raise TimeoutError("launch progress exceeds the finite probe budget")
    cases = []
    probe = Controllers(trace.isa)
    cursor = 0
    for i, values in enumerate(product(*domains.values())):
        inputs = dict(zip(domains, values, strict=True))
        word, _, raw = trace.packet(name, overrides=inputs)
        decoded, fields, _, _ = probe.resolve(word, registers=raw)
        if decoded != name or any(fields[k] != v for k, v in inputs.items()):
            raise ValueError("progress operands did not survive encoding")
        try:
            snapshot = probe.issue(i, name, fields)
        except NoProgress:
            if probe.cursor.get(name, 0) != cursor:
                raise ValueError("a refused launch rotated its slot") from None
            accepted = False
        else:
            if snapshot["slot"] != cursor:
                raise ValueError("launch entered an unexpected slot")
            cursor = (cursor + 1) % probe.rules[name]["slots"]
            trace.launch_fields.setdefault(name, inputs)
            accepted = True
        cases.append({"fields": inputs, "word": word, "registers": raw, "can_start": accepted})
    if name not in trace.launch_fields:
        raise ValueError("no progress input allows the controller to start")
    return {"when": probe.progress[name].text, "cases": cases, "scope": "launch_fields_only"}


def _rotation(trace, name, rule):
    """Vary only the encoded operands that can affect a stage or launch progress."""
    partition = trace.machine.partition[name]
    domains = dict(trace.machine.domains.get(name, {}))
    used = set().union(*(expr.names for expr in partition.advance.values()))
    for key in sorted(used - domains.keys()):
        prefix, _, field = key.rpartition(".")
        spec = trace.machine.layouts[prefix or name][field]
        domains[key] = OperandField(**spec).domain(xlen=trace.isa.get("xlen", spec["width"]))

    # Preserve all progress inputs. Large coordinates and addresses get finite
    # representatives without taking len() of a 64-bit range.
    sampled = []
    for key, domain in domains.items():
        if key in trace.machine.domains.get(name, {}):
            continue
        if domain.stop > domain.start + 4 * domain.step:
            sampled.append(key)
            domains[key] = (domain[0], domain[1], domain[-1])
    if prod(map(len, domains.values())) > 4096:
        raise TimeoutError("rotation inputs exceed the finite probe budget")

    bases = []
    for values in product(*domains.values()):
        inputs = dict(zip(domains, values, strict=True))
        trial = _Trace(trace.isa, trace.words)
        for key, value in inputs.items():
            prefix, _, field = key.rpartition(".")
            trial.launch_fields.setdefault(prefix or name, {})[field] = value
        for command in rule["configured_by"]:
            trial.send(command)
        try:
            first = trial.send(name)
        except NoProgress:
            continue
        actual = {**first["values"], **first["arguments"]}
        if any(actual.get(k) != v for k, v in inputs.items()):
            raise ValueError("rotation operands did not survive encoding")
        for command in rule["configured_by"]:
            trial.send(command)
        following = trial.send(name)["rotation"]
        bases.append({"fields": inputs, "advance": first["rotation"]["advance"],
                      "next_base_rows": following["base_rows"]})
    return {"scope": "two accepted launches from reset", "sampled_fields": sampled, "cases": bases}


def _settings(trace, name, rule, high):
    """Find compatible boundary samples. A presence bit can itself prohibit a setting."""
    guard = trace.machine.requirements.get(name)
    commands = rule["configured_by"]
    if not guard:
        return dict.fromkeys(commands, high)

    # Only omit a command if writing it rules out the launch for *every* payload.
    # Evaluate with all other inputs unknown and verify the refusal on encoded words.
    selected = {}
    for command in commands:
        if command in guard.names and guard({command: 1}) == 0:
            trial = _Trace(trace.isa, trace.words)
            trial.launch_fields = trace.launch_fields
            trial.send(command)
            try:
                trial.send(name)
            except InvalidSettings:
                if trial.machine.cursor[name]:
                    raise ValueError("a refused setting rotated its slot") from None
            else:
                raise ValueError(f"{command}: invalid setting accepted")
            continue
        selected[command] = high

    candidates = {}
    for command in selected:
        if any(key.startswith(command + ".") for key in guard.names):
            choices = {}
            for sample in (high, not high):
                word, _, raw = trace.packet(command, high=sample)
                _, fields, _, _ = trace.machine.resolve(word, registers=raw)
                choices[sample] = {f"{command}.{key}": value for key, value in fields.items()}
            candidates[command] = choices

    if len(candidates) > 12:
        raise TimeoutError("launch settings exceed the boundary probe budget")
    word, _, raw = trace.packet(name, overrides=trace.launch_fields.get(name))
    _, fields, _, _ = trace.machine.resolve(word, registers=raw)
    for values in product(*candidates.values()):
        inputs = rule["resets"] | dict.fromkeys(selected, 1) | fields
        choice = dict(zip(candidates, values, strict=True))
        for command, sample in choice.items():
            inputs.update(candidates[command][sample])
        if guard(inputs) == 1:
            return selected | choice
    raise ValueError("no compatible boundary samples for the launch settings")


def _launch(trace, name, rule):
    seen = []
    for slot in range(rule["slots"]):
        writers = {}
        for command, high in _settings(trace, name, rule, slot != 0).items():
            # An overwritten configuration must be attributed to its last writer.
            trace.send(command, high=not high)
            writers[command] = len(trace.events)
            trace.send(command, high=high)
        result = trace.send(name)
        if result["slot"] != slot or result["unset"]:
            raise ValueError("incomplete or incorrectly selected slot")
        for key, writer in result["writers"].items():
            if writer != writers.get(key.partition(".")[0]):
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
    slots = rule.get("ring_slots")
    launches = []

    def retire(port):
        if trace.send(name, channel=port)["issues"] != pending[port]:
            raise ValueError("wait retired the wrong transfers")
        pending[port] = []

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
            if slots:
                if pending[port]:
                    retire(port)
                if len(launches) >= slots:
                    owner, step = launches[-slots]
                    if step in pending[owner]:
                        retire(owner)
                launches.append((port, len(trace.events)))
            pending[port].append(len(trace.events))
            observed = trace.send(issue, channel=port)
            for key, actual in observed["values"].items():
                if actual != expected[key] or observed["writers"][key] != writers[key]:
                    raise ValueError(f"{issue}: stale setting {key}")
            if observed["unset"]:
                raise ValueError(f"{issue}: missing initial setting")
    for port in (first, first, second):
        retire(port)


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
                if "progress" in rule:
                    row["progress"] = _progress(trace, name)
                if "rotation" in rule:
                    row["rotation"] = _rotation(trace, name, rule)
                (_launch if rule["kind"] == "launch" else _wait)(trace, name, rule)
        except (ValueError, TimeoutError) as error:
            row.update(status="blocked", reason=str(error))
    return checks
