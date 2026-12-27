"""Evaluate controller and storage equations from concrete commands or a symbolic lifting environment."""

from .command_binding import HardwareLoop, Target
from .transitions import Controllers


def remember(target: Target, latest: dict, relative_keys: set, name: str, fields: dict, relative: set) -> None:
    """Keep a command's field values as the latest, and a banked form's also under its selector value."""
    keys = {f"{name}.{k}": k for k in fields}  # latest key -> field
    for prefix, selector in target.banks.items():
        command, _, form = prefix.partition(".")
        if command != name or f"{form}.{selector}" not in fields:
            continue
        value, head = fields[f"{form}.{selector}"], f"{prefix}.{selector}"
        if value is None:  # any bank may have changed
            for key in [k for k in latest if k.startswith(head) and k[len(head):len(head) + 1].isdigit()]:
                latest[key] = None
            continue
        keys |= {f"{head}{value}.{k[len(form) + 1:]}": k for k in fields if k.startswith(form + ".")}
    for key, f in keys.items():
        latest[key] = fields[f]
        (relative_keys.add if f in relative else relative_keys.discard)(key)


def loop_env(hl: HardwareLoop, bank: dict, env: dict, relative: set) -> tuple[dict, set]:
    """A launch's environment: its bank's configuration in place of the latest, then its values in order."""
    own = set(hl.configured_by)
    env = {k: v for k, v in env.items() if k.split(".", 1)[0] not in own} | bank["values"]
    relative = {k for k in relative if k.split(".", 1)[0] not in own} | bank["relative"]
    for key, expr in hl.values:
        env[key] = expr(env)
        if expr.names & relative:
            relative = relative | {key}
    return env, relative


def _inputs(hl: HardwareLoop, key: str) -> set[str]:
    """The names a loop value depends on, through other values."""
    values, out, todo = dict(hl.values), set(), [key]
    while todo:
        name = todo.pop()
        if name in values:
            todo += [n for n in values[name].names if n not in out]
        out.add(name)
    return out


def loop_operation(hl: HardwareLoop, index: int, pc: int, seq, slot: int, bank: dict, env: dict, relative: set,
                    fields: dict, writes: dict | None, reads: dict | None) -> dict:
    """One launch of a hardware loop, built from the configuration its bank held."""
    missing = [c for c in hl.configured_by if c not in bank["pcs"]]
    unknown = {}
    for key in (*hl.shape, *hl.addresses, *hl.strides):
        if key in relative:
            unknown[key] = "computed from the stack pointer the lift chose"
        elif env.get(key) is None:
            gone = sorted({n.split(".", 1)[0] for n in _inputs(hl, key)} & set(missing))
            unknown[key] = f"{', '.join(gone)} not issued for this slot" if gone else "an input is unknown"

    def show(keys):
        return {k: None if k in unknown else env[k] for k in keys}

    exact = 1 if hl.unrolls_when is None else hl.unrolls_when(env)
    counts = {k: None if not exact or expr.names & relative else expr(env) for k, expr in hl.unrolls_to}
    if hl.unrolls_to and not exact:
        unknown["unrolls_to"] = f"{hl.unrolls_when.text} {'is unknown' if exact is None else 'does not hold'}"

    order = {}
    if hl.product_order:
        setup, first, reuse = (counts[k] for k in hl.product_order)
        if None not in (setup, first, reuse) and first > 0 and reuse >= 0 and setup == first + reuse and not reuse % first:
            order["product_sequence"] = {"commands": list(hl.product_order), "groups": first, "uses": setup // first}
        else:
            unknown["product_sequence"] = "missing counts or nonuniform weight reuse"

    return {**order, "index": index, "command": hl.name, "pc": pc, "event": seq, "slot": slot,
            "configured_by": {c: bank["pcs"].get(c) for c in hl.configured_by}, "missing": missing,
            "shape": show(hl.shape), "addresses": show(hl.addresses), "strides": show(hl.strides),
            "flags": {k: None if k in relative else v for k, v in fields.items()}, "unknown": unknown,
            "writes": writes, "reads": reads,
            "unrolls_to": counts, "derived_from": hl.source}


class Execution:
    """Resolve one invocation from decoded register values. No guessed configuration or timing."""

    def __init__(self, design, target):
        if not target.spec or target.spec["sha256"] != design.sha256:
            raise ValueError("command binding differs from the evaluated ISA")
        self.target = target
        self.controllers = Controllers(design.isa)
        self.latest = {}
        self.launches = 0
        self.opaque = False

    def issue(self, step, word, *, registers=None, scalar=None, pc=None):
        target = self.target
        instruction, operands, form, payload = self.controllers.resolve(word, registers=registers, scalar=scalar)
        pattern = target.classify(word)
        if pattern is None or target.layouts[pattern.name].spec != instruction:
            raise ValueError(f"{instruction}: no matching physical decoder")
        name = pattern.name
        mode = self.controllers.modes[instruction]
        key = instruction
        if form:
            key += "." + form
            prefix = form + "." if len(mode["payloads"]) > 1 else ""
            fields = {**payload, **{prefix + k: v for k, v in operands.items()}}
        else:
            fields = {**operands, **mode.get("fixed", {})}
            for reg in mode.get("register_operands", ()):
                if reg["access"] != "read" or reg["register_file"] != target.spec["host_registers"]:
                    continue
                field = reg["field"]
                if f"{instruction}.{field}" in self.controllers.writes.get(instruction, ()):
                    continue  # already a resolved controller setting
                index = fields[field]
                fields[field] = 0 if not index and reg.get("hardwired_zero") else (scalar or {}).get(index)
        transition = self.controllers.issue(step, instruction, operands)
        row = {"form": key, "transition": transition, "step": step}
        if target.roles.get(name) == "unsupported":
            self.opaque = True
        if self.opaque:
            return {**row, "unknown": "unsupported command may invalidate controller state"}
        env = {**target.constants, **self.latest, **fields}
        loop = target.hardware_loops.get(name)
        if loop:
            if not transition or transition["action"] != "launch":
                raise ValueError(f"{name}: missing launch transition")
            bank = {"values": transition["values"], "relative": set(),
                    "pcs": {k: v for k, v in transition["writers"].items() if v is not None}}
            env, _ = loop_env(loop, bank, env, set())
        mask = (1 << (target.host_address_bits or target.machine.xlen)) - 1
        read = target.memory_reads[name].evaluate(env, mask) if name in target.memory_reads else None
        write = target.memory_writes[name].evaluate(env, mask) if name in target.memory_writes else None
        if name in target.effects:
            row["effects"] = target.effects[name].evaluate(env, set(), read, write)
        row.update(host_reads=read, host_writes=write)
        if loop:
            row["loop"] = loop_operation(loop, self.launches, pc, step, transition["slot"], bank, env, set(),
                                         transition["arguments"], write, read)
            self.launches += 1
            for prefix, condition in loop.overwrites:
                if condition(env) != 0:
                    for k in self.latest:
                        if k.startswith(prefix + "."):
                            self.latest[k] = None
        elif transition and transition["action"] == "launch":
            row["unknown"] = "no execution equations for this launch"
        remember(target, self.latest, set(), name, fields, set())
        return row
