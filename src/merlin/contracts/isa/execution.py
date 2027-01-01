"""Evaluate controller and storage equations from concrete commands or a symbolic lifting environment."""

from typing import Protocol

from .command_binding import HardwareLoop, Target
from .effect_memory import WriteCursors
from .launch_rows import project_rows
from .plane_history import PlaneHistory
from .transitions import Controllers
from .visits import Visits


class Settings(Protocol):
    @property
    def banks(self) -> dict[str, str]: ...

    @property
    def partial_updates(self) -> dict[str, dict[str, tuple[str, frozenset[str]]]]: ...


def remember(target: Settings, latest: dict, relative_keys: set, name: str, fields: dict, relative: set) -> None:
    """Keep a command's field values as the latest, and a banked form's also under its selector value."""
    for flag, (prefix, updates) in target.partial_updates.get(name, {}).items():
        if flag not in fields:
            continue
        value = fields[flag] if flag not in relative else None
        if value != 0:
            selector = target.banks.get(name + "." + prefix.rstrip("."))
            fields = fields.copy()
            for key in tuple(fields):
                if key in updates or key.removeprefix(prefix) == selector:
                    continue
                if value is None or not key.startswith(prefix):
                    fields[key] = None
                else:
                    del fields[key]
    keys = {f"{name}.{k}": k for k in fields}  # latest key -> field
    for prefix, selector in target.banks.items():
        command, _, form = prefix.partition(".")
        if command != name or f"{form}.{selector}" not in fields:
            continue
        value, head = fields[f"{form}.{selector}"], f"{prefix}.{selector}"
        if value is None or f"{form}.{selector}" in relative:  # any bank may have changed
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


def resolve_product(loop: dict, target: Target, env: dict, relative: set) -> None:
    """Resolve the declared mode only for a proved sequence. This does not observe execution."""
    modes = target.reductions.get(loop["command"])
    if not modes:
        return
    values = [None if name in relative else env.get(name) for name in modes["fields"]]
    product = loop["reduction"] = {"scope": modes["scope"], "values": values}
    guard = target.hardware_loops[loop["command"]].product_when
    enabled = guard({key: env.get(key) for key in guard.names if key not in relative}) if guard else 1
    if "product_sequence" not in loop:
        product["status"] = "unproved_sequence"
    elif None in values or enabled is None:
        product["status"] = "unknown_selector"
    elif enabled != 1:
        product["status"] = "unsupported_mode"
    else:
        case = next((case for case in modes["cases"] if case["values"] == values), None)
        if case is None:
            product["status"] = "unsupported_mode"
        else:
            product.update(status="selected", **case)
            if case["readout"]:
                product["scope"] = "product_and_readout"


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

    guard = hl.unrolls_when
    exact = 1 if guard is None else guard(env) if not guard.names & relative else None
    visits = Visits.resolve(hl.visit_axes, env, relative) if hl.visit_axes else None
    if hl.unrolls_to and guard is not None and not exact:
        unknown["unrolls_to"] = f"{guard.text} {'is unknown' if exact is None else 'does not hold'}"
    elif hl.visit_axes and visits is None:
        unknown["unrolls_to"] = "unknown or invalid visit axis"
        exact = None
    counts = {}
    for key, expr in hl.unrolls_to:
        count = expr(env) if exact and not expr.names & relative else None
        if exact and (count is None or count < 0):
            unknown[f"unrolls_to.{key}"] = "unknown or negative issue count"
            count = None
        counts[key] = count

    order = {}
    if hl.product_order:
        setup, first, reuse = (counts[k] for k in hl.product_order)
        if setup is not None and first and reuse is not None and setup == first + reuse:
            if not hl.visit_axes and not reuse % first:
                visits = Visits(((first, setup // first),))
            if visits and (visits.groups, visits.products) == (first, setup):
                order["product_sequence"] = visits.sequence(hl.product_order)
        if not order:
            unknown["product_sequence"] = "missing or inconsistent product visit counts"

    if hl.local_rows:
        projected = project_rows(hl.local_rows, env, relative)
        order["local_rows"] = projected.pop("uses")
        order.update(projected)
    return {**order, "index": index, "command": hl.name, "pc": pc, "event": seq, "slot": slot,
            "configured_by": {c: bank["pcs"].get(c) for c in hl.configured_by}, "missing": missing,
            "shape": show(hl.shape), "addresses": show(hl.addresses), "strides": show(hl.strides),
            "flags": {k: None if k in relative else v for k, v in fields.items()}, "unknown": unknown,
            "writes": writes, "reads": reads,
            "unrolls_to": counts, "derived_from": hl.source}


class Execution:
    """Resolve one invocation from decoded register values. No guessed configuration or timing."""

    def __init__(self, design, target, *, write_cursors_at_origin: bool = False):
        if not target.spec or target.spec["sha256"] != design.sha256:
            raise ValueError("command binding differs from the evaluated ISA")
        self.target = target
        self.controllers = Controllers(design.isa)
        self.cursors = WriteCursors(target.memory_writes, at_origin=write_cursors_at_origin)
        self.latest: dict[str, int | None] = {}
        self.planes = PlaneHistory(target.plane_program) if target.plane_program else None
        self.launches = 0
        self.opaque = False

    def issue(self, step, word, *, registers=None, scalar=None, pc=None):
        target = self.target
        if (self.controllers.live.enabled and target.machine.pc_unit == "byte"
                and target.machine.memory_fence(word) and target.classify(word) is None):
            if registers or scalar:
                raise ValueError("unexpected register values on a memory fence")
            self.controllers.live.fence()
            return {"form": "fence", "step": step, "transition": {"action": "fence"}}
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
        if target.roles.get(name) == "config" and (error := target.layouts[name].setting_error(form, fields, set())):
            raise ValueError(f"{name}: {error}")
        transition = self.controllers.issue(step, instruction, operands, form=form)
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
        self.cursors.observe(name, fields, set())
        store = target.memory_writes.get(name)
        write = store.evaluate(env, mask, cursors=self.cursors) if store else None
        if name in target.effects:
            row["effects"] = target.effects[name].evaluate(env, set(), read, write)
        row.update(host_reads=read, host_writes=write)
        if loop:
            row["loop"] = loop_operation(loop, self.launches, pc, step, transition["slot"], bank, env, set(),
                                         transition["arguments"], write, read)
            if "rotation" in transition:
                row["loop"]["rotation"] = transition["rotation"]
            resolve_product(row["loop"], target, env, set())
            self.launches += 1
            for prefix, condition in loop.overwrites:
                if condition(env) != 0:
                    for k in self.latest:
                        if k.startswith(prefix + "."):
                            self.latest[k] = None
        elif transition and transition["action"] == "launch":
            row["unknown"] = "no execution equations for this launch"
        if self.planes:
            issued = self.planes.observe(name, step, env, set(), read, write, row.get("loop"))
            if issued:
                row["plane_write"] = issued
        remember(target, self.latest, set(), name, fields, set())
        return row
