# Migrated from merlin-refactored@2451b8134: src/merlin/compiler/schedule/loops/configuration.py
"""Remove redundant setup using independently decoded persistent state effects.

This extends the schedule IR's sets/assumes vocabulary with the missing
execution contract: actual operand decoding, clobbers, ordering and a qualified
pure idempotent write. An annotation or matching instruction name alone never
authorizes deleting an instruction. Unknown effects retain the instruction and
forget all known state. Initial state is unknown for each invocation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from merlin.compiler.schedule.commands.ir import Call, CommandSchedule, Const, check_structure
from merlin.contracts.hardware import traits
from merlin.contracts.isa.operands import commands, is_setting, references

# ---- configuration -----------------------------------------------------------------------------


class ConfigurationUnavailable(ValueError):
    """The selected configuration family cannot establish a legal rewrite."""


@dataclass(frozen=True)
class ConfigurationEffects:
    """Actual integer-valued configuration fields, in instruction order.

    ordered requires independently qualified visibility in program order.
    pure_write means ONLY persistent, idempotent register writes: no enqueue,
    pulse, acknowledgement, memory, status, synchronization or other effect.
    Reads precede clobbers and writes. Missing ordering forgets all state.
    """

    reads: tuple[tuple[str, int], ...] = ()
    writes: tuple[tuple[str, int], ...] = ()
    clobbers: tuple[str, ...] = ()
    ordered: bool = False
    pure_write: bool = False

    def __post_init__(self):
        for pairs in (self.reads, self.writes):
            if (
                type(pairs) is not tuple
                or any(
                    type(pair) is not tuple
                    or len(pair) != 2
                    or not isinstance(pair[0], str)
                    or not pair[0]
                    or type(pair[1]) is not int
                    for pair in pairs
                )
                or len({key for key, _ in pairs}) != len(pairs)
            ):
                raise ValueError("configuration effects require unique typed integer fields")
        if (
            type(self.clobbers) is not tuple
            or any(not isinstance(key, str) or not key for key in self.clobbers)
            or len(set(self.clobbers)) != len(self.clobbers)
            or type(self.ordered) is not bool
            or type(self.pure_write) is not bool
            or self.pure_write
            and (not self.writes or self.reads or self.clobbers or not self.ordered)
        ):
            raise ValueError("pure configuration updates require ordered writes and no other state effects")


@dataclass(frozen=True)
class ConfigurationAdapter:
    project: Callable[[Call], ConfigurationEffects | None]
    configuration_identity: str
    qualification_identity: str

    def __post_init__(self):
        if not callable(self.project) or any(
            not isinstance(value, str) or not value
            for value in (self.configuration_identity, self.qualification_identity)
        ):
            raise ValueError("configuration cleanup requires actual operand decoding and qualified state semantics")

    def record(self):
        return dict(
            configuration_identity=self.configuration_identity, qualification_identity=self.qualification_identity
        )


def described_configuration(design) -> ConfigurationAdapter:
    """The adapter that a design's own description of its commands gives.

    A setting lasts until it is set again, and only the commands that name it as their ``last`` see
    it: it writes the fields of its register words, per bank when it has banks. Any other described
    command changes no setting. A command the design does not describe, and a setting whose words
    are not constants, is unknown: it stays and every known field is forgotten.

    ``last`` means program order, which holds where the hardware resolves hazards between its
    commands. A design that leaves them to software is refused.
    """
    if "hardware_hazards" not in traits.derive(design).present:
        raise ConfigurationUnavailable("the design leaves hazards to software, so program order does not say what a command sees")
    forms = {f"{key.partition('.')[0]}.{name}": form for key, name, _, form in commands(design.isa)}
    seen = {reference[1] for form in forms.values() for reference in references(form.get("cases", ())) if reference[0] == "last"}

    def project(call: Call) -> ConfigurationEffects | None:
        form = forms.get(call.instr)
        if form is None or not form.get("cases"):
            return None
        if not is_setting(form) or form["then"] or form["name"] not in seen:
            return ConfigurationEffects(ordered=True)
        words = dict(call.args)
        if any(type(words.get(register["register"])) is not Const for register in form["registers"]):
            return None
        fields = {field["name"]: words[register["register"]].value >> field["offset"] & (1 << field["width"]) - 1
                  for register in form["registers"] for field in register["fields"]}
        bank = f"[{fields[form['bank']]}]" if form["bank"] else ""
        writes = tuple((f"{form['name']}{bank}.{name}", value) for name, value in sorted(fields.items()))
        return ConfigurationEffects(writes=writes, ordered=True, pure_write=True)

    return ConfigurationAdapter(project, f"isa:{design.sha256}", "the design's description of its commands")


@dataclass(frozen=True)
class ConfigurationResult:
    kernel: CommandSchedule
    report: dict


def _effects(kernel, adapter, max_calls, max_fields):
    if type(kernel) is not CommandSchedule or check_structure(kernel):
        raise ValueError("configuration cleanup requires structurally valid schedule IR")
    if type(adapter) is not ConfigurationAdapter or any(type(n) is not int or n <= 0 for n in (max_calls, max_fields)):
        raise ValueError("configuration cleanup requires a typed adapter and bounded work")
    if len(kernel.body) > max_calls or any(type(call) is not Call for call in kernel.body):
        raise ConfigurationUnavailable(
            "configuration cleanup supports bounded straight-line calls; retain loop lowering"
        )
    effects = []
    for call, effect in _decode_effects(kernel.body, adapter, max_fields):
        if effect is not None and effect.pure_write and (call.produces or call.awaits or call.stages):
            raise ValueError("pure configuration update carries execution or memory dependencies")
        effects.append(effect)
    return tuple(effects)


def _decode_effects(calls, adapter, max_fields, *, counted=False):
    """Decode one source-ordered call roster under the shared field budget."""
    fields = set()
    for call in calls:
        effect = adapter.project(call)
        if effect is not None and type(effect) is not ConfigurationEffects:
            raise ValueError(
                "configuration adapter returned untyped effects"
                if counted
                else "configuration decoder returned untyped effects"
            )
        if effect is not None:
            fields.update(key for key, _ in (*effect.reads, *effect.writes))
            fields.update(effect.clobbers)
            if len(fields) > max_fields:
                raise ConfigurationUnavailable(
                    "configuration loop field budget exceeded"
                    if counted
                    else "configuration field budget exceeded; retain original setup"
                )
        yield call, effect


def _advance(live, effect):
    if effect is None or not effect.ordered:
        live.clear()
        return
    for key, required in effect.reads:
        if key in live and live[key] != required:
            raise ConfigurationUnavailable(
                f"configuration use requires {key}={required}, but current state is {live[key]}"
            )
    for key in effect.clobbers:
        live.pop(key, None)
    live.update(effect.writes)


def eliminate_redundant_configuration(kernel, adapter, *, enabled=True, max_calls=4096, max_fields=256):
    """Keep the first write and drop only fully redundant pure later writes.

    No dead-store motion, partial instruction rewrite, loop unrolling or
    cross-invocation state assumption. Unknown ordering/effects are barriers.
    """
    if type(enabled) is not bool:
        raise ValueError("configuration elimination needs an explicit boolean control")
    effects = _effects(kernel, adapter, max_calls, max_fields)
    live, retained = {}, []
    for call, effect in zip(kernel.body, effects, strict=True):
        redundant = (
            effect is not None
            and effect.pure_write
            and all(key in live and live[key] == value for key, value in effect.writes)
        )
        if not enabled or not redundant:
            retained.append(call)
        _advance(live, effect)
    rewritten = replace(kernel, body=tuple(retained))
    report = verify_configuration_rewrite(kernel, rewritten, adapter, max_calls=max_calls, max_fields=max_fields)
    report["enabled"] = enabled
    return ConfigurationResult(rewritten, report)


def verify_configuration_rewrite(original, modified, adapter, *, max_calls=4096, max_fields=256):
    """Reconstruct legal omissions from actual output, without a selected plan."""
    before = _effects(original, adapter, max_calls, max_fields)
    after = _effects(modified, adapter, max_calls, max_fields)
    if replace(original, body=modified.body) != modified:
        raise ValueError("configuration conformance: kernel interface or metadata changed")
    source_state, output_state, cursor, removed = {}, {}, 0, 0
    for call, effect in zip(original.body, before, strict=True):
        if cursor < len(modified.body) and call == modified.body[cursor]:
            actual = after[cursor]
            if actual != effect:
                raise ValueError("configuration conformance: decoder changed effects for a retained instruction")
            _advance(source_state, effect)
            _advance(output_state, actual)
            cursor += 1
        else:
            # A separate induction over actual retained state proves every
            # omitted whole instruction has no effect, including final state.
            if effect is None or not effect.pure_write or not effect.ordered:
                raise ValueError(
                    "configuration conformance: omitted instruction has unknown or nonconfiguration effects"
                )
            if any(key not in output_state or output_state[key] != value for key, value in effect.writes):
                raise ValueError("configuration conformance: omitted write changes live state")
            _advance(source_state, effect)
            removed += 1
        if source_state != output_state:
            raise ValueError("configuration conformance: retained calls observe changed persistent state")
    if cursor != len(modified.body):
        raise ValueError("configuration conformance: inserted or changed instructions in actual output")
    return {
        "schema": "merlin.configuration_rewrite",
        "source_sha256": original.digest(),
        "output_sha256": modified.digest(),
        "source_calls": len(before),
        "actual_calls": len(after),
        "removed_calls": removed,
        "barriers": sum(effect is None or not effect.ordered for effect in before),
        "adapter": adapter.record(),
        "execution_qualification": "not_established",
        "timing": "UNKNOWN",
    }


def verify_configuration_state(kernel, adapter, *, max_calls=4096, max_fields=256):
    """Require actual uses to have established values after every later rewrite.

    Fusion, allocation and inserted spills can change configuration effects.
    Unknown instructions clear state; a later required read needs a new setter.
    This check does not assume that an exact memory copy preserves registers.
    """
    effects = _effects(kernel, adapter, max_calls, max_fields)
    live = {}
    reads = 0
    for effect in effects:
        if effect is not None:
            for key, value in effect.reads:
                if key not in live or live[key] != value:
                    raise ConfigurationUnavailable(f"configuration use lacks an established {key}={value}")
                reads += 1
        _advance(live, effect)
    return {"schedule_sha256": kernel.digest(), "checked_reads": reads, "known_final_state": dict(sorted(live.items()))}
