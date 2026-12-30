"""Probe partial setting writes using direct local stride and orientation equations."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

from merlin.common.digest import canonical_sha256
from merlin.contracts.isa.operands import commands, partial_update, references
from merlin.contracts.model import Design
from merlin.verification.command_cases import Case, Generator
from merlin.verification.command_stream import Abstained

from .state import trace


@dataclass(frozen=True)
class Update:
    setting: str
    flag: str
    fields: tuple[str, ...]
    consumer: str
    index: int
    stride: str
    transpose: str | None


def candidates(design: Design) -> Iterator[Update]:
    """Change one pitch at a time. Keep the entire omitted footprint inside the original tile."""
    for setting, name, _, form in commands(design.isa):
        rule = partial_update(form)
        if not rule:
            continue
        flag, fields = rule
        for key, _, _, target in commands(design.isa):
            for index, case in enumerate(target.get("cases", ())):
                local = [t for t in case["reads"] + case["writes"] if isinstance(t, dict) and t["memory"] != "host"]
                pitches = [t["stride"] for t in local]
                modes = dict.fromkeys(node[2] for t in local if isinstance(node := t["transposed"], list)
                                      and node[:2] == ["last", name] and len(node) == 3 and node[2] not in fields)
                for field in fields:
                    ref = ["last", name, field]
                    # Never vary a pointer, host stride, dimension, or a field shared with one.
                    if ref not in pitches or list(references(case)).count(ref) != pitches.count(ref):
                        continue
                    yield Update(setting, flag, fields, key, index, field, None)
                    for mode in modes:
                        yield Update(setting, flag, fields, key, index, field, mode)


def trial(design: Design, generator: Generator, update: Update) -> tuple[dict, tuple[Case, ...]]:
    """Return full, patched and omitted programs with one discriminating output byte."""
    key = update.consumer
    case = generator.isa.forms[key]["cases"][update.index]
    extra = {update.transpose: 1} if update.transpose else {}
    if generator.isa.limits[update.setting][update.stride] < 2:
        raise Abstained("no positive non-unit stride is encodable")
    original = generator.case(key, case, (update.setting, {update.stride: 2, **extra}), witness=True)
    if not original.expected or None in original.expected.values():
        raise Abstained("incomplete baseline readback")
    step = original.target_step
    group = original.steps[step]
    positions = [i for i, (cmd, _) in enumerate(group) if cmd == update.setting]
    if len(positions) != 1:
        raise Abstained("expected one full setting in target step")
    at, = positions
    full = group[at][1]
    if full[update.stride] <= 1 or full[update.flag]:
        raise Abstained("need a full setting with non-unit stride")
    prior = (update.setting, full | {update.stride: 1})
    # Clear a live orientation in the payload. The update must retain its previous value.
    patch = (update.setting, full | {update.flag: 1} | dict.fromkeys(extra, 0))

    def variant(*settings: tuple[str, dict]) -> Case:
        steps = original.steps.copy()
        steps[step] = group[:at] + list(settings) + group[at + 1:]
        expected = generator.predict(steps)
        return replace(original, steps=steps, expected=expected, waits=generator.waits)

    restored = variant(prior, patch)
    omitted = variant(prior)
    if restored.expected != original.expected:
        raise Abstained("partial write disagrees with full write")
    if original.expected.keys() != omitted.expected.keys() or None in omitted.expected.values():
        raise Abstained("omission needs the same complete readback")
    writers = {}
    for program in (original, omitted, restored):
        selected, actual, reads = trace(design, program)
        if (selected, actual) != (key, update.index):
            raise Abstained("setting changed the selected consumer")
        if program is restored:
            writers = {r["field"]: r for r in reads if r["writer_form"] == update.setting}
    for field in (update.stride, *extra):
        read = writers.get(field)
        if not read or read["writer"] != [step, at + int(field in update.fields)] or read["value"] != extra.get(field, full[field]):
            raise Abstained("consumer did not use the expected setting writer")
    changed = [i for i, v in original.expected.items() if v != omitted.expected[i]]
    if not changed:
        raise Abstained("no distinguishing output byte")
    offset = min(changed)
    return {
        "settings": list(writers.values()), "distinguishing_bytes": len(changed),
        "witness": {"offset": offset, "full": original.expected[offset], "omitted": omitted.expected[offset]},
        "expected_sha256": canonical_sha256(sorted(original.expected.items())),
        "omitted_sha256": canonical_sha256(sorted(omitted.expected.items())),
    }, (original, restored, omitted)
