# Migrated from merlin-scheduling@06d11f6e6: src/merlin/compile/scheduling/timed_schedule.py
# Also from static_schedule.py and completion_schedule.py at the same revision.
"""Checked timing and completion decisions over Kernel IR.

The backend supplies operand effects, resource limits, issue costs and delay
encodings. Times are half-open intervals in one named clock. Schedule drained
straight-line blocks here and keep asynchronous completion on real events.
"""

from collections import defaultdict
from dataclasses import dataclass, replace

from xdsl.dialects.builtin import IntegerAttr, StringAttr, i64
from xdsl.ir import Block, Region

from merlin.compiler.dialects.timing import (
    AwaitCompletionOp,
    BindOp,
    DrainOp,
    HandleType,
    OverlapOp,
    PlanOp,
    TimeAnnotationOp,
)

from .ir import Call, EncodedAccess, Kernel, Loop, check_structure, has_carried_events


def _interval(begin, end):
    if type(begin) is not int or type(end) is not int or not 0 <= begin < end:
        raise ValueError("timed effects need nonempty nonnegative integer intervals")


@dataclass(frozen=True)
class TimedAccess:
    access: EncodedAccess
    begin: int
    end: int

    def __post_init__(self):
        if type(self.access) is not EncodedAccess:
            raise ValueError("timed access needs an exact decoded byte access")
        _interval(self.begin, self.end)


@dataclass(frozen=True)
class ResourceUse:
    resource: str
    begin: int
    end: int
    amount: int = 1

    def __post_init__(self):
        if not isinstance(self.resource, str) or not self.resource or type(self.amount) is not int or self.amount <= 0:
            raise ValueError("resource use requires a named resource and positive demand")
        _interval(self.begin, self.end)


@dataclass(frozen=True)
class TimedEffects:
    semantic_key: str
    complete: int
    accesses: tuple[TimedAccess, ...] = ()
    resources: tuple[ResourceUse, ...] = ()

    def __post_init__(self):
        if (
            not isinstance(self.semantic_key, str)
            or not self.semantic_key
            or type(self.complete) is not int
            or self.complete <= 0
            or type(self.accesses) is not tuple
            or type(self.resources) is not tuple
            or any(type(a) is not TimedAccess for a in self.accesses)
            or any(type(r) is not ResourceUse for r in self.resources)
            or any(a.end > self.complete for a in (*self.accesses, *self.resources))
        ):
            raise ValueError("timing projection requires complete known effects and completion")


def _check_block(kernel, max_calls):
    if (
        type(kernel) is not Kernel
        or type(max_calls) is not int
        or not 0 < len(kernel.body) <= max_calls
        or any(
            type(c) is not Call
            or c.produces is not None
            or c.awaits
            or c.unit is not None
            or c.stages
            or c.sets
            or c.assumes
            for c in kernel.body
        )
        or check_structure(kernel)
    ):
        raise ValueError("timed checking requires a bounded plain straight-line kernel")


def _effects(kernel, project, max_calls):
    _check_block(kernel, max_calls)
    result = tuple(project(call) for call in kernel.body)
    if any(type(effect) is not TimedEffects for effect in result):
        raise ValueError("unknown timing or unprojected instruction")
    return result


def _check_capacities(capacities):
    if type(capacities) is not dict or any(
        type(k) is not str or not k or type(v) is not int or v <= 0 for k, v in capacities.items()
    ):
        raise ValueError("explicit positive resource capacities required")


def _dependences(earlier, later):
    """Minimum issue distances for overlapping byte ranges with at least one writer."""
    for first in earlier.accesses:
        for second in later.accesses:
            a, b = first.access, second.access
            if (
                (a.writes or b.writes)
                and a.space == b.space
                and a.start < b.start + b.size
                and b.start < a.start + a.size
            ):
                yield first.end - second.begin


def _uses(effect, start):
    return tuple((r.resource, start + r.begin, start + r.end, r.amount) for r in effect.resources)


def _resource_conflict(uses, capacities):
    """Shared interval-capacity accounting; unknown resources are never free."""
    events = defaultdict(lambda: defaultdict(int))
    for resource, begin, end, amount in uses:
        if resource not in capacities:
            raise ValueError(f"unknown capacity for {resource}")
        events[resource][begin] += amount
        events[resource][end] -= amount
    for resource, changes in events.items():
        live = 0
        for tick in sorted(changes):
            live += changes[tick]
            if live > capacities[resource]:
                return resource, tick
    return None


def verify_timed_block(kernel, issue_cycles, *, project, capacities, max_calls=1024):
    """Check current actual effects, source dependences and shared resource use.

    Calls may interleave or reorder only where their projected effects permit.
    Targets must include issue ports, hidden state and asynchronous operand
    lifetimes; the absence of a decoded effect is not evidence of independence.
    """
    effects = _effects(kernel, project, max_calls)
    if (
        type(issue_cycles) is not tuple
        or len(issue_cycles) != len(effects)
        or any(type(t) is not int or t < 0 for t in issue_cycles)
    ):
        raise ValueError("timed checking requires one nonnegative issue cycle per call")
    _check_capacities(capacities)
    for j, later in enumerate(effects):
        for i, earlier in enumerate(effects[:j]):
            if any(issue_cycles[i] + d > issue_cycles[j] for d in _dependences(earlier, later)):
                raise ValueError(f"timed source memory dependence violated between calls {i} and {j}")
    _check_resources(effects, issue_cycles, capacities)
    return tuple(cycle + effect.complete for cycle, effect in zip(issue_cycles, effects, strict=True))


def _check_resources(effects, issue_cycles, capacities):
    conflict = _resource_conflict(
        (use for start, effect in zip(issue_cycles, effects, strict=True) for use in _uses(effect, start)),
        capacities,
    )
    if conflict is not None:
        resource, tick = conflict
        raise ValueError(f"resource {resource} over capacity at cycle {tick}")


def _verify_plan(kernel, plan, *, model_identity, clock, check):
    if type(plan) is not PlanOp:
        raise ValueError("timing decisions require schedule.plan")
    plan.verify()
    if (
        not isinstance(model_identity, str)
        or not model_identity
        or not isinstance(clock, str)
        or not clock
        or len(plan.body.blocks) != 1
        or plan.attributes
        != {
            "kernel_sha256": StringAttr(kernel.digest()),
            "timing_model": StringAttr(model_identity),
        }
    ):
        raise ValueError("timing decisions differ from the current kernel or selected model")
    handles, issues, completions, overlap = {}, {}, {}, {}
    drain = None
    targets = {f"call:{index}": index for index in range(len(kernel.body))}
    for operation in plan.body.block.ops:
        if operation.attributes:
            raise ValueError("unknown timing decision attributes")
        if type(operation) is BindOp:
            if operation.target.data not in targets:
                raise ValueError("timing binding is unknown or repeated")
            handles[operation.handle] = targets.pop(operation.target.data)
        elif type(operation) is TimeAnnotationOp:
            if operation.target not in handles or operation.clock.data != clock:
                raise ValueError("time annotation has an unbound target or different clock")
            target = handles[operation.target]
            annotations = issues if operation.event.data == "issue" else completions
            if target in annotations:
                raise ValueError("repeated timing annotation")
            annotations[target] = operation.cycle.value.data
        elif type(operation) is DrainOp:
            if drain is not None or operation.clock.data != clock:
                raise ValueError("repeated drain or different clock")
            drain = operation.cycle.value.data
        elif type(operation) is OverlapOp:
            if operation.first not in handles or operation.second not in handles:
                raise ValueError("overlap has an unbound target")
            pair = tuple(sorted((handles[operation.first], handles[operation.second])))
            if pair in overlap:
                raise ValueError("repeated overlap decision")
            overlap[pair] = operation.mode.data
        else:
            raise ValueError("unconsumed timing decision")
    if set(issues) != set(range(len(kernel.body))):
        raise ValueError("timing plan must assign every actual instruction an issue cycle")
    starts = tuple(issues[i] for i in range(len(kernel.body)))
    ends = check(starts)
    if drain is not None and drain < max(ends):
        raise ValueError("drain precedes outstanding completion")
    if any(ends[i] != value for i, value in completions.items()):
        raise ValueError("completion annotation differs from projected effects")
    for (i, j), mode in overlap.items():
        intersects = starts[i] < ends[j] and starts[j] < ends[i]
        if intersects != (mode == "require"):
            raise ValueError("selected overlap decision is not realized")
    return starts, ends


def verify_timing_plan(kernel, plan, *, model_identity, clock, project, capacities, max_calls=1024):
    """Consume typed decisions with complete memory and capacity projections."""
    return _verify_plan(
        kernel,
        plan,
        model_identity=model_identity,
        clock=clock,
        check=lambda starts: verify_timed_block(
            kernel, starts, project=project, capacities=capacities, max_calls=max_calls
        ),
    )


def verify_issue_timing_plan(kernel, plan, *, model_identity, clock, completion, distance, max_calls=1024):
    """Check actual instruction pair distances and fixed-latency annotations.

    This deliberately establishes only issue spacing. The target must separately
    check resource reservations, event-driven DMA completion and control flow.
    Both callbacks consume current Call operands, never candidate-supplied facts.
    ``distance`` must cover every ordered pair, including zero-distance pairs.
    """
    _check_block(kernel, max_calls)

    def check(starts):
        ages = tuple(completion(call) for call in kernel.body)
        if any(type(age) is not int or age <= 0 for age in ages):
            raise ValueError("unknown fixed-latency completion")
        for j, later in enumerate(kernel.body):
            for i, earlier in enumerate(kernel.body[:j]):
                minimum = distance(earlier, later)
                if type(minimum) is not int or minimum < 0:
                    raise ValueError("unknown or invalid pair issue distance")
                if starts[j] - starts[i] < minimum:
                    raise ValueError(f"pair issue distance violated between calls {i} and {j}")
        return tuple(start + age for start, age in zip(starts, ages))

    return _verify_plan(kernel, plan, model_identity=model_identity, clock=clock, check=check)


def make_timing_plan(kernel, starts, *, model_identity, clock, overlaps=(), completions=None, drain=None):
    """Build typed, kernel-bound decisions; callers still run a selected checker."""
    if not isinstance(model_identity, str) or not model_identity or not isinstance(clock, str) or not clock:
        raise ValueError("timing decisions require a model and a clock")
    if len(starts) != len(kernel.body) or any(type(t) is not int or t < 0 for t in starts):
        raise ValueError("one nonnegative issue time per instruction required")
    if completions is not None and (
        len(completions) != len(starts) or any(type(t) is not int or t < 0 for t in completions)
    ):
        raise ValueError("one nonnegative completion cycle per instruction required")
    operations, handles = [], []
    for index, start in enumerate(starts):
        bind = BindOp(result_types=[HandleType()], properties={"target": StringAttr(f"call:{index}")})
        handles.append(bind.handle)
        operations.append(bind)
        times = {"issue": start}
        if completions is not None:
            times["complete"] = completions[index]
        for event, cycle in times.items():
            properties = {"event": StringAttr(event), "clock": StringAttr(clock), "cycle": IntegerAttr(cycle, i64)}
            operations.append(TimeAnnotationOp(operands=[bind.handle], properties=properties))
    if drain is not None:
        if type(drain) is not int or drain < 0:
            raise ValueError("nonnegative drain cycle required")
        operations.append(DrainOp(properties={"clock": StringAttr(clock), "cycle": IntegerAttr(drain, i64)}))
    for first, second, mode in overlaps:
        if any(type(i) is not int or not 0 <= i < len(handles) for i in (first, second)):
            raise ValueError("overlap index outside kernel")
        operands = [handles[first], handles[second]]
        operations.append(OverlapOp(operands=operands, properties={"mode": StringAttr(mode)}))
    result = PlanOp(
        properties={"sym_name": StringAttr("timed")},
        attributes={
            "kernel_sha256": StringAttr(kernel.digest()),
            "timing_model": StringAttr(model_identity),
        },
        regions=[Region(Block(operations))],
    )
    result.verify()
    return result


def _advances(kernel, issue_gap):
    gaps = tuple(issue_gap(call) for call in kernel.body)
    if any(type(gap) is not int or gap < 0 for gap in gaps):
        raise ValueError("unknown or negative natural issue advance")
    return gaps


def schedule_fixed_block(
    kernel, *, project, capacities, issue_gap, model_identity, clock, mode="overlap", max_calls=1024
):
    """Return verified issue/completion/overlap decisions and an explicit drain.

    The caller proves drained entry and supplies complete physical effects.
    ``serial`` completes each instruction before the next. ``overlap`` retains
    issue order but places independent work at resource-feasible times.
    """
    if mode not in ("serial", "overlap"):
        raise ValueError("select serial or overlap scheduling")
    effects = _effects(kernel, project, max_calls)
    gaps = _advances(kernel, issue_gap)
    _check_capacities(capacities)
    starts, reserved = [], []
    for i, effect in enumerate(effects):
        if _resource_conflict(_uses(effect, 0), capacities) is not None:
            raise ValueError("instruction alone exceeds resource capacity")
        lower = starts[-1] + gaps[i - 1] if i else 0
        if mode == "serial" and i:
            lower = max(lower, starts[-1] + effects[i - 1].complete)
        for j, earlier in enumerate(effects[:i]):
            for distance in _dependences(earlier, effect):
                lower = max(lower, starts[j] + distance)
        # Issue order makes expired reservations irrelevant for all later calls.
        reserved = [use for use in reserved if use[2] > lower]
        # Feasibility can improve only when an earlier reservation ends at the
        # beginning of one of the new reservations. No per-cycle search bound.
        candidates = {lower}
        for resource, _begin, end, _amount in reserved:
            for use in effect.resources:
                if resource == use.resource and end - use.begin >= lower:
                    candidates.add(end - use.begin)
        start = next(
            (t for t in sorted(candidates) if _resource_conflict((*reserved, *_uses(effect, t)), capacities) is None),
            None,
        )
        if start is None:
            raise ValueError("no resource-feasible source-order schedule")
        starts.append(start)
        reserved.extend(_uses(effect, start))
    ends = tuple(t + effect.complete for t, effect in zip(starts, effects, strict=True))
    overlaps = tuple((i, i + 1, "require" if ends[i] > starts[i + 1] else "forbid") for i in range(len(starts) - 1))
    drain = max(*ends, starts[-1] + gaps[-1])
    plan = make_timing_plan(
        kernel, starts, model_identity=model_identity, clock=clock, overlaps=overlaps, completions=ends, drain=drain
    )
    verify_timing_plan(
        kernel, plan, model_identity=model_identity, clock=clock, project=project,
        capacities=capacities, max_calls=max_calls,
    )
    return plan


@dataclass(frozen=True)
class TimedEmission:
    """Emitted kernel with positions indexed by the original source instruction."""

    kernel: Kernel
    source_positions: tuple[int, ...]


def _checked_issues(source, plan, **checks):
    starts, _ = verify_timing_plan(source, plan, **checks)
    drains = [op.cycle.value.data for op in plan.body.block.ops if type(op) is DrainOp]
    if len(drains) != 1:
        raise ValueError("materialization requires one explicit drain")
    return starts, drains[0]


def verify_timed_emission(
    source, plan, emission, *, project, capacities, issue_gap, model_identity, clock, max_calls=8192
):
    """Recompute issues from actual calls; padding cannot certify its own delay.

    Final binary decoding must recover this stream before a hardware verdict.
    This function establishes correspondence to calls, not unseen binary bytes.
    """
    starts, drain = _checked_issues(
        source, plan, model_identity=model_identity, clock=clock, project=project,
        capacities=capacities, max_calls=max_calls,
    )
    return _check_emission(source, emission, starts, drain, project, capacities, issue_gap, max_calls)


def _check_emission(source, emission, starts, drain, project, capacities, issue_gap, max_calls):
    if type(emission) is not TimedEmission or type(emission.kernel) is not Kernel:
        raise ValueError("typed emitted kernel required")
    actual = emission.kernel
    positions = emission.source_positions
    if (
        actual.name != source.name
        or actual.args != source.args
        or actual.attrs != source.attrs
        or type(positions) is not tuple
        or len(positions) != len(source.body)
        or any(type(i) is not int or not 0 <= i < len(actual.body) for i in positions)
        or len(set(positions)) != len(positions)
    ):
        raise ValueError("emission source correspondence differs")
    effects = _effects(actual, project, max_calls)
    gaps = _advances(actual, issue_gap)
    ticks, tick = [], 0
    selected = set(positions)
    for i, (effect, gap) in enumerate(zip(effects, gaps, strict=True)):
        ticks.append(tick)
        if i not in selected and (gap <= 0 or effect.accesses or effect.complete > gap):
            raise ValueError("inserted delay has effects or outlives its issue advance")
        tick += gap
    if tuple(actual.body[i] for i in positions) != source.body or tuple(ticks[i] for i in positions) != starts:
        raise ValueError("emitted calls or issue cycles differ from selected plan")
    if tick != drain:
        raise ValueError("emitted tail does not realize drain")
    # The plan checked memory order against the original payload. Checking it
    # against issue order again would reverse a dependence for a delayed read.
    # Padding has no byte effects, but still competes for resources.
    _check_resources(effects, ticks, capacities)
    return tuple(ticks), tick


def materialize_timing_plan(
    kernel, plan, *, delay, project, capacities, issue_gap, model_identity, clock, max_calls=8192
):
    """Emit in selected issue order and fill gaps with target-selected calls.

    ``delay(cycles)`` returns a bounded tuple of actual target instructions. Its
    natural advances must exactly cover the requested gap. No silent rounding.
    """
    starts, drain = _checked_issues(
        kernel, plan, model_identity=model_identity, clock=clock, project=project,
        capacities=capacities, max_calls=max_calls,
    )
    calls, positions, tick = [], [None] * len(starts), 0

    def pad(until):
        nonlocal tick
        if until < tick:
            raise ValueError("plan violates natural issue advance")
        if until == tick:
            return
        extra = delay(until - tick)
        if type(extra) is not tuple or not extra or any(type(c) is not Call for c in extra):
            raise ValueError("delay must return a nonempty tuple of target calls")
        if len(calls) + len(extra) > max_calls:
            raise ValueError("emission exceeds call budget")
        advances = _advances(replace(kernel, body=extra), issue_gap)
        if any(gap <= 0 for gap in advances) or sum(advances) != until - tick:
            raise ValueError("delay does not realize requested cycles")
        calls.extend(extra)
        tick = until

    gaps = _advances(kernel, issue_gap)
    # Map every issue back to the original instruction, even after a backend reorder.
    for index in sorted(range(len(starts)), key=starts.__getitem__):
        pad(starts[index])
        positions[index] = len(calls)
        calls.append(kernel.body[index])
        tick += gaps[index]
    pad(drain)
    emission = TimedEmission(replace(kernel, body=tuple(calls)), tuple(positions))
    _check_emission(kernel, emission, starts, drain, project, capacities, issue_gap, max_calls)
    return emission


def _launches(kernel):
    if type(kernel) is not Kernel or check_structure(kernel) or has_carried_events(kernel.body):
        raise ValueError("completion needs a well-formed source without loop-carried events")
    launches = []

    def walk(body, prefix):
        for i, statement in enumerate(body):
            path = (*prefix, str(i))
            if type(statement) is Loop:
                walk(statement.body, path)
            elif type(statement) is not Call:
                raise ValueError("unknown completion source statement")
            elif statement.produces is not None:
                if type(statement.produces) is not str or not statement.produces:
                    raise ValueError("nonempty source completion token required")
                launches.append("call:" + "/".join(path))

    walk(kernel.body, ())
    return launches


def make_completion_plan(kernel):
    """Bind one mandatory immediate completion decision to each source launch."""
    operations = []
    for target in _launches(kernel):
        bind = BindOp(result_types=[HandleType()], properties={"target": StringAttr(target)})
        operations.extend((bind, AwaitCompletionOp(operands=[bind.handle])))
    plan = PlanOp(
        properties={"sym_name": StringAttr("complete_each_launch")},
        attributes={"kernel_sha256": StringAttr(kernel.digest())},
        regions=[Region(Block(operations))],
    )
    plan.verify()
    return plan


def apply_completion_plan(kernel, plan, *, wait):
    """Insert target wait calls in place; preserve counted loops and annotations.

    ``wait(launch)`` must return a concrete call carrying exactly the launch's
    completion token in ``awaits``. Target-specific verification still proves its
    physical completion semantics; a matching token alone is not that proof.
    """
    launches = set(_launches(kernel))
    if type(plan) is not PlanOp:
        raise ValueError("completion decisions require schedule.plan")
    plan.verify()
    if len(plan.body.blocks) != 1 or plan.attributes != {"kernel_sha256": StringAttr(kernel.digest())}:
        raise ValueError("completion plan differs from current kernel")
    handles, selected = {}, set()
    unbound = launches.copy()
    for op in plan.body.block.ops:
        if op.attributes:
            raise ValueError("unknown completion decision attributes")
        if type(op) is BindOp:
            target = op.target.data
            if target not in unbound:
                raise ValueError("unknown or repeated completion binding")
            unbound.remove(target)
            handles[op.handle] = target
        elif type(op) is AwaitCompletionOp:
            target = handles.get(op.target)
            if target is None or target in selected:
                raise ValueError("unbound or repeated completion wait")
            selected.add(target)
        else:
            raise ValueError("unconsumed completion decision")
    if selected != launches:
        raise ValueError("every asynchronous launch requires a completion wait")

    def rewrite(body, prefix):
        result = []
        for i, statement in enumerate(body):
            path = (*prefix, str(i))
            if type(statement) is Loop:
                result.append(replace(statement, body=rewrite(statement.body, path)))
                continue
            result.append(statement)
            if "call:" + "/".join(path) in selected:
                completion = wait(statement)
                if (
                    type(completion) is not Call
                    or completion.produces is not None
                    or completion.awaits != (statement.produces,)
                ):
                    raise ValueError("target wait must await exactly the source completion token")
                result.append(completion)
        return tuple(result)

    result = replace(kernel, body=rewrite(kernel.body, ()))
    if check_structure(result):
        raise ValueError("target wait produced malformed completion code")
    return result
