"""The round brief: the loop's memory, handed to the agent at the start of each round.

It is rebuilt from the recorded rounds every time, so it never drifts from what
was actually graded. How much it says is the experiment's feedback level
(``experiment.feedback_level``, see :data:`merlin.agent.config.FEEDBACK_LEVELS`);
each level adds to the one before:

``verdict``      a table of rounds with passed or not and how many checks pass; no
                 check names, details or grader summary, and regressions only as a count.
``checks``       the default: the table with score and top tier, the grader summary,
                 the checks failing now with their details, the checks that used to
                 pass (regressions), and the advisory tiers' results under a heading
                 that says they do not gate.
``performance``  the last round's cycles per tier (geomean, per program, speedup over
                 the baseline), each labelled with its fidelity and engine, and a cycles
                 column per measuring tier in the table. Only correct programs have
                 cycles. Numbers of different fidelity or engine are never set against
                 each other; a change of engine or fidelity between rounds is stated.
``profile``      the engines' profile measurements (``metrics.profile_by_program``:
                 busy cycles per unit, utilization, instruction mix, trace files), capped.

Every level keeps the agent's own last report, the reviewer's findings and the
timeout note. Final tiers never appear at any level: they run only after the run
stops. What the agent learns from its own tools (the ``oot`` tool's ``oot_run``
action, and ``oot_status`` / ``oot_result`` for runs it sends to the background) is part of
its grant, not of this feedback, and no level changes it. The brief lists no tools: the
agent sees each granted action's description in its tool list and its guide in
``prompts/tools/``.

With background grading (``grader.background``) some rounds may not be graded yet when the
brief is built. Every grade finished by then is shown; the others appear in the table as
``pending``, and the verdict sections (summary, failing checks, regressions, performance)
describe the latest graded round, which the brief names.

A run with an objective (:class:`merlin.agent.config.Objective`) adds an objective section at
every level (:func:`objective_brief`): each round's score, or ``regression`` when it failed a
gating tier; the incumbent (the best round so far, which the run keeps); what counts as an
improvement; and the budget left.

A run the stage driver started (:mod:`merlin.agent.stages`) adds its stage section
(``config.stage_brief``: the stage goal, the regression gates, the incumbent, the budget, the
arm's focus) to every brief.

Optional additions to the brief include

- an operator notice: ``<run_dir>/notice.md``, if present, is appended once and
  then moved into the round directory, which records that it was delivered;
- the ``unused-tools`` feedback treatment (``experiment.feedback``): the granted
  Merlin tools the author did not call last round;
- the ``diagnosis`` treatment: what the timed programs spend their cycles on (:func:`diagnosis_brief`);
- the ``library`` treatment: the same, with the library passes that relieve it on this design.

The priority pilot varies only the advice accompanying a common cycle report.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from time import time
from typing import TYPE_CHECKING, Any

from merlin.agent import priorities, prompts
from merlin.agent.codex.transcript import clip
from merlin.agent.config import DEFAULT_FEEDBACK_LEVEL, FEEDBACK_LEVELS, PRIORITY_FEEDBACK, Objective, RunConfig
from merlin.agent.nodes.steps.decide import repeated_failures, score, stagnation, turn_seconds
from merlin.agent.nodes.steps.grade import Check, Verdict
from merlin.agent.state import RunState

if TYPE_CHECKING:
    from merlin.agent.nodes.steps.base import RoundContext

MAX_FAILURES = 12
DETAIL_CAP = 1200
NOTICE = "notice.md"
TEAM_FEEDBACK = "team-feedback.md"
MAX_CYCLE_COLUMNS = 3
MAX_PROGRAMS = 8
MAX_PROFILE_PROGRAMS = 6
MAX_PROFILE_ITEMS = 8
PROFILE_LINE_CAP = 600
PROFILE_CAP = 4000


def _at_least(level: str, floor: str) -> bool:
    order = list(FEEDBACK_LEVELS)
    return order.index(level) >= order.index(floor)


def build(state: RunState, level: str = DEFAULT_FEEDBACK_LEVEL, *, group_failures: bool = False,
          cycle_report: bool = False) -> str | None:
    """The feedback brief from the recorded rounds (or the seed's grade before round 0)."""
    if not state.rounds:
        return seed_brief(state.seed, level, group_failures=group_failures) if (state.seed or {}).get("verdict") else None
    names = _at_least(level, "checks")
    graded = [r for r in state.rounds if not r.pending]
    columns = _cycle_columns(graded) if _at_least(level, "performance") else []
    if names:
        head = "| round | passed | checks | score | top tier |" + "".join(f" {c.header} |" for c in columns)
        lines = ["# Grading feedback", "", head, "|---|---|---|---|---|" + "---|" * len(columns)]
    else:
        lines = ["# Grading feedback", "", "| round | passed | checks |", "|---|---|---|"]
    for r in state.rounds:
        if r.pending:
            lines.append(f"| {r.index} | pending |" + " - |" * (len(columns) + 3 if names else 1))
            continue
        v = r.verdict_obj
        status = "error" if v.error else ("yes" if v.passed else "no")
        if not names:
            lines.append(f"| {r.index} | {status} | {v.tally} |")
            continue
        lines.append(
            f"| {r.index} | {status} | {v.tally} | "
            f"{'' if v.score is None else f'{v.score:.3g}'} | {v.tier or '-'} |"
            + "".join(f" {c.cell(r.index)} |" for c in columns)
        )
    if columns:
        lines += _column_legend(columns)
    lines += _pending_lines(state.rounds, graded)
    if graded:
        lines += _verdict_lines(graded, level, group_failures=group_failures, cycle_report=cycle_report)
    lines += _round_lines(state.rounds[-1])
    return "\n".join(lines) + "\n"


def _pending_lines(rounds, graded) -> list[str]:
    waiting = [r.index for r in rounds if r.pending]
    if not waiting:
        return []
    named = ", ".join(map(str, waiting))
    which = f"round {named} is" if len(waiting) == 1 else f"rounds {named} are"
    latest = (f"The latest finished grade is round {graded[-1].index}'s, and what follows describes it."
              if graded else "No round has been graded yet.")  # fmt: skip
    return ["", f"The grade of {which} still running; it will appear in a later brief. {latest}"]


def _verdict_lines(graded, level: str, *, group_failures: bool = False, cycle_report: bool = False) -> list[str]:
    """What the latest graded round's verdict says, at the feedback level."""
    names = _at_least(level, "checks")
    lines: list[str] = []
    last = graded[-1]
    v = last.verdict_obj
    if v.error:
        # Grader failures are infrastructure problems; their detail may name hidden paths.
        lines += ["", "The last grade could not be computed. Treat the earlier feedback as current."]
    regressed = _regressions(graded)
    if names:
        if v.summary:
            lines += ["", "## Grader summary", "", v.summary]
        lines += _diagnostic_lines(v, group=group_failures, index=last.index)
        if regressed:
            lines += ["", "## Regressions", "", "These passed in an earlier round and fail now:", ""]
            lines += [f"- `{name}`" for name in regressed]
        lines += _side_lines(v)
    elif regressed:
        n = len(regressed)
        counted = "1 check that passed in an earlier round fails" if n == 1 else f"{n} checks that passed earlier fail"
        lines += ["", "## Regressions", "", f"{counted} now."]
    if _at_least(level, "performance"):
        lines += _performance_lines(graded, cycle_report=cycle_report)
    if _at_least(level, "profile"):
        lines += _profile_lines(last.index, v)
    return lines


def _round_lines(last) -> list[str]:
    """What the latest round left besides its grade: the author's report, the review, a timeout."""
    lines: list[str] = []
    report = last.report or {}
    if report.get("summary"):
        lines += ["", "## Your last report", "", str(report["summary"])]
        steps = report.get("next_steps") or []
        lines += [f"- {s}" for s in steps]
    review = last.notes.get("reviewer") or {}
    if review.get("findings"):
        lines += ["", "## Reviewer findings", ""]
        lines += [f"- {clip(str(f), DETAIL_CAP)}" for f in review["findings"][:MAX_FAILURES]]
    if last.turn_status == "timed_out":
        lines += [
            "",
            "Your last turn hit the time limit. Your edits were kept; finish them before starting anything new.",
        ]
    return lines


def seed_brief(seed: dict, level: str = DEFAULT_FEEDBACK_LEVEL, *, group_failures: bool = False) -> str:
    """The first brief of a seeded run: where it starts, and the seed's grade before round 0."""
    verdict = Verdict.from_dict(seed["verdict"])
    if verdict.error:
        grade = "The grader could not score it (grader error)."
    else:
        state = "passed" if verdict.passed else "failed"
        grade = f"It {state} {verdict.tally} checks."
        if _at_least(level, "checks"):
            failing = _diagnostic_lines(verdict, group=group_failures)
            grade += "\n".join(["", *([""] if failing else []), *failing, *_side_lines(verdict)])
    text = prompts.render("turns/seed", source=seed["source"], commit=seed["commit"][:12], grade=grade)
    return text + "\n"


def _command_feedback(record, objective):
    """Explain an unscored measurement without forwarding private grader output."""
    from merlin.verification.command_replay import describe

    verdict = record.verdict_obj
    if verdict.error or not verdict.passed or not record.audit.get("clean", True):
        return None
    for tier in objective.tiers:
        result = verdict.measured.get(tier, {})
        if result.get("passed") is not False or result.get("error"):
            continue
        profiles = (result.get("metrics") or {}).get("profile_by_program") or {}
        if not isinstance(profiles, Mapping):
            continue
        for profile in profiles.values():
            row = profile.get("command_mismatch") if isinstance(profile, dict) else None
            if message := describe(row):
                return (f"- Round {record.index} failed command replay in `{tier}` at zero-based command "
                        f"{row['index']}. {message} Compare the checked command IR with the emitted ISA. "
                        "Apply scheduling changes before ISA selection and verify the emitted order and operands.")
    return None


def objective_measurement(o: Objective) -> str:
    """Describe exactly the tiers combined by objective_value, excluding floor-only tiers."""
    if not o.also:
        return f"tier `{o.tier}`"
    return "the geometric mean of tiers " + ", ".join(f"`{t}`" for t in (o.tier, *o.also))


def objective_brief(state: RunState, config: RunConfig, index: int) -> str | None:
    """The objective section of round ``index``'s brief, or None when the run has no objective."""
    o = config.objective
    if o is None:
        return None
    metric = f"`{o.metric}`"
    lines = [
        "## Objective",
        "",
        f"This run optimizes {metric} as measured by {objective_measurement(o)}. Higher is better. "
        "The best score among rounds that pass all gates wins.",
    ]
    if o.metric == "peak_percent":
        lines += ["", "For each eligible program, divide ideal matrix cycles by measured whole-program cycles. "
                  "Every reduction in cycles improves that share. A missing timing in a required tier prevents "
                  "a complete score. Use the available case timings to continue tuning."]
    if o.minimums:
        floors = ", ".join(f"`{tier}` ≥ {value:g}" for tier, value in o.minimums.items())
        lines += ["", f"A scored round also needs these timing floors for {metric}: {floors}."]
    graded = [r for r in state.rounds if not r.pending]
    if state.rounds:
        lines += ["", f"| round | {o.metric} |", "|---|---|"]
        lines += [f"| {r.index} | {_score_cell(r, o)} |" for r in state.rounds]
    best = None
    for r in graded:
        value = score(r, o)
        if value is not None and (best is None or value > best[1]):
            best = (r.index, value)
    lines.append("")
    if best is None:
        lines.append("- Incumbent: none yet. No round has passed every gating tier with a score.")
    else:
        lines.append(f"- Incumbent: round {best[0]}, {o.metric} {best[1]:.4g}. It is the best score so far, "
                     "and the run keeps it as its result.")  # fmt: skip
        if graded and graded[-1].index != best[0]:
            last = graded[-1]
            value = score(last, o)
            said = f"{o.metric} {value:.4g}, no gain over the incumbent" if value is not None else _score_cell(last, o)
            lines.append(f"- Latest graded round: round {last.index}, {said}.")
        lines.append("- Any strictly higher eligible score becomes the incumbent.")
        if o.min_gain and config.budget.plateau_rounds:
            threshold = best[1] + o.min_gain * abs(best[1])
            lines.append(f"- Resetting the plateau counter requires at least {threshold:.4g} "
                         f"({o.min_gain:.0%} over the best).")
    if graded and config.experiment.feedback_level != "verdict" and score(graded[-1], o) is None:
        if message := _command_feedback(graded[-1], o):
            lines.append(message)
    if o.target is not None:
        lines.append(f"- The run stops once {o.metric} reaches {o.target:.4g}.")
    lines += _budget_lines(state, config, index)
    for restore in state.restores[-3:]:
        lines.append(f"- After round {restore['after']} the workspace was put back to round {restore['to']}'s "
                     "files (the best round at the time).")  # fmt: skip
    return "\n".join(lines) + "\n"


def _score_cell(record, objective) -> str:
    if record.pending:
        return "pending"
    v = record.verdict_obj
    if v.error:
        return "grader error"
    value = score(record, objective)
    if value is not None:
        return f"{value:.4g}"
    return "no score" if v.passed and record.audit.get("clean", True) else "regression"


def _budget_lines(state: RunState, config: RunConfig, index: int) -> list[str]:
    b = config.budget
    remaining = None if config.authoring_deadline is None else max(0, int(config.authoring_deadline - time()))
    limit = turn_seconds(state, b, remaining)
    lines = [f"- This turn has at most {limit:g} s. Leave time to finish and report your change."]
    if config.early_tuning:
        lines.append("- Submit a coherent compiler change as soon "
                     "as one device case works. Independent grading overlaps the next turn.")
        if getattr(config, "concurrent_tuning", False):
            lines.append("- End the turn to publish the snapshot. The controller starts a performance worker for "
                         "each family after its first verified public device case. Continue correctness work. "
                         "Avoid duplicating their tuning.")
    if b.max_rounds is not None:
        left = max(0, b.max_rounds - index)
        lines.append(f"- Budget left: {left} round{'' if left == 1 else 's'}, this one included.")
    if b.plateau_rounds:
        stall = max(1, b.plateau_rounds - state.stalled_rounds)
        lines.append(f"- The run stops after {stall} more round{'' if stall == 1 else 's'} without an improvement.")
    if b.restore_after:
        lines.append(f"- After {b.restore_after} rounds in a row that do not count, the workspace is put back "
                     "to the incumbent's files.")  # fmt: skip
    if remaining is not None:
        lines.append(f"- About {remaining:,} seconds remain on the stage authoring wall clock.")
    if b.max_wall_s is not None:
        seconds = max(0, int(b.max_wall_s - state.active_wall_s))
        lines.append(f"- About {seconds:,} seconds remain under the agent-active time cap.")
    if b.max_total_tokens is not None:
        lines.append(f"- Tokens left: {max(0, b.max_total_tokens - state.total_tokens):,}.")
    return lines


def unused_tools(state: RunState, tools: Mapping[str, tuple[str, ...]]) -> str | None:
    """The ``unused-tools`` treatment: granted Merlin tools with no call last round, or None."""
    if not state.rounds or not tools:
        return None
    calls = state.rounds[-1].tool_calls
    # A call may be counted under the tool, its action, or a qualified name such as merlin.cca_lift.
    called = set(calls) | {name.replace("__", ".").rsplit(".", 1)[-1] for name in calls}
    unused = [name for name, actions in tools.items() if name not in called and not called & set(actions)]
    if not unused:
        return None
    names = ", ".join(f"`{name}`" for name in unused)
    return f"## Tools you did not use\n\nGranted Merlin tools you did not call last round: {names}.\n"


def _host_gap_lines(timed: list[Measure]) -> list[str]:
    """Rank by coverage and show the largest static example, without estimating time saved."""
    routes = {}
    for measure in timed:
        profiles = measure.metrics.get("profile_by_program") or {}
        for program in sorted(measure.timed):
            activity = (profiles.get(program) or {}).get("activity") or {}
            for gap in (activity.get("placement") or {}).get("host_gaps", ()):
                key = tuple(gap.get(k) for k in ("unit", "mapping", "form", "operation", "schedule", "relu"))
                routes.setdefault(key, {})[measure.name, program] = gap
    if not routes:
        return []

    def size(gap):
        return gap.get("static_output_elements", 0), gap["sites"]

    def priority(item):
        _, programs = item
        return len(programs), max(map(size, programs.values()))

    lines = ["### Device routes missing from the backend", "",
             "Check the selected placement. Implement and verify each route before declaring support."]
    for key, programs in sorted(routes.items(), key=priority, reverse=True)[:3]:
        unit, mapping, form, operation, schedule, relu = key
        route = " / ".join(x for x in (form, operation, schedule, "ReLU" if relu else None) if x)
        (tier, program), gap = max(programs.items(), key=lambda pair: size(pair[1]))
        volume = ""
        if "static_output_elements" in gap:
            shape = "×".join(map(str, gap["example_shape"]))
            volume = f" ({shape}). These sites produce {gap['static_output_elements']:,} static output elements"
        coverage = "1 timed program" if len(programs) == 1 else f"{len(programs)} timed programs"
        sites = "1 host site needs" if gap["sites"] == 1 else f"{gap['sites']} host sites need"
        lines.append(f"- {coverage}. In {tier} `{program}`, {sites} `{unit}.{mapping}` "
                     f"via `{route}`, including `{gap['example']}`{volume}.")
    return lines


def _recent_stalls(measure, verdicts):
    earlier = (m for v in verdicts if not v.error for m in _measures(v)
               if (m.tier, m.advisory) == (measure.tier, measure.advisory))
    return priorities.recent_stalls(measure, earlier)


def _selected_traffic(activity):
    """Contrast the static choice with data traffic in this execution."""
    placement = activity.get("placement") or {}
    selected = [group for group in placement.get("fusion", ())
                if type(group.get("selected")) is int and group["selected"] > 0]
    if not selected:
        return ""
    traffic = activity.get("traffic_bytes") or {}
    streams = []
    for role, label in (("host_data", "host data"), ("device", "device")):
        counts = traffic.get(role) or {}
        if all(type(counts.get(k)) is int and counts[k] >= 0 for k in ("read", "write")):
            streams.append(f"{label} {counts['read']:,} B read / {counts['write']:,} B written")
    if not streams:
        return ""
    group = max(selected, key=lambda row: row["selected"])
    return (f". Static selection includes `{group['unit']}.{group['mode']}`"
            f". Whole window — {', '.join(streams)}")


def _host_reservations(windows, examples):
    """Show the most expensive host reservations exceeding rated device demand."""
    from merlin.oot.engines.drivers.service import reservation_summary

    ranked = []
    for key, window in windows.items():
        activity, measure = examples[key]
        if activity.get("cycles") != window.cycles:
            continue
        counters = activity.get("reservations") or reservation_summary(activity)
        if not counters.get("host_exceeds_service"):
            continue
        cycles = counters["host_reservation_cycles"]
        if not window.demand < cycles <= window.cycles:
            continue
        tier, name = key
        line = (f"- {tier} `{name}` ({measure.label}) — {counters['host_resource']} reserved "
                f"{cycles:,.0f} of {window.cycles:,.0f} cycles at full capacity equivalent")
        if "device_active_lower" in counters:
            line += (f", accelerator active {counters['device_active_lower']:,}–"
                     f"{counters['device_active_upper']:,} cycles")
        ranked.append((cycles - window.demand, tier, line + _selected_traffic(activity)))
    if not ranked:
        return []
    lines = ["", "### Host reservations above rated device demand", "",
             "Host and device activity can overlap. Inspect address calculations and copies "
             "inside selected dispatches as well as the host loops around them."]
    shown = set()
    for _, tier, line in sorted(ranked, reverse=True):
        if tier not in shown:
            shown.add(tier)
            lines.append(line)
        if len(shown) == 2:
            break
    return lines


def _issue_details(activity):
    """Keep instruction counts, traffic and static site counts distinct."""
    details = []
    for group, key, label in (
        ("issue", "other_per_custom", "other instructions/custom instruction"),
        ("issue", "instructions_per_mac", "retired instructions/useful MAC"),
        ("issue", "other_per_mac", "other instructions/MAC"),
        ("movement", "loads", "load commands"),
        ("movement", "bytes_per_load", "requested read B/load incl. zero fills"),
        ("movement", "device_read_per_requested_byte", "device read B/target requested B"),
        ("movement", "read_admission_wait_cycles", "modeled device read admission wait cycles"),
        ("movement", "zero_rows", "zero rows"),
        ("movement", "stores", "store commands"),
        ("movement", "bytes_per_store", "requested write B/store"),
        ("movement", "fences", "fences"),
        ("movement", "fence_wait_cycles", "modeled fence wait cycles"),
        ("output_cost", "instructions_per_output", "instructions/output"),
        ("output_cost", "write_ratio", "× output bytes written by device"),
        ("static_device", "clipped_store_sites", "static scalar clamp/store sites"),
        ("static_device", "division_sites", "static division/remainder sites"),
        ("static_device", "mutable_global_bytes", "static writable global bytes"),
        ("static_device", "stack_bytes", "static stack allocation bytes"),
    ):
        value = (activity.get(group) or {}).get(key)
        if type(value) in (int, float) and 0 < value < float("inf"):
            details.append(f"{value:.3g} {label}")
    ratio = priorities.locality(activity).get("dram_read_per_dma_read")
    if ratio is not None:
        details.append(f"{ratio:.3g} DRAM read B/DMA read B (includes system traffic)")
    unused, padded = activity.get("unused_mac_slots"), activity.get("padded_macs")
    if type(unused) is int and type(padded) is int and 0 < unused <= padded:
        details.append(f"{unused}/{padded} unused MAC slots ({unused / padded:.1%})")
    output = activity.get("output_cost") or {}
    allocation = (activity.get("static_device") or {}).get("largest_asm_buffer_bytes")
    source, expanded = output.get("source_bytes"), output.get("full_window_bytes")
    if type(allocation) is int and allocation > 0:
        details.append(f"{allocation} B largest stored stack buffer passed to inline assembly")
        if type(source) is int and type(expanded) is int and 0 < source < expanded == allocation:
            details.append(f"matches full window expansion ({expanded / source:.3g}× input), verify packing in IR")
    inside, total = output.get("interior_positions"), output.get("positions_per_image")
    if type(inside) is int and type(total) is int and 0 <= inside <= total:
        details.append(f"{inside}/{total} interior positions/image")
    return details


def _service_lines(timed: list[Measure], earlier=()) -> list[str]:
    """Give priority to low attainment and costly gaps across measured families."""
    examples = {}
    windows, occurrences, stalls = {}, {}, {}
    inconsistent = 0
    for measure in timed:
        profiles = measure.metrics.get("profile_by_program") or {}
        recent = _recent_stalls(measure, earlier)
        counts = measure.metrics.get("application_occurrences_by_program") or {}
        for program in sorted(measure.timed):
            activity = (profiles.get(program) or {}).get("activity") or {}
            if not (activity.get("service") or activity.get("roofline")):
                continue
            window = priorities.measured_window(measure.metrics, program)
            if window is None:
                inconsistent += 1
                continue
            key = (measure.name, program)
            examples[key] = activity, measure
            windows[key] = window
            if program in counts:
                occurrences[key] = counts[program]
            if program in recent:
                stalls[key] = recent[program]
    if not windows and not inconsistent:
        return []
    lines = ["### Modeled service demand", ""]
    if inconsistent:
        lines.append(f"Check {inconsistent} timing window(s) with inconsistent cycle counts before tuning.")
    if windows:
        lines.append("Start with low attainment and large cycle gaps. The bound uses the largest overlapping "
                     "service demand for the observed work and traffic. Gaps can include required host work.")
    if stalls:
        lines.append("Recent distinct binaries without a cycle improvement temporarily reduce priority.")
    # Show a distinct example for each family and limiting service.
    seen = set()
    for key in priorities.interleave(windows, occurrences, stalls):
        tier, program = key
        window = windows[key]
        limit = window.limit
        if (tier, limit) in seen:
            continue
        seen.add((tier, limit))
        activity, measure = examples[key]
        details = [f"{limit} {window.demand:,.0f} of {window.cycles:,.0f} cycles ({100 * window.attainment:.3g}%)",
                   f"gap {window.gap:,.0f} cycles"]
        if measure.invocation:
            details.append(measure.invocation)
        if key in occurrences:
            details.append(f"{occurrences[key]} captured occurrences")
        if key in stalls:
            details.append(f"{stalls[key]} stalled trials")
        if work := activity.get("useful_macs"):
            details.append(f"{work / window.cycles:.3g} of {work / window.demand:.3g} modeled MAC/cycle")
        details.extend(_issue_details(activity))
        compute = (activity.get("roofline") or {}).get("compute_utilization")
        if type(compute) in (int, float) and 0 <= compute <= 1:
            details.append(f"{100 * compute:.3g}% of compute peak")
        intensity = (activity.get("intensity_macs_per_byte") or {}).get("dram")
        if intensity is not None:
            details.append(f"{intensity:.3g} MAC/DRAM byte")
        streams = activity.get("streams") or {}
        limiting = streams.get(limit) or {}
        if limiting.get("unit") == "B" and limiting.get("macs_per_byte") is not None:
            details.append(f"{limiting['macs_per_byte']:.3g} MAC/{limit} byte")
        for side in ("read", "write"):
            volumes = []
            for boundary in ("dma", "device", "dram"):
                stream = streams.get(f"{boundary}.{side}") or {}
                if stream.get("unit") == "B" and stream.get("amount") is not None:
                    volumes.append(f"{boundary} {stream['amount']:,}")
            if volumes and (limit.endswith(side) or limit == "compute"):
                details.append(f"{side} bytes ({', '.join(volumes)})")
        lines.append(f"- {tier} `{program}` — " + ", ".join(details))
        if len(seen) == MAX_PROFILE_PROGRAMS:
            break
    lines += _host_reservations(windows, examples)
    candidates = priorities.ceiling_order(windows, stalls)
    if candidates:
        lines += ["", "### Could less traffic or padding change the bottleneck?", "",
                  "Hold the other rated demands fixed. Check whether the indicated reduction is legal and "
                  "possible. The change in the bound is not a prediction of cycles saved. "
                  "Compare exact outputs and elapsed cycles on the same inputs even if attainment falls."]
    for key in candidates[:2]:
        tier, program = key
        w = windows[key]
        stream = examples[key][0]["streams"][w.limit]
        unit = "padded MACs" if w.limit == "compute" else "bytes"
        lines.append(f"- {tier} `{program}` ({examples[key][1].label}) — {100 * w.attainment:.3g}% attainment. "
                     f"Reducing {w.limit} by {100 * w.sensitivity / w.demand:.2f}% "
                     f"from {stream['amount']:,} {unit} reaches {w.next_limit}. "
                     f"Modeled bound {w.demand:,.0f} → {w.crossover:,.0f} cycles.")
    return lines


def priority_brief(state: RunState, mode: str, objective: Objective | None) -> str:
    """Compare advice drawn from the same latest graded public programs."""
    verdicts = [r.verdict_obj for r in reversed(state.rounds) if not r.pending]
    if (state.seed or {}).get("verdict"):
        verdicts.append(Verdict.from_dict(state.seed["verdict"]))
    for i, verdict in enumerate(verdicts):
        if verdict.error:
            continue
        timed = [m for m in _measures(verdict) if not m.advisory and m.timed
                 and (objective is None or m.tier in objective.tiers)]
        if not timed:
            continue
        return _priorities(mode, timed, verdicts[i + 1:])
    return ""


def _priorities(mode, timed, earlier=()):
    if mode == "roofline":
        return "\n".join(_service_lines(timed, earlier))
    nominal = mode == "nominal-utilization"
    rows = []
    for m in timed:
        for name in m.timed:
            cycles = m.metrics["cycles_by_program"][name]
            share = (m.metrics.get("peak_percent_by_program") or {}).get(name)
            if nominal and (type(share) not in (float, int) or not 0 <= share <= 100):
                continue
            note = f", {share:.3g}% of peak" if nominal else ""
            line = f"- {m.name} `{name}` ({m.label}) — {cycles:,} cycles{note}"
            rows.append((share if nominal else 0, -cycles, line))
    title = "Lowest share of compute peak" if nominal else "Most elapsed cycles"
    return "\n".join([f"### {title}", "", *(r[2] for r in sorted(rows)[:MAX_PROFILE_PROGRAMS])]) if rows else ""


def diagnosis_brief(state: RunState, design: Path, repo: Path, *, objective: Objective | None = None,
                    ablation: bool = False, passes: bool = False, author: bool = False) -> str | None:
    """Report observed reservations and modeled service demand for correctly timed programs.
    Suggest library ``passes`` for engines that identify their units. Before any round is
    timed, that grade is the seed's. With an ``objective``, only the tiers it scores count: correctness tiers
    also report cycles, of programs nobody asked to make faster. ``ablation``: the author has the tool that
    times one pass. ``author``: the run's author writes the lowering, and is named only the offered passes."""
    from merlin import library
    from merlin.contracts import load_design
    from merlin.oot.engines import ToolsMissing, declarations
    from merlin.oot.repository.hooks import used_entries

    verdicts = [r.verdict_obj for r in reversed(state.rounds) if not r.pending]
    if (state.seed or {}).get("verdict"):
        verdicts.append(Verdict.from_dict(state.seed["verdict"]))
    scored = None if objective is None else set(objective.tiers)
    timed, earlier = [], []
    for index, v in enumerate(verdicts):
        if v.error:
            continue
        timed = [m for m in _measures(v) if scored is None or m.tier in scored]
        if timed:
            earlier = verdicts[index + 1:]
            break
    spec = load_design(design)
    groups: dict[str, dict] = {}
    engines = []
    for m in timed:
        try:
            units = declarations.option(declarations.sims_dir(spec.name), m.metrics.get("engine")).run.get("units")
        except (ToolsMissing, ValueError, OSError):
            continue
        cycles, profiles = m.metrics.get("cycles_by_program") or {}, m.metrics.get("profile_by_program") or {}
        for program, count in cycles.items():
            busy = (profiles.get(program) or {}).get("busy_cycles")
            if not units or not busy or not count:
                continue
            work, unit, share = library.diagnose(busy, count, units)
            if work is not None:
                group = groups.setdefault(work, {"cycles": 0, "programs": {}})
                group["cycles"] += count
                group["programs"].setdefault(program, (count, unit, share))
                engines.append(m.label)
    evidence = _service_lines(timed, earlier) + _host_gap_lines(timed)
    if not groups:
        if evidence:
            return "\n".join(evidence) + "\n"
        return None
    used = used_entries(repo)
    lines = ["## What the slowest programs spend their time on", "", f"From {', '.join(dict.fromkeys(engines))}."
             + (" The passes are candidates to test, not known gains." if passes else "")]
    if evidence:
        lines += ["", *evidence]
    for work, group in sorted(groups.items(), key=lambda item: -item[1]["cycles"])[:2]:
        name, (count, unit, share) = max(group["programs"].items(), key=lambda item: item[1][0])
        more = f" and {len(group['programs']) - 1} more" if len(group["programs"]) > 1 else ""
        spent = (f"the busiest reported unit, `{unit}`, is busy {share:.0%} of the time"
                 if work == "waiting" else f"`{unit}` ({work}) is busy {share:.0%} of the time")
        lines += ["", f"### {work.capitalize()}: `{name}`{more}", "", f"In `{name}` ({count:,.0f} cycles) {spent}."]
        if not passes:
            continue
        lines.append("")
        found = library.suggest(spec, work, used=used, entries=library.offered() if author else None)
        for row in found["applicable"][:library.SUGGESTED]:
            how = "" if row["family"] == "global" else f" Call `{row['call']}`."
            lines.append(f"- `{row['id']}` ({row['proof']}): {row['when']}{how}")
        hidden = len(found["applicable"]) - library.SUGGESTED
        if hidden > 0:
            lines.append(f"- {hidden} more in `lib/transformations/catalog.json` with `{work}` under `relieves`.")
        lines += [f"- Not available: `{row['id']}` {row['refusal']}." for row in found["unknown"]]
        if not found["applicable"]:
            lines.append("- The library has no other pass for this on this design; write your own.")
    if passes:
        lines += ["", "Add one pass at a time and " + (
            "test it with `oot_compare(without=\"<pass name>\")`, which times your compiler with and without it. "
            "Keep it only when the decision is `keep`." if ablation else "time your compiler with and without it.")]
    return "\n".join(lines) + "\n"


def take_notice(run_dir: Path, round_dir: Path) -> str | None:
    """Move ``<run_dir>/notice.md`` into the round directory and return the round's notice section.

    The notice is moved, not copied, so it reaches exactly one round; a retried round
    reads it back from its own directory.
    """
    pending, kept = run_dir / NOTICE, round_dir / NOTICE
    if pending.is_file():
        text = pending.read_text().strip()
        if kept.is_file():  # a second notice while the round was retried
            text = kept.read_text().strip() + "\n\n" + text
        round_dir.mkdir(parents=True, exist_ok=True)
        kept.write_text(text + "\n")
        pending.unlink()
    if not kept.is_file() or not kept.read_text().strip():
        return None
    return f"## Note from the operator\n\n{kept.read_text().strip()}\n"


def _unavailable(check) -> str | None:
    if check.passed is None:
        return "unmeasured"
    detail = check.detail or ""
    if "bwrap: Can't bind mount" in detail:
        return "sandbox"
    if detail.startswith("not run:"):
        return "skipped"
    return None


def _diagnostic_lines(verdict, *, group: bool, index: int | None = None) -> list[str]:
    """Give failed checks a separate display budget. Keep every grade unchanged."""
    failures, unmeasured, skipped, sandbox = [], [], [], []
    buckets = {None: failures, "unmeasured": unmeasured, "skipped": skipped, "sandbox": sandbox}
    for check in verdict.failing():
        buckets[_unavailable(check)].append(check)
    lines = []
    if failures:
        if index is not None:
            lines += ["", f"## Failing checks after round {index}", ""]
        lines += _check_lines(failures, group=group)
    if unmeasured:
        lines += ["", "## Not measured" + ("" if index is None else f" after round {index}"), "",
                  "The time limit stopped the simulator first, so nobody saw a wrong answer. These do not pass "
                  "until they are measured.", ""]  # fmt: skip
        lines += _check_lines(unmeasured, group=group)
    if sandbox:
        lines += ["", "## Sandbox launch failures", "",
                  "A bind mount failed before compilation. These checks need a new grade.", ""]
        lines += [f"- `{check.name}`" for check in sandbox[:MAX_FAILURES]]
    if skipped:
        lines += ["", "## Checks not run", ""]
        lines += _check_lines(skipped, group=True)
    return lines


def _check_lines(failing, *, group: bool = False) -> list[str]:
    groups = {}
    for check in failing:
        key = (check.name.partition("/")[0], check.detail) if group and check.detail else (check.name, "")
        groups.setdefault(key, []).append(check)
    ordered = list(groups.values())
    if len(ordered) > MAX_FAILURES:
        # Give each failing tier a turn before repeating diagnostics from the same tier.
        from itertools import zip_longest

        tiers = {}
        for checks in ordered:
            tiers.setdefault(checks[0].name.partition("/")[0], []).append(checks)
        ordered = [checks for layer in zip_longest(*tiers.values()) for checks in layer if checks]
    lines = []
    for checks in ordered[:MAX_FAILURES]:
        first, *rest = checks
        entry = f"- `{first.name}`" + (f": {clip(first.detail, DETAIL_CAP)}" if first.detail else "")
        lines.append(entry + (f" ({len(rest)} more with this diagnostic)" if rest else ""))
    remaining = sum(len(checks) for checks in ordered[MAX_FAILURES:])
    if remaining:
        lines.append(f"- ... and {remaining} more")
    return lines


def _regressions(graded) -> list[str]:
    """Checks failing in the latest graded round that passed in an earlier one."""
    if len(graded) < 2:
        return []
    ever_passed = {c.name for r in graded[:-1] for c in r.verdict_obj.checks if c.passed}
    return [c.name for c in graded[-1].verdict_obj.failing() if c.name in ever_passed and not _unavailable(c)]


# ---- tiers outside the ladder ------------------------------------------------------------------------


def _side_lines(v: Verdict) -> list[str]:
    """What the tiers outside the ladder found: they never gate, but a failed measurement has no score."""
    lines = []
    for title, note, tiers in (
        ("Measured tiers", "These run once every gate passes. A failing check here leaves the round without that "
         "tier's score.", v.measured),
        ("Advisory tiers (do not gate)", "These run every round after the grading ladder. They never decide whether "
         "a round passes, its score, or when the run stops.", v.advisory),
    ):  # fmt: skip
        if tiers:
            lines += ["", f"## {title}", "", note, ""]
        for name, data in tiers.items():
            a = Verdict.from_dict(data)
            if a.error:
                lines.append(f"- `{name}`: could not be computed (grader error); it does not affect the run.")
                continue
            count = f"{a.tally} checks pass" if a.checks else ("passed" if a.passed else "failed")
            lines.append(f"- `{name}`: {count}" + (f". {clip(a.summary, DETAIL_CAP)}" if a.summary else ""))
            failing = [Check(f"{name}/{c.name}", c.passed, c.detail) for c in a.failing()]
            lines += ["  " + line for line in _check_lines(failing)]
    return lines


# ---- performance ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Measure:
    """One tier's measurement in one round: its metrics, which carry cycles, engine and fidelity."""

    tier: str
    metrics: dict[str, Any]
    advisory: bool = False

    @property
    def name(self) -> str:
        return f"`{self.tier}`" + (" (advisory)" if self.advisory else "")

    @property
    def cycles(self) -> float | None:
        c = self.metrics.get("cycles")
        return c if isinstance(c, (int, float)) and not isinstance(c, bool) and c > 0 else None

    @property
    def timed(self) -> frozenset[str]:
        from merlin.oot.grading.measurement import genuine_cycles

        values = self.metrics.get("cycles_by_program") or {}
        return frozenset(program for program, cycles in values.items() if genuine_cycles(cycles))

    @property
    def basis(self) -> tuple[Any, ...]:
        """What must match for two measurements to be comparable: fidelity, engine and engine binary."""
        build = self.metrics.get("engine_build")
        binary = build.get("sha256") if isinstance(build, dict) else None
        return (self.metrics.get("fidelity"), self.metrics.get("engine"), binary)

    @property
    def invocation(self) -> str | None:
        from merlin.oot.grading.measurement import FIRST_PROTOCOL, WARM_PROTOCOL

        protocol = self.metrics.get("invocation_protocol")
        return {FIRST_PROTOCOL: "first call", WARM_PROTOCOL: "after one warmup"}.get(protocol)

    @property
    def label(self) -> str:
        fidelity, engine = self.metrics.get("fidelity"), self.metrics.get("engine")
        parts = [str(fidelity or "fidelity not reported"), str(engine or "engine not reported")]
        if self.invocation:
            parts.append(self.invocation)
        build = self.metrics.get("engine_build")
        if isinstance(build, dict) and build.get("pinned") is False:
            parts.append("unpinned build")
        choice = self.metrics.get("engine_choice")
        skipped = choice.get("skipped") if isinstance(choice, dict) else None
        if skipped:  # the level's preferred simulator was not usable on this host, so a later option ran
            parts.append(f"fallback: {', '.join(str(s.get('name')) for s in skipped)} not usable")
        return ", ".join(parts)


def _measures(v: Verdict) -> list[Measure]:
    """Every tier of a round verdict that reported cycles: gating tiers, then measure tiers, then advisory tiers."""
    found = [Measure(t, m) for t, m in v.metrics_by_tier.items()]
    if not v.metrics_by_tier and v.metrics:  # a verdict recorded before metrics were kept per tier
        found.append(Measure("all tiers", v.metrics))
    found += [Measure(t, a["metrics"]) for t, a in v.measured.items() if a.get("metrics")]
    found += [Measure(t, a["metrics"], True) for t, a in v.advisory.items() if a.get("metrics")]
    return [m for m in found if "cycles" in m.metrics]


@dataclass
class _Column:
    """The cycles of one tier across rounds, for the round table."""

    tier: str
    advisory: bool
    by_round: dict[int, Measure]

    @property
    def header(self) -> str:
        return f"{self.tier} cycles" + (" (advisory)" if self.advisory else "")

    def cell(self, index: int) -> str:
        m = self.by_round.get(index)
        return "-" if m is None or m.cycles is None else f"{m.cycles:,.0f}"


def _cycle_columns(graded) -> list[_Column]:
    columns: dict[tuple[str, bool], _Column] = {}
    for r in graded:
        for m in _measures(r.verdict_obj):
            key = (m.tier, m.advisory)
            columns.setdefault(key, _Column(m.tier, m.advisory, {})).by_round[r.index] = m
    return list(columns.values())[:MAX_CYCLE_COLUMNS]


def _column_legend(columns: list[_Column]) -> list[str]:
    lines = ["", "Cycles are the geometric mean over correct programs with complete timings. A dash means no measurement."]
    for c in columns:
        spans: list[tuple[int, Measure]] = []
        for index, m in sorted(c.by_round.items()):
            if (not spans or spans[-1][1].basis != m.basis
                    or spans[-1][1].metrics.get("invocation_protocol") != m.metrics.get("invocation_protocol")):
                spans.append((index, m))
        if len(spans) == 1:
            lines.append(f"- {c.header}: {spans[0][1].label}")
            continue
        parts = "; ".join(f"{m.label} from round {index}" for index, m in spans)
        reason = "The engine or fidelity" if any(m.basis != spans[0][1].basis for _, m in spans) else "The invocation protocol"
        lines.append(f"- {c.header}: {parts}. {reason} changed, so these rounds are not comparable.")
    return lines


def _readout_lines(measure: Measure) -> list[str]:
    """Correlate a placement choice with host work in the same measured window."""
    profiles = measure.metrics.get("profile_by_program") or {}
    rows = []
    for name in sorted(measure.timed):
        profile = profiles.get(name) or {}
        activity = profile.get("activity") or {}
        if activity.get("cycles") != measure.metrics["cycles_by_program"][name]:
            continue
        selected = (activity.get("placement") or {}).get("selected_readouts", {})
        kinds = [f"{selected[key]} {key.replace('_', ' ')}" for key in ("grouped", "per_column", "uniform")
                 if type(selected.get(key)) is int and selected[key] > 0]
        classes = profile.get("instruction_classes") or {}
        inst = (classes.get("cpu.int_to_fp", 0), classes.get("cpu.fp_multiply", 0), classes.get("cpu.fp_to_int", 0))
        if kinds and all(type(value) is int and value > 0 for value in inst):
            rows.append((activity["cycles"], name, ", ".join(kinds), inst))
    if not rows:
        return []
    lines = ["- Selected readouts and executed host instructions share a window. "
             "Check the emitted code to locate the conversions. Other operations may contribute."]
    for _, name, kinds, (convert, multiply, narrow) in sorted(rows, reverse=True)[:2]:
        lines.append(f"  - `{name}` — {kinds} readouts. Host integer to float {convert:,}, "
                     f"float multiply {multiply:,}, float to integer {narrow:,}.")
    return lines


def _fusion_lines(measure: Measure) -> list[str]:
    """Compare actual placement with available, potentially overlapping regions."""
    profiles = measure.metrics.get("profile_by_program") or {}
    examples = {}
    for program in sorted(measure.timed):
        activity = (profiles.get(program) or {}).get("activity") or {}
        for group in (activity.get("placement") or {}).get("fusion", ()):
            if group["selected"]:
                continue
            key = group["unit"], group["mode"]
            if key not in examples or group["offered"] > examples[key][1]["offered"]:
                examples[key] = program, group
    if not examples:
        return []
    lines = ["- Unused fusion options can overlap. Check legality and measure the full program."]
    for program, group in sorted(examples.values(), key=lambda item: -item[1]["offered"])[:3]:
        status = "preferred" if group["preferred"] else "outside the preference list"
        lines.append(f"  - `{program}` — `{group['unit']}.{group['mode']}` {status}, "
                     f"0 of {group['offered']} selected. Inspect `{group['example']}`.")
    return lines


def _transfer_lines(metrics, programs) -> list[str]:
    """Report executed row widths separately from modeled bandwidth."""
    profiles = metrics.get("profile_by_program") or {}
    lines = []
    for name in programs:
        profile = profiles.get(name) or {}
        transfers = profile.get("transfers") or {}
        observed = []
        for direction in ("load", "store"):
            record = transfers.get(direction) or {}
            count, width = record.get("commands"), record.get("max_row_bytes")
            if type(count) is int and count > 0 and type(width) is int and width > 0:
                observed.append(f"{count:,} {direction}s up to {width} B/row")
        if observed:
            lines.append(f"- `{name}` executed transfers — {', '.join(observed)}")
    return lines


def _performance_lines(graded, *, cycle_report=False) -> list[str]:
    last = graded[-1]
    measures = _measures(last.verdict_obj)
    lines = ["", f"## Performance after round {last.index}", ""]
    if not measures:
        return lines + ["No grading tier reported cycles in this round."]
    lines.append(
        "Cycles count only programs whose output was correct. Each number names its fidelity and engine; "
        "numbers of different fidelity or engine are not comparable."
    )
    for m in measures:
        lines += ["", f"### {m.name}", ""]
        by_program = m.metrics.get("cycles_by_program") or {}
        if m.cycles is None and (m.metrics.get("untimed") or m.metrics.get("lost_timing")):
            lines.append(f"- no complete cycle estimate ({m.label})")
        elif m.cycles is None:
            lines.append(f"- no correct program, so no cycles ({m.label})")
        else:
            n = len(m.timed)
            over = f"{n} correct program{'' if n == 1 else 's'}"
            lines.append(f"- geomean: {m.cycles:,.0f} cycles ({m.label}) over {over}")
        lines += _previous(graded, m, counters=not cycle_report)
        speedup, baseline = m.metrics.get("speedup"), m.metrics.get("baseline_cycles")
        if isinstance(speedup, (int, float)) and speedup:
            base = f"; baseline geomean {baseline:,.0f} cycles" if isinstance(baseline, (int, float)) else ""
            lines.append(f"- speedup over the baseline: {speedup:.3g}x geomean (same engine{base})")
        if by_program:
            speedups, shares = (m.metrics.get(f"{name}_by_program") or {} for name in ("speedup", "peak_percent"))
            timed = m.timed
            programs = by_program
            if cycle_report:
                shares = {}
                programs = sorted(timed, key=lambda p: (-by_program[p], p))
            elif len(timed) > MAX_PROGRAMS or shares or speedups or any(
                (profile.get("activity") or {}).get("service")
                for profile in (m.metrics.get("profile_by_program") or {}).values() if profile
            ):
                recent = _recent_stalls(m, (r.verdict_obj for r in reversed(graded[:-1])))
                programs = priorities.ranked_programs(m.metrics, stalls=recent)
            ordered = [(p, by_program[p]) for p in programs if p in timed]
            notes = {p: ", ".join([*([f"{speedups[p]:.3g}x"] if isinstance(speedups.get(p), (int, float)) else []),
                                   *([f"{shares[p]:.3g}% of peak"] if p in shares else [])]) for p, _ in ordered}
            shown = [f"`{p}` {c:,.0f}" + (f" ({notes[p]})" if notes[p] else "")
                     for p, c in ordered[:MAX_PROGRAMS] if isinstance(c, (int, float))]
            more = f"; ... and {len(ordered) - MAX_PROGRAMS} more" if len(ordered) > MAX_PROGRAMS else ""
            lines.append(f"- per program (cycles): {'; '.join(shown)}{more}")
            if cycle_report:
                lines += timing_gaps(m.metrics)
                continue
            lines += _transfer_lines(m.metrics, (name for name, _ in ordered[:MAX_PROGRAMS]))
            lines += _fusion_lines(m)
            lines += _readout_lines(m)
            counts = m.metrics.get("application_occurrences_by_program") or {}
            if counts:
                seen = [f"`{p}` ×{counts[p]}" for p, _ in ordered[:MAX_PROGRAMS] if p in counts]
                if seen:
                    lines.append("- Captured shape occurrences — " + ", ".join(seen))
            if shares:
                lines.append("- share of peak: the cycles the program's multiplications take on a matrix unit that "
                             "never waits, over the cycles measured")
        lines += timing_gaps(m.metrics)
    return lines


def timing_gaps(metrics: dict[str, Any], tier: str = "") -> list[str]:
    """Keep numerical correctness separate from missing evidence for a paired speedup."""
    prefix = f"- `{tier}` " if tier else "- "
    lines = []
    gaps = metrics.get("untimed") or []
    timed = Measure(tier, metrics).timed
    missing_baseline = [name for name in gaps if name in timed]
    if missing_baseline:
        shown = ", ".join(f"`{name}`" for name in missing_baseline[:MAX_PROGRAMS])
        lines.append(f"{prefix}candidate timed but baseline timing unavailable for {len(missing_baseline)} "
                     f"program(s) including {shown}.")
    untimed = [name for name in gaps if name not in timed]
    if untimed:
        shown = ", ".join(f"`{p}`" for p in untimed[:MAX_PROGRAMS])
        more = f" and {len(untimed) - MAX_PROGRAMS} more" if len(untimed) > MAX_PROGRAMS else ""
        lines.append(f"{prefix}no cycle estimate for {len(untimed)} correct program(s): {shown}{more}. "
                     "The engine could not time them. Their outputs still passed.")
        profiles = metrics.get("profile_by_program") or {}
        reasons = [(profiles.get(name) or {}).get("timing_refusal") for name in untimed]
        if "write_epoch_shared_cache" in reasons:
            lines.append(f"{prefix}shared-cache service during outstanding writes is outside the timing model. "
                         "Inspect store ranges and the next host or device access before completion. "
                         "Try staging independent reads before stores on a public witness. "
                         "Check small RTL before changing synchronization.")
        if "load_packet_mapping" in reasons:
            lines.append(f"{prefix}the timing model cannot map a posted load to local storage. "
                         "Check load width, destination and layout on a public witness. "
                         "Compare a narrower transfer with the same arithmetic.")
    lost = metrics.get("lost_timing")
    if isinstance(lost, list) and lost:
        lines.append(f"{prefix}paired speedup unavailable. Restore {len(lost)} missing baseline pair(s) "
                     "before comparing schedules.")
    return lines


def _counter_changes(previous: Measure, current: Measure) -> list[str]:
    """Summarize changes on identical timed inputs, without attributing causality."""
    from merlin.common.digest import is_sha256

    if (not is_sha256(current.metrics.get("workload_sha256")) or not current.invocation
            or not current.basis[-1] or not all((m.metrics.get("engine_build") or {}).get("pinned") is True
                                                for m in (previous, current))):
        return []
    changed = []
    for name in sorted(current.timed):
        cycles = [m.metrics["cycles_by_program"][name] for m in (previous, current)]
        if cycles[0] == cycles[1]:
            continue
        profiles = [(m.metrics.get("profile_by_program") or {}).get(name) or {} for m in (previous, current)]
        activity = [p.get("activity") or {} for p in profiles]
        if any(p.get("timing_complete") is not True or a.get("cycles") != c
               for p, a, c in zip(profiles, activity, cycles, strict=True)):
            continue
        changes = []

        def record(label, values):
            first, last = values
            if all(type(v) is int and v >= 0 for v in values) and first != last:
                changes.append(f"{label} {first:,} → {last:,}")

        record("static dispatches", [(a.get("placement") or {}).get("dispatches") for a in activity])
        record("padded MACs", [a.get("padded_macs") for a in activity])
        for direction in ("read", "write"):
            record(f"device {direction} B", [((a.get("traffic_bytes") or {}).get("device") or {}).get(direction)
                                            for a in activity])
        for command in ("load", "store", "fence"):
            record(command, [(p.get("target_commands") or {}).get(command) for p in profiles])
        record("host instructions", [a.get("host_instructions") for a in activity])
        if changes:
            change = cycles[1] - cycles[0]
            changed.append((change, name, ", ".join(changes)))
    if not changed:
        return []
    # Show the largest regression and improvement, even when the geometric mean is flat.
    rows = [max(side, key=lambda item: abs(item[0])) for side in (
        [row for row in changed if row[0] > 0], [row for row in changed if row[0] < 0]
    ) if side]
    return [f"  - `{name}` {change:+,} cycles. {details}." for change, name, details in rows]


def _previous(graded, m: Measure, *, counters=False) -> list[str]:
    """The same tier's last earlier measurement, or a warning that it was taken on another basis."""
    for r in reversed(graded[:-1]):
        for earlier in _measures(r.verdict_obj):
            if (earlier.tier, earlier.advisory) != (m.tier, m.advisory) or earlier.cycles is None:
                continue
            if earlier.basis != m.basis:
                return [
                    f"- the engine or fidelity changed since round {r.index} (then {earlier.label}); "
                    "do not compare with earlier rounds"
                ]
            if earlier.metrics.get("invocation_protocol") != m.metrics.get("invocation_protocol"):
                return [f"- Invocation protocol changed since round {r.index}. Remeasure on the same protocol."]
            if earlier.metrics.get("workload_sha256") != m.metrics.get("workload_sha256"):
                return [f"- Workload identity changed since round {r.index}. Remeasure on the same inputs."]
            if earlier.timed != m.timed:
                return [f"- The timed programs changed since round {r.index}. Compare matched programs individually."]
            lines = [f"- round {r.index}: {earlier.cycles:,.0f} cycles (same fidelity and engine)"]
            if counters:
                lines += _counter_changes(earlier, m)
            return lines
    return []


# ---- profile -------------------------------------------------------------------------------


def _profile_lines(index: int, v: Verdict) -> list[str]:
    lines = ["", f"## Engine profile after round {index}", ""]
    found = [(m, m.metrics.get("profile_by_program")) for m in _measures(v)]
    found = [(m, p) for m, p in found if isinstance(p, dict) and p]
    if not found:
        return lines + ["No engine reported profile measurements in this round."]
    body: list[str] = []
    for m, profiles in found:
        timed = m.timed
        untimed = set(m.metrics.get("untimed") or ())
        body += ["", f"### {m.name} ({m.label})", ""] if body else [f"### {m.name} ({m.label})", ""]
        for program, profile in list(profiles.items())[:MAX_PROFILE_PROGRAMS]:
            note = ""
            if program not in timed:
                if program in untimed:
                    note = " (correct, timing unavailable)"
                elif profile.get("timeout_s"):
                    note = " (simulation timed out)"
                else:
                    note = " (output not verified)"
            activity = profile.get("activity") or {}
            if activity:
                roof = activity.get("roofline") or {}
                service = activity.get("service") or roof
                from merlin.oot.engines.drivers.service import host_pressure

                detail = {
                    "cycles": activity.get("cycles"),
                    "missing": activity.get("missing"),
                    "target MAC/cycle": activity.get("macs_per_cycle"),
                    "command issue": _issue_details(activity),
                    "DRAM MAC/B": activity.get("intensity_macs_per_byte", {}).get("dram"),
                    "roof": {"fraction": service.get("fraction", roof.get("attainment")), "limit": service.get("limit", roof.get("limiting_service")), "memory/compute": service.get("memory_to_compute")},
                    "host": {**({"static fp contractions": activity["static_host_fp_contractions"]}
                                if "static_host_fp_contractions" in activity else {}),
                             **({"static copies": activity["static_host_copies"]}
                                if "static_host_copies" in activity else {}),
                             **({"data bytes": activity["traffic_bytes"]["host_data"]}
                                if "host_data" in activity.get("traffic_bytes", {}) else {}),
                             "instructions": activity.get("host_instructions"),
                             **host_pressure(activity, service),
                             "issue fraction": activity.get("resources", {}).get("cpu.issue", {}).get("active_fraction")},
                    "static integer work": activity.get("static_integer_work"),
                    "placement": activity.get("placement"),
                }
            else:
                # Raw refusal messages may include private simulator paths.
                detail = {key: value for key, value in profile.items() if key != "unresolved"}
            body.append(clip(f"- `{program}`{note}: {_value(detail)}", PROFILE_LINE_CAP))
        if len(profiles) > MAX_PROFILE_PROGRAMS:
            body.append(f"- ... and {len(profiles) - MAX_PROFILE_PROGRAMS} more programs")
    return lines + clip("\n".join(body), PROFILE_CAP).splitlines()


def _value(value: Any) -> str:
    """A profile value in one line: numbers with separators, mappings largest first, capped."""
    if isinstance(value, bool) or value is None:
        return str(value).lower()
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.3g}"
    if isinstance(value, Mapping):
        items = list(value.items())
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for _, x in items):
            items.sort(key=lambda kv: -kv[1])
        shown = [f"{k} {{{_value(x)}}}" if isinstance(x, Mapping) else f"{k} {_value(x)}"
                 for k, x in items[:MAX_PROFILE_ITEMS]]  # fmt: skip
        more = f", +{len(items) - MAX_PROFILE_ITEMS} more" if len(items) > MAX_PROFILE_ITEMS else ""
        return ", ".join(shown) + more
    if isinstance(value, (list, tuple)):
        more = f", +{len(value) - MAX_PROFILE_ITEMS} more" if len(value) > MAX_PROFILE_ITEMS else ""
        return "[" + ", ".join(_value(x) for x in value[:MAX_PROFILE_ITEMS]) + more + "]"
    return str(value)


def _progress_rows(round_dir: Path, digest: str):
    """Only evaluator-written rows for the exact snapshot. The caller chooses what to disclose."""
    for path in (round_dir / "progress").glob("*.json"):
        try:
            row = json.loads(path.read_text())
            if (isinstance(row, dict) and row.get("digest") == digest
                    and type(row.get("cycles")) is int and row["cycles"] > 0
                    and all(isinstance(row.get(k), str) for k in ("tier", "engine", "program"))):
                yield row
        except (OSError, ValueError):
            continue


def provisional(round_dir: Path, digest: str) -> list[dict]:
    """The broker exposes the same small cycle-only view to every performance treatment."""
    rows = ({k: row[k] for k in ("tier", "engine", "program", "cycles")}
            for row in _progress_rows(round_dir, digest))
    return sorted(rows, key=lambda r: (-r["cycles"], r["tier"], r["program"]))[:MAX_PROGRAMS]


def pending_brief(round_dir, digest, objective, mode):
    """Prefer objective timings. Earlier checks can diagnose costs but never earn a score."""
    rows = list(_progress_rows(round_dir, digest))
    scored = [row for row in rows if objective and row["tier"] in objective.tiers]
    groups = {}
    for row in scored or rows:
        tier = row["tier"]
        name = row["program"]
        key = tier, row["engine"], row.get("protocol")
        metrics = groups.setdefault(key, dict(
            cycles_by_program={}, profile_by_program={}, peak_percent_by_program={},
            application_occurrences_by_program={}, invocation_protocol=key[2], engine=key[1], fidelity="cycle-approx",
        ))
        metrics["cycles_by_program"][name] = row["cycles"]
        if "peak_percent" in row:
            metrics["peak_percent_by_program"][name] = row["peak_percent"]
        if "activity" in row:
            metrics["profile_by_program"][name] = {"activity": row["activity"]}
        if "occurrences" in row:
            metrics["application_occurrences_by_program"][name] = row["occurrences"]
    if not groups:
        return ""
    timed = [Measure(key[0], metrics) for key, metrics in groups.items()]
    hint = _priorities(mode, timed) or _priorities("cycles-only", timed)
    if scored:
        return hint
    return "Unscored checks only. Recheck the optimization on the objective workloads.\n\n" + hint


def live_brief(run_dir, rounds, objective, mode):
    """Keep hints visible if a grade finishes between turns. Ignore failed graders."""
    for record in reversed(rounds):
        if not record.pending:
            verdict = record.verdict_obj
            if verdict.error:
                return ""
            if any(m.timed and not m.advisory and objective and m.tier in objective.tiers
                   for m in _measures(verdict)):
                return ""  # The completed objective already has its own feedback.
        if record.digest:
            directory = run_dir / "rounds" / f"{record.index:03d}"
            hint = pending_brief(directory, record.digest, objective, mode)
            if hint:
                status = "provisional passing cases, grade pending" if record.pending else "passing checks"
                return f"## Round {record.index} · {status}\n\n{hint}"
        if not record.pending:
            break
    return ""


@dataclass(frozen=True)
class Brief:
    """Rebuild the feedback brief from the recorded rounds and keep a copy in the round directory."""

    name: str = "brief"

    def run(self, ctx: RoundContext) -> None:
        if ctx.grades is not None:  # every grade finished by now goes into the brief
            from merlin.agent.nodes.steps.background import collect

            collect(ctx.state, ctx.grades, ctx.run_dir)
        mode = next((f for f in ctx.config.experiment.feedback if f in PRIORITY_FEEDBACK), None)
        parts = [build(ctx.state, ctx.config.experiment.feedback_level,
                       group_failures=ctx.config.grading.group_failures, cycle_report=bool(mode))]
        if mode:
            parts.append(priority_brief(ctx.state, mode, ctx.config.objective))
        parts.append(ctx.config.stage_brief)
        if ctx.config.objective is None:
            lines = _budget_lines(ctx.state, ctx.config, ctx.index)
            parts.append("\n".join(["## Current turn", *lines]))
        else:
            parts.append(objective_brief(ctx.state, ctx.config, ctx.index))
        if ctx.config.budget.stagnation_rounds or ctx.state.decided >= 2:
            settled = ctx.state.rounds[:ctx.state.decided]
            blocked, identical = stagnation(settled)
            repeated = repeated_failures(settled)
            if max(blocked, identical, repeated) >= 2:
                parts.append(
                    f"## Change strategy\n{blocked} consecutive blocked decisions, {identical} identical "
                    f"snapshots and {repeated} rounds with the same failing checks. "
                    "Preserve the strongest compiler. State a new hypothesis, "
                    "test it on a public counterexample and inspect the failing dataflow. "
                    "If the evidence contradicts the grader, report the discrepancy. Avoid repeating the same edit."
                )
                if "oot" in ctx.merlin_tools:
                    parts.append("Use oot_offload for observable counts, MLIR, host dataflow and executed commands. "
                                 "Use oot_run for numerical failures on public inputs.")
        if ctx.config.live_feedback:
            feedback = ctx.config.experiment.feedback
            pending_mode = mode or ("roofline" if {"diagnosis", "library"}.intersection(feedback) else "cycles-only")
            if hint := live_brief(ctx.run_dir, ctx.state.rounds, ctx.config.objective, pending_mode):
                parts.append(hint)
        if "cca-brief" in ctx.config.experiment.feedback and ctx.config.objective:
            from merlin.agent.nodes.steps.cca import automatic

            parts.append(automatic(ctx))
        feedback = ctx.run_dir / TEAM_FEEDBACK
        if ctx.config.prioritize_checks and feedback.is_file():
            parts.append("## Team integration\n\n" + feedback.read_text().strip())
        if "unused-tools" in ctx.config.experiment.feedback:
            parts.append(unused_tools(ctx.state, ctx.merlin_tools))
        if treatments := {"diagnosis", "library"} & set(ctx.config.experiment.feedback):
            parts.append(diagnosis_brief(ctx.state, ctx.config.inputs[ctx.config.oot.design_input], ctx.config.workspace,
                                         objective=ctx.config.objective, ablation="ablation" in ctx.merlin_tools,
                                         passes="library" in treatments, author=ctx.config.oot.author_lowering))
        parts.append(take_notice(ctx.run_dir, ctx.round_dir))
        ctx.brief = "\n".join(p for p in parts if p) or None
        if ctx.brief:
            ctx.round_dir.mkdir(parents=True, exist_ok=True)
            (ctx.round_dir / "brief.md").write_text(ctx.brief)
