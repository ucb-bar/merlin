# Follow the authors of a team

A team run has a lead, specialists and a **merge queue**, each with its own records. After this page you can see who worked on what, when it started and what was accepted.

## Where each author writes

```text
<run>/stages.json
<run>/stages/<stage>/gen-<g>/arm-<k>/            one author of the stage
<run>/stages/<stage>/gen-<g>/recovery/<family>/  a specialist that started early
<run>/stages/<stage>/gen-<g>/recovery/repair/    the repair of the remaining failures
```

Every author directory is a run directory of its own, with `rounds/NNN/` holding the brief, the turn, the snapshot and the **verdict** of each round ([Read the records of a run](read-the-records-of-a-run.md)).

## What `stages.json` says

| Entry of a generation | Content |
|---|---|
| `concurrent.workers` | Per family: the round and digest it started from, when its gates completed, `start_delay_s` |
| `recovery.proposals` | The decision on each early proposal after the repair |
| `team.proposals` | Each change submitted during the team stage, with status, reason, scores and grading seconds |
| `team.allocation` | Each time a free slot was given to a waiting author, with the scores that ordered the queue |

A grade of part of the gates, or a replay an author ran through a tool, never promotes a compiler. Promotion follows only from a [merge](merge-parallel-compiler-changes.md) that passed every gate.

## What an author can check itself

Team authors share a status board scoped to their generation. An author calls `development_team()` to read it, or passes a topic and a phase to publish an intent. The next tool call includes what peers changed and what the controller decided. Each author keeps an isolated checkout, and only the controller announces promotions.

On a team, `development_replay(case=..., wait=false)` can use spare slots for other assigned cases on the same snapshot. Collect the requested job and the ids in `also_submitted` with `development_results(jobs=[...])`. An explicit request moves a queued check ahead of speculative work. When the pool has waiters or the turn has at most a minute left, only the requested case is added.

During a turn, `development_checkpoint()` queues public cases of the author's families on a frozen copy of its tree. A second call on unchanged sources moves on to cases it has not run yet. `development_result(job=...)` collects a result.

The call can also compare values of one parameter the compiler declares in `global-opt/heuristics/knobs.json`:

```python
development_checkpoint(knob="slots", limit=6)
```

The broker runs the same cases with the chosen value and with the other values of the declared domain. For a domain without listed values it takes both truth values or the two ends of the range. A snapshot submitted this way never enters selection.

## Live summary

```sh
merlin agent status "$RUN_DIR"
python -m merlin.agent.telemetry "$RUN_DIR"
```

The second command works while the run is going and lists every attempt and every promotion ([Summarize CPU and subprocess time](summarize-cpu-and-subprocess-time.md)).

Next: [Summarize CPU and subprocess time](summarize-cpu-and-subprocess-time.md)
