# Read the records of a run

A **run directory** holds more than its results. After this page you can find out what an author consumed, when a grade became available, and whether a number is complete.

## The files

`merlin agent prepare` writes `prep.json`, the receipt that pins the design, the prompts and the digests of the inputs. A run adds `grant.json` (what the author could access), `checkpoint/state.json` (one record per round), `stages.json` (the deadline and the selected revision) and, for the study, `results.json`. `utilization.jsonl` appears when the study sets `sample_seconds`. Print a summary of CPU samples and subprocess totals with:

```sh
python -m merlin.agent.telemetry "$RUN_DIR"
```

Its sums cover instrumented work only.

## When a grade arrived

Grading can run in the background while the author continues. A round record therefore has two times ([state.py](../../src/merlin/agent/state.py)):

```python
# Wall clock at which this verdict became available to the loop.
graded_at: float | None = None
# The earlier round whose grade this one shares: their snapshots were identical.
same_as: int | None = None
# Background worker finish time, before the loop collects the result.
grader_finished_at: float | None = None
```

The difference between the two is time the author spent without feedback that already existed. Measure the time to a passing revision at grade completion, and report grades that arrive after the deadline separately. A round with `same_as` was not graded again.

## Tokens

Token counts nest. Cached input is part of input, and reasoning is part of output, so the total is input plus output, counted once. A turn that fails before it reports usage has unknown usage, not zero.

For the lead author, `meter.json` in the attempt directory of a round checks the reported numbers against the counter of the agent runtime:

```python
write_json(turn_dir / "meter.json", {
    "thread": thread_id,
    "reconciled": row.reconciled,
    "completed": row.completed,
    "usage": row.usage.to_dict() if row.usage else None,
```

`reconciled` is true when the recorded responses add up to the observed change of the counter. A round with `usage_complete: false` in the state gives a lower bound only. For an interrupted run, `python -m merlin.agent.telemetry --recover-usage RUN_DIR` reads the local counters again. Readings that are still missing stay unknown, so do not fill them with zeros.

## What to report

Report the time to the first verified improvement, the accepted revisions, the paired cycles and the coverage, and keep timeouts visible. A snapshot that is correct but misses a speed floor may inform a review. Promotion requires every floor.

Next: [Follow the authors of a team](follow-the-authors-of-a-team.md)
