# Turn measurements into a compiler rule

A frozen preference is a rule in a compiler that selects one schedule for a class of shapes because measurements showed it faster. After this page you know what evidence Merlin demands before it writes such a rule.

## What a rule needs

[freeze](../../src/merlin/compiler/placement/timing_policy.py) turns the receipts of **timing trials** into rules and drops every class of shapes whose evidence falls short. For one shape it wants a comparison and a later confirmation on the same pinned runner, each with at least two paired samples per side. The two sides must be different programs:

```python
for field in ("elf_sha256", "program_schedule_lowering_sha256"):
    if {s[field] for s in incumbent} & {s[field] for s in candidate}:
        return []  # repeated measurements of one implementation cannot qualify a rewrite
```

Every ratio of candidate to baseline cycles must stay below one minus the margin, 0.01 unless you pass another. One pair that misses disqualifies the shape.

## Why two shapes

A rule generalizes, so one shape cannot carry it. A class needs at least two shapes with the same winner that differ in a physical extent:

```python
_EXTENTS = {"m", "n", "k", "height", "width", "batch", "channels", "filters"}
```

Repeating one geometry with other inputs does not count.

## Apply a rule

`choose` in the same file applies a policy during compilation. It picks only among the schedules that are legal for the program at hand, and outside the range of extents it was trained on it falls back to the baseline.

## Larger claims

For a whole model, freeze one policy first, run the complete linked program, and report the cycles of host and device apart. Before you carry a rule to another design, recheck its arithmetic, layout, storage and completion facts there, and record what that design refuses.

Next: [Library of reusable compiler parts](library-of-reusable-compiler-parts.md)
