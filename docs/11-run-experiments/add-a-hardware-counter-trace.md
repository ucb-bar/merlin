# Add a hardware counter trace

Modeled activity says what a **timing model** expects. After this page you can attach a trace from an RTL simulation or a board to the [activity export](export-the-activity-of-a-grade.md), so that claims about real lanes and ports rest on a measurement.

## Attach a trace

```sh
merlin agent activity "$VERDICT" --out out/scratch/activity --counter-trace trace.jsonl
```

The trace must belong to a program of the **verdict**: its `elf_sha256` and `scope_sha256` have to match one row of `programs.csv`. The result goes to `independent_traces` in `summary.json`.

## The format

A trace is a JSONL file, written by a monitor of your own. The first line is the header:

```json
{"schema": "merlin.counter_trace.v1", "source": "rtl", "monitor_sha256": "…",
 "elf_sha256": "…", "scope_sha256": "…", "cycles": 2, "pe_count": 4,
 "ports": {"dram.read": 8}}
```

`source` is `rtl` or `board`. `pe_count` is the number of compute lanes and `ports` gives each memory port its bytes per cycle. Then one line per cycle follows, starting at 0, idle cycles included:

```json
{"cycle": 0, "pe_mac_mask": 5, "accepted_bytes": {"dram.read": 8}}
{"cycle": 1, "pe_mac_mask": 0, "accepted_bytes": {"dram.read": 0}}
```

`pe_mac_mask` has one bit per lane that fired a MAC in that cycle. `accepted_bytes` names every port, also the idle ones, and counts bytes after the handshake at the boundary the header states.

A trace is refused when a cycle is missing or repeated, when the number of lines differs from `cycles`, when a mask has more bits than lanes or when a port accepts more than its capacity.

## What it reports

| Field | Meaning |
|---|---|
| `pe_utilization` | MACs fired, divided by cycles times lanes |
| `array_busy_cycles` | Cycles in which at least one lane fired |
| `memory_busy_cycles` | Cycles in which at least one port accepted bytes |
| `simultaneous_cycles` | Cycles with both |
| `activity.<port>.utilization` | Bytes accepted, divided by capacity times cycles |

## What it does not show

The checks tie a trace to one executable and one window, and test that it is consistent. They do not certify the monitor. Merlin never fills a missing board measurement with modeled activity.

Next: [Read the results of a study](read-the-results-of-a-study.md)
