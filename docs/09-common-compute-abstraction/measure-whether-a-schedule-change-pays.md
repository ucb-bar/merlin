# Measure whether a schedule change pays

A compiler can save time by trying fewer candidates. The candidate it
eventually emits may still lose cycles. Measure these questions separately.

## Read a panel

`merlin cca screen-panel` checks the exact transformation and checker
against both command streams. See [collecting matched panels](decide-when-to-measure-a-rewrite.md).
Its `assessment` groups pre-emission policies by measurement source.
The **RTL** section also evaluates the decision to take every modeled
improvement. A lower modeled cycle count is a prediction for that policy.

| Field | Question |
|---|---|
| `trial_only.speedup` | How did the selected cases do? Null if there were none. |
| `withheld` | What would have happened in the rest of the panel? |
| `unfiltered` | What if every case used the second compiler? |
| `with_fallback` | What if every skipped case retained its original executable? |
| `saved_cycles`, `once_each` | How many cycles and what speedup if each workload runs once? |
| `leave_one_out` | How far can the fallback mean move if one workload is removed? |
| `oracle_upper_bound` | How well could a selector do if it knew both timings in advance? |

Speedup is original cycles divided by changed cycles. The geometric
means give each workload equal weight. The ratio of total cycles gives
more weight to longer calls. The leave-one-out range measures sensitivity
to sample composition. It is not a confidence interval. The win and
loss lists use a ±1% reporting band, including both endpoints in parity.
The ratios and cycle sums use the exact counts throughout. The older
strict sign fields remain available for counting one-cycle differences.

## Replay the held-out weight staging experiment

The historical transformation and design have changed. The
[archive reader](../../src/merlin/tools/cca/frozen_pairs.py) verifies the commands
that actually ran against a previously recorded forecast. It does
not claim that the current transformation would emit those commands.
Use the prediction digest recorded before measuring the candidates.
Computing a fresh digest from the results would lose that protection.

```sh
PANEL=out/tools/cca/launch-qualification-02R8ldNF/phase2
python -m merlin.tools.cca.frozen_pairs "$PANEL/validation.json" \
  "$PANEL/starter.log" "$PANEL/starter-stage.log" "$TRIALS" "$CONTROLS" \
  --predictions-sha256 6ed9dd360f8d38446dbabc5360fc4c2e8a3c10b381d30717f4bd025edfbc28fb
```

Give one or more directories of `<shape>-before/elf-replay.json` and
`<shape>-after/elf-replay.json`. Each side must occur exactly once.
The 18 original trial replays and 26 control replays cover 22 shapes.
The [integration test](../../tests/integration/tools/cca/test_frozen_forecast.py)
uses `MERLIN_TEST_PREDICTIONS=$PANEL` and
`MERLIN_TEST_CYCLE_REPLAYS=$TRIALS:$CONTROLS`.

The two grades have the same seed, input capture, layout, **host program**,
harness, counter window and initial memory policy per workload. Every
command stream matches its ELF. The timings come from the pinned
cycle-accurate simulator. The reader refuses a missing member or a
changed decision, even for a workload that did not qualify for a trial.

| Policy on 22 shapes | Modeled | RTL |
|---|---:|---:|
| Select all | 1.006197× | 1.000867× |
| Nine original trials only | 1.011513× | 0.999900× |
| Nine trials, baseline on 13 remaining | 1.004694× | 0.999959× |
| Use strict modeled improvements, otherwise baseline | — | 1.002880× |

The nine trials included two material wins, four cases in the band and
three material losses on RTL. For the 2×2112×64 case, the model
predicted a reduction of 3,604 cycles. The simulator saved five. Across
the full panel the original policy saved 765 of 343,224 cycles in a
once-each workload mix. Even choosing the faster binary on every case
would give only 1.004747× geometric mean. The data support abstaining
from a speed recommendation based on preload separation alone.

## Freeze a new sequence before grading candidates

The command-level interface accepts a dense panel and a JSON object
mapping each selected case to its baseline command MLIR file, relative
to the index directory. For example, an entry can be
`"matmul:1x16x48": "baseline/000/compile/ir/3-commands.mlir"`.
Use the path from the compiler's `command-schedules.json`.

```sh
merlin cca freeze-panel --target "$SPEC" --facts "$FACTS" \
  --panel "$PANEL" --commands-index "$INDEX" \
  --transformation dense.widen_loads --transformation dense.overlap_loads \
  --out "$STUDY/forecast.json"
```

Record the printed SHA-256 separately before running candidates.
The command reads the baseline schedules. It applies each listed
library rewrite, runs the checker and passes the proposed IR to the
next step. It has no candidate grade, ELF or timing input. This path
accepts one counted product per schedule. Unchanged programs remain
in the population. Each step commits to the target binding, checker
revision, incoming and proposed commands, costs and static decisions.

After measuring the two adjacent arms, compare them with the forecast.
The RTL index maps every case to its `before` and `after` receipt paths.

```sh
merlin cca screen-panel --target "$SPEC" --facts "$FACTS" \
  --before "$STUDY/wide.log" --after "$STUDY/overlap.log" \
  --transformation dense.overlap_loads --rtl-index "$RTL_INDEX" \
  --forecast "$STUDY/forecast.json" --forecast-sha256 "$PIN" \
  --out "$STUDY/checked.json"
```

Without a forecast, a panel re-evaluates today's rules retrospectively.
A digest can detect edits relative to the recorded bytes. The operator
still has to establish when the digest was recorded.

## A paired check across three row counts

The Gemmini test used signed PyTorch integer products, capture seed
29122026, **grader** seed 0 and the same cold-call harness for all arms.
The nine shapes were disjoint from 100 prior comparison shapes. The
baseline applied `dense.reuse_operands` and `dense.reuse_array`. The
second arm added `dense.widen_loads` and the third also applied
`dense.overlap_loads`. The forecast was frozen after obtaining baseline
IR and before grading either candidate. All 27 programs passed the
functional and command checks and completed on the same RTL simulator.

| M × K × N | Reuse | Widen | Widen and overlap |
|---|---:|---:|---:|
| 1 × 16 × 48 | 387 | 398 | 398 |
| 1 × 96 × 144 | 3,146 | 2,747 | 2,401 |
| 1 × 93 × 141 | 3,926 | 2,949 | 2,607 |
| 16 × 16 × 48 | 824 | 838 | 838 |
| 16 × 96 × 144 | 4,488 | 4,037 | 3,714 |
| 16 × 93 × 141 | 5,303 | 4,196 | 3,944 |
| 17 × 16 × 48 | 980 | 930 | 930 |
| 17 × 96 × 144 | 5,289 | 4,737 | 4,143 |
| 17 × 93 × 141 | 6,185 | 4,996 | 4,359 |
| **Sum of cycles** | **30,528** | **25,828** | **23,334** |

The request screen chose all nine widening trials. Seven improved.
The two regressions disprove a universal benefit even when the new
schedule requests the same useful bytes with fewer loads. The startup
screen chose six reorders, all faster. Its trial-only mean was 1.1188×.
With three unchanged cases the incremental effect was 1.0777×. Widening
contributed 1.1291×. The combined geometric mean was 1.2169×. The
measurement covers the transformations on these shapes. It does not
isolate how often a compiler author would discover them with CCA.

The forecast digest is
`39ae30d79cff85a748dcc821fa57cbf60d5639d47203e1a4982d25709d31a9f9`.
The recorded design digest begins with `8c2c25807980`. Changing the
design or a rewrite requires a new forecast.

In a separate archived panel, the first four of twelve shapes had
paired RTL runs for widening and overlap. Completing the remaining
sixteen executable replays allowed a comparison on the eight additional
shapes alone. Widening gave 1.1851× including one withheld shape.
A retrospective startup rule applied to the archived schedules, recorded
before completing those timings, gave another 1.1402× including two
withheld shapes. The older design and rewrite revisions stay separate
from the nine-shape study.

## Account for read requests before emission

A wider load can **transfer** more bytes even when it covers the same elements.
A mover may opt into naturally aligned requests with
`read_packets=GreedyReads.from_dma(bus)`. For each permitted size $s$ at address
$a$ with $r$ bytes remaining, the useful payload is
$\min(r, s - (a \bmod s))$. The mover takes the largest payload, breaking ties
toward smaller packets. Advance by the payload and count the entire packet.
A beat of 16 bytes and a limit of 64 allow 16, 32 and 64 byte requests.
With a 64 byte beat only the last choice remains.

A counted schedule exposes `read_traffic.aligned` and `by_argument`.
The base of each argument is assumed aligned to the largest request.
`prefix_packet_bytes` counts requests issued before the first product.
It does not predict how many have completed. When the search fits the
budget, `independent_base_byte_range` varies the base of each argument and
keeps that base fixed across all its rows. With an ambiguous mover the
analysis omits these fields. A checked proposal reports
`aligned_read_change.delta` separately from the decision to run a trial.

The following is a retrospective check on the nine-shape study. Each row
compares reuse with widening. All input addresses in these three pairs
of shapes were checked per executable against the required alignment.

| M × K × N | Useful bytes | Packets | Requested bytes | RTL cycles |
|---|---:|---:|---:|---:|
| 1 × 16 × 48 | 784 | 49 → 25 | 784 → 912 | 387 → 398 |
| 16 × 16 × 48 | 1,024 | 64 → 40 | 1,024 → 1,152 | 824 → 838 |
| 17 × 16 × 48 | 1,040 | 65 → 41 | 1,040 → 1,168 | 980 → 930 |

The same 128 extra bytes accompanied two regressions and one improvement.
A rule rejecting all increases would also miss the 1 × 96 × 144 gain.
On that shape, reordering the widened loads reduced the prefix from
15,456 to 5,216 requested bytes while total traffic stayed at 15,456.

Three checks have distinct scopes.

* The isolated Chisel selector was identical at both source pins. Both
  beat widths matched the spec for every offset modulo 64 and every
  remaining length from 1 through 64, giving 8,192 comparisons.
* All 27 archived schedules passed the current schedule checker. All
  linked input symbols met the alignment assumption. Useful and requested
  byte totals matched the independent timing model on all 27 executables.
* The cycle column comes from matched RTL calls. The runs did not capture
  a whole-call RTL packet trace. No cache or latency prediction follows
  from the selector test.

To reproduce, supply the two source checkouts pinned in the designs'
`provenance/sources.json` files, the Chisel build environment used by
`tests/integration/contracts/build_probe.sh` and the retained panel directory.

```sh
MERLIN_TEST_DMA_SOURCE="$BASE_SOURCE" MERLIN_EXT_MX_GEMMINI="$EXTENDED_SOURCE" \
  pytest -q tests/integration/contracts/test_read_selection.py
MERLIN_TEST_WIDEN_PANEL="$PANEL" \
  pytest -q tests/integration/tools/cca/test_panel_read_traffic.py
```

Next: [Run programs](../10-run-programs/README.md)
