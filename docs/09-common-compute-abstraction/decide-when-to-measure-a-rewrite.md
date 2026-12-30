# Decide when to measure a rewrite

[CCA](README.md) can count what a rewrite changes in the commands of a schedule, and counts are cheap. Cycles are not. After this page you can calibrate a model that says for an unseen shape whether a timed trial is worth its cost.

## Collect two panels

A panel is the result of `merlin cca screen-panel` over a set of shapes, graded before and after one transformation. With **`--facts`** it also keeps the command costs the model learns from:

```sh
merlin cca screen-panel --before "$BEFORE" --after "$AFTER" --target "$SPEC" \
  --transformation dense.stage_weights --facts "$FACTS" --out "$OUT/train.json"
```

Make a second, independent panel for validation with the same design, transformation, engine and timing window. Each panel needs at least five distinct shapes whose commands changed, and no shape may appear in both.

## Calibrate

```sh
merlin cca calibrate --train "$OUT/train.json" --validate "$OUT/validate.json" \
  --parity-bps 100 --out "$OUT/model.json"
```

The [estimator](../../src/merlin/tools/cca/calibration.py) predicts the median
log speedup of the five nearest training shapes in command cost space.
It includes all neighbors tied at the fifth distance. File order cannot
decide which tied labels enter the estimate. The uncertainty margin is
the largest absolute leave-one-out error on the training set.

Choose the parity band before examining **validation** results. The default
is 100 basis points, so a speedup of 1.01× still counts as parity.
The threshold in log units is the sum of the margin and the log of 1.01.
For example, when the margin corresponds to a factor of 1.03, a trial needs
an estimate above 1.0403×. The model also requires every query feature to
fall inside its training range.

Qualification requires lower mean absolute log error than predicting no
change, at least three validation trials, and gains above the parity band
on every selected trial. The report also compares the error against always
predicting the median training gain. This second comparison is diagnostic.
A model can qualify without beating this constant predictor.
Add `--rtl` only when both panels carry matched RTL replays.

The v2 model stores the validation features and observations so the reader
can replay the qualification decision. A v1 model needs recalibration.
Keep the original paired panels and their digests for auditing the input data.

## Check dependence on the split

For a small panel, call `balanced_splits(list(observations(panel, rtl=True)))`
from [split_audit.py](../../src/merlin/tools/cca/split_audit.py) and
[calibration.py](../../src/merlin/tools/cca/calibration.py). The function
returns aggregate counts and never selects a winning partition. Its bound is
4,096 partitions. Decide on train and validation sets independently.

The archived 12-shape load reorder had 924 possible assignments of six
shapes to training and the other six to validation. The assignments overlap,
so they do not constitute 924 independent experiments.

| Timing source | Beat no change | Beat the training median | Qualified |
|---|---:|---:|---:|
| Timing model | 909 | 639 | 23 |
| RTL simulator | 908 | 626 | 28 |

Of 5,544 held-out queries, 4,787 fell outside the training range.
The trial rule issued zero recommendations on 596 RTL splits. These figures
describe the older 12-shape panel. We kept the separate nine-shape forecast
and its timing results out of calibration.

```sh
MERLIN_TEST_REORDER_PANEL="$ARCHIVE" MERLIN_TEST_REORDER_RTL="$ADDITIONAL_REPLAYS" \
  pytest -q tests/integration/tools/cca/test_calibration_splits.py
```

## Use the forecast

Pass the model when you inspect a schedule:

```sh
merlin cca schedule --commands "$COMMANDS" --entry "$ENTRY" --target "$SPEC" \
  --facts "$FACTS" --calibration "$OUT/model.json" --out "$OUT/unseen-shape"
```

Each eligible rewrite under `probes` in `opportunities.json` then has a `static_forecast` whose `decision` is `trial` or `abstain`. The model abstains for another design or transformation, for a shape it has seen, for cost features outside the range of the training panel, and for an estimate at or below the trial threshold. A `trial` is a reason to run the program, never a result.

Next: [Measure whether a schedule change pays](measure-whether-a-schedule-change-pays.md)
