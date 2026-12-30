# Compare coordination strategies

Is one author, an author with helpers, or two specialists the better way to improve a compiler? After this page you can run the three bundled pilots from the same compiler and compare them fairly.

## The three pilots

| Study | `authors` | Who writes |
|---|---|---|
| [coordination-solo.yaml](../../examples/experiments/pilots/coordination-solo.yaml) | `solo` | One author |
| [coordination-delegated.yaml](../../examples/experiments/pilots/coordination-delegated.yaml) | `delegated` | One author that may start up to two helpers |
| [coordination-specialists.yaml](../../examples/experiments/pilots/coordination-specialists.yaml) | `specialists` | Two authors, each with one measure tier of its own |

All three continue the same compiler commit and share one token allowance, which the specialists split. Each pilot first grades the seed. A failed check or a missing measurement stops it there. Then 180 seconds of authoring start (`authoring_seconds`), and up to 300 more seconds remain to grade what was submitted.

## Run them

Set `SEED_RUN` to a **run directory** that contains `oot.git`, `COMMIT` to the full id of the compiler commit and `INPUTS` to an array of `--input NAME=PATH` arguments. Run the pilots one after the other on the same CPUs:

```bash
configs=examples/experiments/pilots
for mode in solo delegated specialists; do
    study="$configs/coordination-$mode.yaml"
    dir="$OUT/$mode"
    merlin agent prepare "$study" --design gemmini --out "$dir" "${INPUTS[@]}" || break
    merlin agent study "$study" --design gemmini --out "$dir" --prepared-inputs "$dir/prep.json" \
        --only EL3@profile~library --repeat 0 --continue-from "$SEED_RUN" "$COMMIT" || break
done
python -m merlin.agent.telemetry "$OUT"/{solo,delegated,specialists}/EL3@profile~library/rep-0
```

With several run directories, the last command compares them and fails with `mismatched study controls` when they differ in anything but the strategy: author model and effort, prompts, inputs, checks, gates, objective, authoring time, CPU budget, evaluation seed, the build of the engine, the baseline, the timings of the seed, or the source manifest when the runs have one.

## Read the comparison

| Field | Meaning |
|---|---|
| `speedup_over_seed` | Cycles of the seed divided by cycles of the final compiler, per case. A run that kept its seed scores 1 |
| `first_promotion_s` | Seconds from the start of authoring to the first accepted change, grading included |
| `telemetry.attempts[].helper_threads` | Helpers a turn started. Zero means that no delegation happened |
| `telemetry.usage_complete` | `false` when a turn reported no usage. Token totals are then lower bounds |

One run per strategy tests the setup. It does not show which strategy is better in general.

Next: [Triage a failed grade](triage-a-failed-grade.md)
