# Re-create the results

How to get the numbers in section 2 of the [report](report.md) again. All commands run from the root of the checkout. Set up the tools and make the module sets first, with [Test runs](test-runs.md) and the "Prepare" section of each design ([Gemmini](../../examples/designs/gemmini/experiments/compiler-from-spec/README.md#prepare), [MX-Gemmini](../../examples/designs/mx_gemmini/experiments/compiler-from-spec/README.md#prepare), [Atlas](../../examples/designs/atlas/experiments/compiler-from-spec/README.md#prepare)).

| Result | How | Do you get the same numbers? |
| --- | --- | --- |
| Operations of each design | [1](#1-operations) | yes |
| Final grading | [2](#2-final-grading) | all programs right, but other programs: each grading draws new ones |
| Speed against the reference compiler | [3](#3-speed) | yes, with seed 11 on Gemmini and MX-Gemmini and with the same networks on Atlas |
| TinyLlama block | [4](#4-the-tinyllama-block) | yes |
| Compilers written by an agent | [5](#5-without-the-compilers-of-the-report) | no, every run writes another compiler |

Sections 2 to 4 need the compilers of the report, and **these are not in this repository**. The commands expect them in one folder, `COMPILERS`:

| Folder | Compiler |
| --- | --- |
| `gemmini-functional`, `mx_gemmini-functional`, `atlas-functional` | first version, after the functional stage |
| `gemmini-performance`, `mx_gemmini-performance`, `atlas-performance` | after the performance stage |
| `gemmini-reference`, `mx_gemmini-reference`, `atlas-reference` | the reference compilers |

Without them, start with [section 5](#5-without-the-compilers-of-the-report). The same commands then grade your own compilers.

The times below are from a shared machine with 8 cores for each design. The cycle counts come from the Spike and Penguin builds of that machine. Other builds of the same sources were not tried.

The commands are for bash. Every `--out` has to be a new folder.

```sh
C=COMPILERS                              # the folder above, as an absolute path
D=examples/designs O=out/recreate
mkdir -p $O
```

## 1. Operations

How many operations a description has, and how many entries the compiler's own list has:

```sh
for d in gemmini mx_gemmini atlas; do
  python -c "
import json, sys
from merlin.contracts import load_design
print(sys.argv[1], len(load_design(sys.argv[1]).isa['operations']), len(json.load(open(sys.argv[2]))['isa_operations']))" $D/$d/spec $C/$d-performance/merlin-oot.json
done
```

Expected: 25 and 16 for Gemmini, 36 and 22 for MX-Gemmini, 50 and 28 for Atlas.

## 2. Final grading

```sh
d=gemmini                                # or mx_gemmini
export MERLIN_MODULES_FINAL=$PWD/out/modules/$d-2/bundle
merlin agent grade $D/$d/experiments/compiler-from-spec/run-functional.json $C/$d-performance --out $O/$d-final \
  --tier operations-final --tier products-final --tier large-products-final --tier modules-final
```

For Atlas set all variables of step 7 of its "Prepare" section. It has no `large-products-final`:

```sh
merlin agent grade $D/atlas/experiments/compiler-from-spec/run-functional.json $C/atlas-performance --out $O/atlas-final \
  --tier operations-final --tier products-final --tier modules-final
```

| | Drawn operations | Products | Large products | Networks | Total | Time |
| --- | --- | --- | --- | --- | --- | --- |
| Gemmini | 80 | 48 | 4 | 35 | 167 | 14 minutes |
| MX-Gemmini | 96 | 32 | 4 | 50 | 182 | 6 minutes |
| Atlas | 100 | 6 | none | 55 | 161 | 2 minutes |

The report has 165 programs for Gemmini, because two networks were added after that run.

## 3. Speed

The speed of a compiler is the cycle count of the reference compiler divided by its own, as the geometric mean over the programs.

**Gemmini and MX-Gemmini.** `MERLIN_EVAL_SEED` fixes the drawn programs:

```sh
d=gemmini TIERS="--tier speed"           # or d=mx_gemmini TIERS="--tier speed --tier speed-operations"
export MERLIN_SEED_COMPILER=$C/$d-functional MERLIN_REFERENCE_COMPILER=$C/$d-reference
for stage in functional performance; do
  MERLIN_EVAL_SEED=11 merlin agent grade $D/$d/experiments/compiler-from-spec/run-performance.json $C/$d-$stage $TIERS --out $O/$d-speed-$stage
done
python -c "
import json, sys
for path in sys.argv[1:]: print(path, json.load(open(path))['metrics']['speedup'])" $O/$d-speed-*/speed*.json
```

**Atlas.** The report measured on the networks of seed 1, with all memory strain programs. The graded panel of the design's guide leaves five of them out, so make one with all:

```sh
V=$D/atlas/experiments/compiler-from-spec/evaluator
python $V/make_panel.py --design $D/atlas/spec --runner $MERLIN_IMAGE_RUNNER --compiler out/panels/empty \
  --modules out/modules/atlas-1/bundle --out out/panels/atlas-all
images() { merlin oot grade-images --design $D/atlas/spec --runner $MERLIN_IMAGE_RUNNER --checker $V/image_checker.py --timeout 600 --verdict "$@"; }
images $C/atlas-reference --panel out/panels/atlas-all/panel.json > $O/atlas-reference.json
for stage in functional performance; do
  images $C/atlas-$stage --panel out/panels/atlas-all/panel.json --baseline $O/atlas-reference.json > $O/atlas-speed-$stage.json
done
python -c "
import json, sys
for path in sys.argv[1:]: print(path, json.load(open(path))['metrics']['speedup'])" $O/atlas-speed-*.json
```

| | Programs | First version | After the performance stage | Time for both |
| --- | --- | --- | --- | --- |
| Gemmini | 28 single operations and products, 22 (first version) and 23 of them with an estimate of the cycles | 0.649 | 1.318 | 13 minutes |
| MX-Gemmini, `speed` | 8 products | 1.463 | 1.671 | 9 minutes, with the next row |
| MX-Gemmini, `speed-operations` | 48 vector operations, movements and small products | 0.835 | 1.428 | |
| Atlas, all networks of seed 1 | 55 | 0.492 | 2.339 | 6 minutes, with panel and reference |
| Atlas, the same commands with `out/panels/atlas-final` of the design's guide | 55 | 0.459 | 2.281 | 3 minutes |
| Atlas, only the 50 networks of `out/panels/atlas-graded` of the design's guide | 50 | 0.472 | 2.624 | |

The report rounds these numbers. On Gemmini and MX-Gemmini the same files have the speedup of each program, under `metrics.speedup_by_program`. On Atlas, divide the numbers in `metrics.cycles_by_program` of `atlas-reference.json` by those of the compiler.

## 4. The TinyLlama block

[`examples/tinyllama-block`](../../examples/tinyllama-block) has the scripts. The block is `LlamaDecoderLayer` of transformers with the weights of layer 0 of TinyLlama-1.1B-Chat and a prompt of 32 tokens. [`model.py`](../../examples/tinyllama-block/model.py) explains the number formats.

The blocks in FP8 need the fix of model2MLIR for sums in BF16, which Merlin does not pin yet. `fetch.py` downloads 90 MB from Hugging Face and writes a file of 176 MB.

```sh
uv pip install --python .venv/bin/python transformers==5.19.0
git -C third_party/model2MLIR fetch https://github.com/ucb-bar/model2MLIR feat/compiler-from-spec
git -C third_party/model2MLIR checkout FETCH_HEAD

X=examples/tinyllama-block T=out/tinyllama
python $X/fetch.py $T
m2m capture $X --format as_authored --set numbers=int8 --out $T/gemmini
m2m capture $X --format as_authored --set largest=4 --out $T/mx_gemmini
m2m capture $X --format as_authored --set largest=256 --out $T/atlas
```

Each capture takes about 20 seconds. For a first try, set `T=out/tinyllama-64` after `fetch.py` and add `--set hidden=64` to each capture. It takes only the first 64 channels of the weights. Go back to the pinned model2MLIR afterwards with `git submodule update third_party/model2MLIR`.

**What runs on the device:**

```sh
for d in gemmini mx_gemmini atlas; do python $X/usage.py $D/$d/spec $T/$d $C/$d-performance; done
```

It prints the work on the device and on the host. The report divides the device's number by the sum of both. Its header explains the four kinds of work.

**Whether the result is right:**

```sh
merlin runtime run-oot $C/gemmini-performance $T/gemmini --design $D/gemmini/spec --engine spike --timeout 5400 --out $T/run-gemmini
merlin runtime run-oot $C/mx_gemmini-performance $T/mx_gemmini --design $D/mx_gemmini/spec --engine spike-mx --timeout 1200 \
  --element bf16 --element f8E4M3FN --out $T/run-mx_gemmini
for d in gemmini mx_gemmini; do python $X/compare.py $T/$d $T/run-$d; done

python $V/make_panel.py --design $D/atlas/spec --runner $MERLIN_IMAGE_RUNNER --compiler $C/atlas-performance --modules $T/atlas --out $T/panel
images $C/atlas-performance --panel $T/panel/panel.json --timeout 1200 > $T/run-atlas.json
```

`V` and `images` are those of section 3. `images` ends with an error at 2,048 channels, because one device program is out of the tolerance. `run-atlas.json` names it.

For cycles use `--engine spike-timing` on Gemmini and `--engine spike-mx-timed` on MX-Gemmini, as in the last two columns. This is practical up to 256 channels on MX-Gemmini and 64 on Gemmini, which has no estimate for the wider blocks. At 2,048 channels a timed run on MX-Gemmini was stopped after nearly an hour. With the engines above, `compare.py` prints cycles that only count instructions of the host.

| | 2,048 channels, engines above | Time | 64 channels, timed engines | Time |
| --- | --- | --- | --- | --- |
| Gemmini | equal in every bit | 46 minutes, nearly all for compiling | equal in every bit, 5,450,554 cycles | 1 minute |
| MX-Gemmini | 9.07 % off | 3 minutes | 0.05 % off, 784,640 cycles | 20 seconds |
| Atlas | 24 of 25 device programs right, one 13.4 % off | 3 minutes | 22 of 22 right, 197,038 cycles | 1 minute |

## 5. Without the compilers of the report

Let an agent write them, with [step 4 of Test runs](test-runs.md#4-let-an-agent-write-a-compiler) and "Run" in the guide of the design. The report used Claude Sonnet 5.6 with medium effort. The run files in the three folders have the same tasks and limits.

- **The results will differ.** Every run gives another compiler. The three functional runs passed after one or two rounds, in 43 minutes to 2 hours 8 minutes. There was one run for each design, so nothing is known about the spread.
- **The performance stage was stopped by hand** in the report. A run that goes on to its limit can end up faster.
- **For the speed, any finished compiler can be the reference.** With your own first version as the reference, the number says what the performance stage gained. In the report that is about 2.0x on Gemmini, 1.1x for products and 1.7x for vector operations on MX-Gemmini, and 4.8x on Atlas.

## 6. The checks before publishing

Section 5 of the report lists them. These can be repeated:

| Check | How |
| --- | --- |
| New clone, test sets, Merlin's own tests | steps 1 and 2 of [Test runs](test-runs.md) |
| All tiers of a compiler (needs all variables of "Prepare") | `merlin agent grade $D/gemmini/experiments/compiler-from-spec/run-functional.json $C/gemmini-performance --out $O/gemmini-all`, the same for the other designs |
| Capture of TinyLlama with the published model2MLIR | section 4 |
| Setup | `merlin agent doctor $D/gemmini/experiments/compiler-from-spec/run-functional.json` |

The reviews by independent AI agents had no fixed script and cannot be repeated exactly.
