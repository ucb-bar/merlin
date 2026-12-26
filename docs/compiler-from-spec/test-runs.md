# Test runs

How to try this branch, from a look at the generated tests to an agent that writes a compiler. Each step needs more tools than the one before, and each is useful on its own. [From a design description to a compiler](../compiler-from-spec.md) explains what the parts do.

| Step | Shows | Needs | Time |
| --- | --- | --- | --- |
| [1. Make the tests](#1-make-the-tests) | what a design is tested with, and what stays on the host | git, uv, Python 3.11 or newer | about 15 minutes, with the install |
| [2. Run Merlin's own tests](#2-run-merlins-own-tests) | whether a change to Merlin broke something | the same | about 45 minutes in one go, less if you start folders side by side |
| [3. Grade a compiler](#3-grade-a-compiler) | whether a compiler gives right results, and how fast its code is | simulator, RISC-V tools, LLVM, Codex CLI (its sandbox runs the graded compiler) | seconds for some programs, 3 to 12 minutes for the tiers of a round, longer with the final ones |
| [4. Let an agent write a compiler](#4-let-an-agent-write-a-compiler) | the whole loop | all of that and Claude Code | 45 minutes to 2 hours for a functional compiler |

All commands run from the root of the checkout. The examples use Gemmini. For the other designs replace `gemmini` by `mx_gemmini` or `atlas`. Words in capitals, such as `COMPILER`, stand for paths of your own.

## 1. Make the tests

```sh
git clone -b feat/compiler-from-spec https://github.com/ucb-bar/merlin && cd merlin
git submodule update --init third_party/model2MLIR
uv venv .venv
uv pip install --python .venv/bin/python -e '.[test,float-reference]' -e 'third_party/model2MLIR[coverage]'
export PATH="$PWD/.venv/bin:$PATH"

merlin design aten --out out/modules/aten.json
merlin design module-tests examples/designs/gemmini/spec --aten out/modules/aten.json --seed 0 --out out/modules/gemmini-0
```

`aten` runs PyTorch's operators and finds out which computations they are. This takes 2 to 6 minutes, and one file serves all designs. `module-tests` captures the test programs of a design with model2MLIR and checks every lowered program against PyTorch, in about 3 minutes. They are:

- **modules**: small networks from [`library.py`](../../src/merlin/testgen/modules/library.py). Every design gets all that can be captured in its number formats, also those that need the host for some steps. Gemmini gets 13 of 19, because model2MLIR cannot lower the other six in int8 yet.
- **mixes**: random programs, only of operators that the device can run.
- **moves** and modules with movements at their end: data movement between compute steps.
- **memory strain**: matrix products that do not fit into the memories.

`out/modules/gemmini-0/report.json` lists for each program its operators and the steps that stay on the host, and under `left out` the modules that were not captured and the operators that no mix uses, with the reason. This prints the steps on the host of every module:

```sh
python -c "
import json, sys
for name, row in json.load(open(sys.argv[1]))['modules'].items():
    print(f'{name:22}', ', '.join(row['on the host']) or '-')" out/modules/gemmini-0/report.json
```

The list errs on the side of the host. For example, it names convolutions on Gemmini and maximum pooling on the other two, which placement does give to the device.

## 2. Run Merlin's own tests

```sh
export ATEN_CPU_CAPABILITY=default
python -m pytest -q tests/unit
python -m pytest -q tests/integration
```

Tests that need a simulator, LLVM or facts from the RTL are skipped if these are not set up. Without the variable, three capture tests refuse to run on processors with AVX2 or AVX-512. A few proofs in `tests/unit/compiler/target` have a time limit of seconds. On the machine of the report four of them always fail, also on the base branch: two in `test_compact_defined_witness.py`, one in `test_dense_panel_pipeline.py` and one in `test_dense_retained_reduction.py`.

## 3. Grade a compiler

A compiler is a repository in the [OOT format](../oot-repository-format.md). It can come from an agent or be written by hand. If you have none, make an empty one. It passes only `format`, but the messages tell whether your setup works: `error: ... set MERLIN_EXT_CHIPYARD` means that a tool is missing, `the compiler lists no operations` and `compiler does not accept dispatches` that the compiler has nothing in it yet.

```sh
merlin oot new out/scratch/gemmini-empty --target gemmini --flavor xdsl --levels auto --design examples/designs/gemmini/spec --input merlin.placed
```

First set up the simulator and the other tools with steps 1 to 3 of "Prepare" in the design's guide (for Atlas all steps, since its tiers need the panels): [Gemmini](../../examples/designs/gemmini/experiments/compiler-from-spec/README.md#prepare), [MX-Gemmini](../../examples/designs/mx_gemmini/experiments/compiler-from-spec/README.md#prepare), [Atlas](../../examples/designs/atlas/experiments/compiler-from-spec/README.md#prepare). Then:

```sh
E=examples/designs/gemmini/experiments/compiler-from-spec
merlin oot sims --design examples/designs/gemmini
merlin agent grade $E/run-functional.json COMPILER --tier format --tier operations --out out/scratch/grade-1
```

`sims` shows whether the simulators are found. `grade` runs the same tiers as an agent run, without an agent. Without `--tier` it runs all of them, also the final ones, and then the module sets of step 4 have to exist. `--out` has to be a new folder each time. A right compiler gives:

```
  ok    format                           1 s  merlin.oot layout: 0 errors, 1 warnings
  ok    operations                      36 s  40/40 programs correct on spike (seed 1842658119)
```

`out/scratch/grade-1` has one JSON file for each tier. `checks` in it lists every program with the reason if it failed. `oot-run` has the records and logs of all programs, and the compiled files of those that failed.

### Look closer

These commands run single parts of a tier on Gemmini and MX-Gemmini. They print JSON. `--out DIR` names a folder for the records, `--keep` also keeps the compiled files of programs that passed, and the same `--seed` draws the same programs again.

| To | Command |
| --- | --- |
| run 20 drawn programs | `merlin oot run COMPILER --families dispatch_operation --count 20 --seed 7 --out DIR` |
| run only one operation | the same with `--only accumulate`, or on MX-Gemmini for example `--only vpu_add` |
| run single networks | `merlin oot qualify COMPILER --whole-phase --fidelity functional --bundle out/modules/gemmini-0/bundle --program max_pool,pointwise_conv --out DIR`, on MX-Gemmini with `--placed-arithmetic` |
| compare the speed of two compilers | `merlin oot run COMPILER --baseline OTHER --fidelity cycle-approx --families dispatch_operation --only accumulate --count 6 --seed 7 --out DIR`. On Gemmini some programs have no estimate, such as those that store from the scratchpad |

On Atlas, `grade-images` does this:

```sh
merlin oot grade-images COMPILER --design examples/designs/atlas/spec --runner $MERLIN_IMAGE_RUNNER \
  --checker examples/designs/atlas/experiments/compiler-from-spec/evaluator/image_checker.py --operations 10 --seed 7
```

With `--panel PANEL/panel.json` instead of `--operations` it runs the networks of a panel.

### What a result means

- **Drawn programs** are compared element by element with the arithmetic of the design (`nums.py`). Integers, products and movements have to match exactly, vector operations within the tolerance that the design states, mostly 2 %. On Atlas, conversions from FP8 may be off by 2^-6, since the hardware takes smaller numbers for 0.
- **Networks** have to match exactly in integers. Floats may be off by 1/16 on MX-Gemmini and Atlas, over the whole result and in each tile, and by 0.1 % on Gemmini. A small error can pass.
- **`commands`** checks the order and the fields of the commands, **`offload`** that the device computes the results and not the host. Atlas has neither; its image checker looks at the device memory instead.
- **Nothing here runs on RTL.** Spike runs one command after the other, so a missing fence inside of a routine stays hidden. Cycles of `--fidelity functional` are not a measure of speed.

## 4. Let an agent write a compiler

Do the rest of "Prepare" in the design's guide: the module sets with seeds 0, 1 and 2, for Atlas also the panels, the variables that name them, and `MERLIN_AGENT_DENY`, which hides from the agent what would answer the task. `doctor` lists what is still missing. It also starts two short sessions of Claude Code. Grade an empty repository with all tiers once before the first run: a tier that cannot run says why.

```sh
merlin agent doctor $E/run-functional.json
merlin agent run $E/run-functional.json --run-dir FUNCTIONAL
merlin agent status FUNCTIONAL
```

`--max-rounds 1` ends after one round, to try the loop. `--resume` with the same `--run-dir` continues a run that was interrupted, for example by a usage limit or an error of a grader. A run that ended by itself or by `--max-rounds` needs a new folder. Then the performance stage starts from the result, see "Run" in the guide.

For comparison, the trial runs of 2026-12-26 with Claude Sonnet as the author:

| Functional stage | Rounds | Time | Tokens, mostly cached input |
| --- | --- | --- | --- |
| Gemmini | 1 | 43 minutes | 4.6 million |
| MX-Gemmini | 2 | 1 hour 46 minutes | 19.4 million |
| Atlas | 1 | 2 hours 8 minutes | 20.3 million |

| In the run folder | What it is |
| --- | --- |
| `workspace/` | the compiler as the author works on it, with its notes in `NOTES.md` |
| `rounds/000/verdict.json` | the grades of a round |
| `rounds/000/audit.json` | whether the author touched something that is closed to it |
| `final/verdict.json` | the final grading |
| `oot.git` | the versions of the compiler. Each time the run stops, it tags its best one so far as the next `version-N`, so take the highest: `git -C FUNCTIONAL/oot.git tag`, then `git clone -b version-N FUNCTIONAL/oot.git COMPILER` |

An Atlas run has stages. There `workspace/` and `rounds/` are in `stages/functional/gen-0/arm-0/`, and the final grading is `final/COMMIT.json`.

A passed run is graded on seeds of its own, but most of its networks are the same in every set. Check the result once more with new drawn programs, for example `merlin oot run COMPILER --families dispatch_operation --count 60 --seed 4101`, on Atlas with the `grade-images` command above.

## If something goes wrong

The [list of problems](hiccups.md) has all that came up so far, with the owner of each fix. The most common ones for a first run:

| What you see | Reason and remedy |
| --- | --- |
| `no usable ... simulator` | The path is not set, or your build is not the pinned one. `merlin oot sims --design examples/designs/gemmini` shows which. Accept your own build with `--repin ENGINE` |
| `no usable cycle-accurate simulator` from `qualify` | It uses the RTL if you do not give `--fidelity functional` |
| a value in `.env` is not found | A comment at the end of the line became part of the value |
| `image baseline differs` (Atlas) | The image checker or the panel is newer than the baseline. Time the reference compiler again |
| every program fails to compile at once, `execvp codex-linux-sandbox` | The sandbox did not start. The grader tries three times; use fewer jobs with `MERLIN_OOT_JOBS` |
| programs time out | The machine is busy. `MERLIN_CPUS` limits the cores of a run |
| a run ends with `audit_failed` | The author named a closed folder in a command, even if the sandbox refused it |
