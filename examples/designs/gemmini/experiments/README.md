# Gemmini agent experiments

Each agent experiment has a task, an independent grader, and a study that runs the task at several experiment levels. [Agent runner](../../../../src/merlin/agent/README.md)

| Experiment | What the agent does | What it tests |
| --- | --- | --- |
| [`compiler/`](compiler) | builds a Gemmini compiler (xDSL, dialect levels `tile` and `isa`) in the [`merlin.oot`](../../../../docs/oot-repository-format.md) layout, as a versioned repository, in three stages: correct, fast, whole model | the layout and the compiler-not-library rules (`merlin oot check`), compiling random unseen programs through every level (`merlin oot probe`), executing them on the Gemmini RTL with every output compared to Merlin's reference (`merlin oot run`), then the speed of its code and a whole ResNet-50 (see `compiler/grader/README.md`). |
| [`raw-matmul/`](raw-matmul) | implements Gemmini's raw signed-i8 → i32 matrix path in Python | that the harness, the grader and the level ladder work on a real design. With int8 operands and 16-wide panels the declared 20-bit partial sum never overflows, so the task is an exact integer matrix product: too easy to separate the levels. Use it as a setup check and a template. |

The [replay tools](replay/README.md) rebuild evidence from the archived study and exercise individual Gemmini compiler behaviors. Use [Notebook 02](../../../tutorials/02-experiment-prep.ipynb) to prepare a new study.

## Before the first run

1. **Codex.** Install the Codex CLI and log in (`codex login`). For the SDK runner, also `pip install openai-codex`.
2. **Python.** The interpreter that runs `python -m merlin.agent` must have Merlin's dependencies (`pip install -e .`, or numpy and xdsl with `PYTHONPATH=src`). The Merlin tool broker and graders written with `{python}` run under it. A level whose tools cannot be imported refuses to start.
3. **Check the setup without spending tokens:**

   ```sh
   export PYTHONPATH=src
   python -m merlin.agent levels                                    # the ladder and its tools
   python -m merlin.agent tools  examples/designs/gemmini/experiments/raw-matmul/run.json --level 3
   python -m merlin.agent study  examples/designs/gemmini/experiments/raw-matmul/study.json --plan
   ```

   `python -m merlin.agent doctor <run.json>` runs the live checks: the sandbox hides Merlin's source, the tool broker answers, graders can import Merlin, each level's tools load, model and effort are pinned, and private grader directories are hidden.

   `--plan` lists every run with its directory and status, and the problems that would make the study invalid: an unknown tool, two arms with the same grant, a tool that cannot be served, a missing tool input, or an unpinned model or effort.
4. **RTL facts (compiler experiment).** `compiler/run.json` supplies EL3's `cca` with `examples/designs/gemmini/cca.json` and the RTL facts, and EL4's `circt` with the same facts, through `task.tool_inputs`; the facts directory is `$MERLIN_GEMMINI_FACTS` (set it in the environment or `.env`). Extract it once with `merlin circt extract ... --name gemmini --out out/tools/circt/gemmini` (the full command is in [`../README.md`](../README.md#rtl-facts)), set `MERLIN_GEMMINI_FACTS` to that directory, and check it with `python -m merlin.agent doctor examples/designs/gemmini/experiments/compiler/study.json`, which reports each arm's inputs, calls the tools on them and confirms the agent's sandbox cannot read them at any level.

## The compiler experiment's stages and simulators

`compiler/run.json` is a staged run (see "Stages" in [`src/merlin/agent/README.md`](../../../../src/merlin/agent/README.md)): a `functional` stage until the compiler passes every gate, a `performance` stage (3 arms, up to 3 generations) that makes its code faster, and a `full-model` stage that compiles ResNet-50 whole and makes it faster. Each stage starts from the one before and keeps its gates.

In plain terms, two simulators share the work:

- **Correctness is judged on the RTL (gsim, `cycle-accurate`).** Gemmini's Spike model is not fully faithful: it passes code that forgets its final fence, which the RTL fails, because it executes each command at once. (It used to crash on an address form the RTL accepts, `0xE0007FFF`; the vendored `libgemmini.so` both Spike levels now load decodes addresses as the RTL does.) So the correctness gates that execute programs stay on gsim, kept small (3 programs and one small model phase per round), and the command-stream check `rtl-checks` gates the fence and the output stores.
- **Speed is scored on Annotated Spike (`cycle-approx`).** It is 46 to 210 times faster than gsim, and its calibrated model is within 2.7-7% of gsim (median) on compiler lineages held out of its fit, so every score (24 product programs, 10 model-layer programs, the small phase, ResNet-50's 54 contraction sites, its sections and a whole-model estimate) comes from it. A program it cannot time is correct but left out of the score, and the brief names it; a program it crashes on is judged on gsim instead. A faster winner is confirmed on gsim (4 programs) before it is accepted.
- **Whole models never run on gsim** (hundreds of CPU-hours). They are scored on Annotated Spike, and `compiler/run-fpga.json` confirms the result once on the FPGA (FireSim).

The Spike address-decoding fix has landed (a libgemmini patch and the timing model's address decoder). With it the correctness gates can move to Annotated Spike too, with anything Spike crashes on or cannot time escalated to gsim; gsim then serves only the held-out `cycle-accurate` tier, escalations, confirmations and periodic calibration.

`compiler/study.json`, the level study, runs the `functional` stage in every arm.

## Run

```sh
python -m merlin.agent study examples/designs/gemmini/experiments/raw-matmul/study.json         # every arm
python -m merlin.agent study examples/designs/gemmini/experiments/raw-matmul/study.json --only EL3
python -m merlin.agent run   examples/designs/gemmini/experiments/raw-matmul/run.json --level 2  # one run
python -m merlin.agent status out/experiments/gemmini/raw-matmul/runs/<id>-study/EL2/rep-0
```

- A study is one run of its experiment: `out/experiments/gemmini/<experiment>/runs/<UTC time>-study/<grant id>/rep-<k>/`. A single `run` goes to `out/experiments/gemmini/<experiment>/runs/<UTC time>-run/`. `merlin out ls` lists them. [Output layout](../../../../docs/out-layout.md)
- `--parallel N` (or `"parallel": N` in `study.json`) runs up to N runs at once, each in its own process. Each run's output goes to `console.txt` in its run directory, and the terminal shows one line per start and finish. If a run fails, the study reports it and finishes the others; start the study again to retry it. The results are the same whatever N is. All runs share the machine's CPU allowance (`MERLIN_CPUS`, default all CPUs), and grading goes first, so N mostly sets how many agent sessions run at once. Check the plan first: `--plan` shows how many will run at once.
- Running the study again continues its newest run: it skips finished runs and resumes interrupted ones, such as after a rate limit or quota stop (exit code 3). Once every arm has finished, starting the study again begins a new run; `--report` rebuilds the results of the newest one.
- When it finishes, `results.md` and `results.json` in the study directory give, per arm: runs finished, runs solved, mean rounds, tokens and active time, and stop reasons.

## Make a new experiment

Copy `raw-matmul/` and change these parts:

| File | Holds | Rules |
| --- | --- | --- |
| `task.md` | what the agent must achieve | Write the goal and the interface, not the method. Name inputs with `$NAME` placeholders and map them in `run.json` under `task.paths`, so the prompt never holds a machine path. |
| `instructions.md` | constraints that hold every turn (language, libraries, signature) | Becomes part of the developer instructions, which are fixed for the whole run. |
| `starter/` | the workspace the agent starts from | Copied once per run. Keep it small; the agent edits it. |
| `grader/` | the independent grader | One command per tier that prints `{"passed", "score", "summary", "checks"}`. Must not import the agent's code into its own process: run it in a child process with a time limit, as `grade.py` does. Keep held-out cases in a mode (`grade.py final`) that only a final tier runs. |
| `run.json` | the run config | Pin `codex.model` and `codex.effort`. Put the grader directory in `codex.deny_read` and name it in `audit.forbidden`. Use `{python}` in grader commands that need Merlin. Mark the held-out tier `"final": true` and set `"eval": {"seed": N}`. |
| `study.json` | the arms and repeats | Each arm is `{"level": N, "with": [...], "without": [...]}`, optionally with `"feedback": [...]` and `"feedback_level"`. Every arm shares the task, grader, budget, model and effort, so only the grant varies. |
| `skills/` (optional) | task-specific helper scripts with a `SKILL.md` | Listed in `task.skills`. Granted at every level, removable with `"without": ["<skill name>"]`. |

## What makes a study valid

- **One thing varies.** Arms differ only in level and ablation. The architect records each arm's grant id (`EL3-cca`, `EL2+verify`), and two runs are comparable exactly when their grant ids match.
- **The grader is independent.** It runs outside the agent's sandbox, on a snapshot taken after the turn. Its expected values come from a reference that does not depend on the agent, here Merlin's design reference. A grader crash or timeout is a `grader_error`, never a failing grade.
- **Hidden means hidden.** Files the agent must not read go in `deny_read`. The sandbox refuses them, and the audit fails any round whose commands, file edits or tool calls name them. Merlin's own source is always hidden; agents use Merlin only through granted tools.
- **Runs cannot see each other.** Each arm's run directory is hidden from every other arm. Put reference compilers that would answer the task in `MERLIN_AGENT_DENY` (colon-separated paths) on the machine that runs the study.
- **Grade agent code in the sandbox.** Use `--sandbox` on `merlin oot probe` tiers so the code under test cannot read the answers or touch the run.
- **Self-reports are not evidence.** An agent's summary can describe commands it never ran. Use the grade, the audit, `broker/<role>.jsonl` and the transcripts in `rounds/`.
- **Repeat.** One run per arm says little. Set `repeats` to at least 3 before comparing arms, and report the solved count, not only the mean.
- **Budgets are part of the treatment.** Keep `budget` identical across arms; a larger budget is a different experiment.

## Held-out grading, advisory tiers, feedback levels, seeds, notices and cost

**Final tiers.** Each experiment's grader has two kinds of tier. The `public` tier runs after every round, and its failures go back to the agent in the next brief. The `final` tier (`"final": true` in `run.json`) holds the held-out cases. It never runs during the run, so the agent never learns how many of them fail and cannot tune its work against them. When the run stops, the architect runs the final tier once on the last graded round and records the result: `final_passed` and `final_fraction` in `summary.json`, the full verdict in `state.json`, and for compiler runs a `final` section in `experiment/reproduce.json`. Report both: "solved" means the public tiers pass, and the final result says whether the solution holds on cases the agent never saw. The final result never changes how the run stopped. To grade a stopped run's final tier again (for example after fixing the grader), run `python -m merlin.agent final <run.json> --run-dir <run dir>`; it runs no agent turns.

**Advisory tiers.** A tier marked `"advisory": true` runs every round after the gating tiers, even when they stopped at a failure. Its result is recorded in the round verdict under `advisory` and shown in the brief under "Advisory tiers (do not gate)", but it never decides whether the round passes, its score, the plateau or the stop; a grader error in it is only noted. Use it for checks the author should hear about without being graded on them, such as RTL checks (the historical EL4 treatment; its checker is ported separately as a grader command). A tier cannot be both advisory and final.

**Feedback levels.** `"experiment": {"feedback_level": ...}` (or a study arm's `"feedback_level"`) sets how much the brief tells the author between rounds, an experiment axis next to the tool levels EL1-EL4. Each level adds to the one before:

| Level | The brief gives |
| --- | --- |
| `verdict` | per round: passed or not and how many checks pass; no check names or details, regressions only as a count |
| `checks` (default) | the failing checks with details, regressions, the grader summary and advisory tiers |
| `performance` | plus the last round's cycles per tier, each labelled with fidelity and engine ("4,627 cycles (cycle-approx, spike-timing)", with "fallback: gsim not usable" when a later option of the level ran), per-program cycles, speedup over the baseline, and a cycles column per tier in the round table; a change of engine or fidelity between rounds is stated, never compared |
| `profile` | plus the engines' profile measurements (busy cycles per unit, utilization, instruction classes, trace files), capped |

A level other than `checks` is part of the grant id (`EL3@performance`), so arms at different levels never compare as equal; `reproduce.json` and `REPORT.md` record it. The study report notes when arms differ in feedback level, warns when they also differ in tools, summarises cycles per tier, fidelity and engine without pooling them, and warns when a tier's fidelity or engine build differs between runs. Final tiers stay invisible at every level. The author's own `oot_run` action is a tool grant, not feedback: its output does not depend on the level.

**Eval seed.** `"eval": {"seed": 1}` in `run.json` is passed to final tiers as `MERLIN_EVAL_SEED` (with `MERLIN_FINAL=1`). A grader that draws random held-out programs uses it, so every arm and repeat of a study is graded on the same programs. Change the seed only between studies, never between arms.

**Operator notice.** To tell a running agent something, such as "the grader was fixed", write it to `<run dir>/notice.md`. The next round's brief includes it under "Note from the operator", and the file moves to `rounds/<NNN>/notice.md`, so it is delivered once and kept with the round it went to. A notice is a change to the treatment: give the same notice to every arm, or note it when you report.

**Spend cap.** Add a `price` section (USD per million tokens: `{"input", "cached_input", "output"}`) and `budget.max_cost_usd`. Before each round the architect computes the cost so far and stops with `cost_budget` once it reaches the cap. With a price, `summary.json` and `reproduce.json` record `cost_usd`. A cap without a price is a config error, because an unknown cost would never stop the run.

## Compiler experiments: versions, resume, seeds

A compiler experiment (`"loop": "compiler"` with an `oot` section) keeps every graded round in `<run_dir>/oot.git` and tags a `version-<n>` when it stops. Each version contains `experiment/REPORT.md` and `experiment/reproduce.json`, which record:

- every repository's commit and dirty state;
- the task, grader and prompt digests;
- the level and tools;
- model, effort and budget;
- the seed, the outcome and the environment.

- **Continue an interrupted run:** run it again with `--resume`.
- **Start a new run from an earlier compiler:** add `"seed": {"from": "<earlier run dir>", "ref": "version-1"}` to its config. The new run is graded fresh before round 0, so it inherits no results. Its history continues as `version-2`.
- **Review or publish a compiler:** `python -m merlin.oot export <run_dir> <dest>`.

## Performance study

The level study asks whether an agent builds a correct compiler. A performance study asks whether it makes a correct compiler faster. Seed every run from a compiler version that already passes, and add a final tier that executes the same programs with the result and with the seed. In a copy of `compiler/run.json` (say `compiler/speedup.json`):

```json
"seed": {"from": "<run dir of a correct compiler>", "ref": "version-1"},
```

and, in `grader.tiers`:

```json
{"name": "speedup", "cwd": "grader", "timeout_s": 3600, "final": true,
 "argv": ["{python}", "-m", "merlin.oot", "run", "--verdict", "--fidelity", "cycle-accurate", "--baseline-from-env",
          "--count", "8", "--families", "matmul,matmul_bias", "--max-dim", "24", "--timeout", "480", "--sandbox"]}
```

Its study file differs from `compiler/study.json` only in the run config: `{"name": "gemmini-compiler-speedup", "run": "speedup.json", "repeats": 3, "eval_seed": 2, "arms": [{"level": 1}, {"level": 3}]}`.

- **The baseline is where the run started.** The architect extracts the seed version once into `<run_dir>/baseline/`, hides it from the agent like the run's other records, and gives every tier `MERLIN_BASELINE=<run_dir>/baseline`. Only a tier that passes `--baseline-from-env` uses it. An unseeded run has no baseline, and the same tier then grades without speedups.
- **Identical programs, gated on correctness.** The tier draws its programs from the eval seed and compiles and runs each with both compilers. A program passes only if both results are correct. The verdict's `metrics` carry `speedup` (the geomean over programs of baseline cycles / candidate cycles) and `speedup_by_program`.
- **Where to read it.** `results.md` gives each arm's final pass rate. The speedup is in each run's final verdict: `final.verdict.metrics.speedup` in `state.json`, and the `final` section of `experiment/reproduce.json`.
- **Keep the seed's records hidden.** The seed run's directory holds its own final verdict, which lists the programs it was graded on. Put that directory in `MERLIN_AGENT_DENY` and use a different `eval_seed` from the study that produced the seed.

During a round the author can execute its own output with the `oot` tool's `oot_run` action: a few small programs, from public seeds, never the eval seed or the baseline.

## What a run records

Per run directory:

- `grant.json`: the level, the ablation, and each tool with how it is enforced.
- `prompts/<role>.md`: the exact developer instructions each role received.
- `rounds/<NNN>/`: the brief, each turn's prompt and transcript, the graded snapshot, the verdict and the audit.
- `broker/<role>.jsonl`: every Merlin tool call, including refusals.
- `toolsets/<thread>.json`: the tools Codex actually exposed, checked against the grant.
- `summary.json`: the outcome, the final grade, the checks that never passed (`never_passed`), agent time against grading time (`agent_s`, `grade_s`) and, with a price, `cost_usd`.
- `final/`: the final tier's verdict and any files it produced (`artifacts/`).

## What these experiments do not cover

The raw-matmul grader checks numerical results on the host. It does not compile for Gemmini or run on Spike, Verilator or FireSim. A backend experiment needs a grader tier that builds the agent's output for the target and runs it on a simulator. It also needs the RTL facts directory (`merlin circt extract`, see [`../README.md`](../README.md)) staged for EL4's `circt` and EL3's `cca` tools. FPGA runs go through `fpga-run-elf` only; graders must never start or stop the FPGA manager themselves.
