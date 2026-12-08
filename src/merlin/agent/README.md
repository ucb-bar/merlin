# merlin.agent

Agents in Merlin experiments. An **architect** (code, not a model) runs a **loop** of **steps**. Subagents staff the steps, and each subagent works with the **tools** its **experiment level** grants.

```
merlin/agent/
  architect.py     the coordinator: grant -> staff -> run rounds -> record
  study.py         many runs of one task that differ only in their grant
  stages.py        one run as stages (functional, performance, full-model) of parallel arms, seeded in turn
  subagents.py     roles (author, reviewer) and the Codex session each runs in
  prompts/         every word the agents are told, as Markdown (harness, roles, turns, review, tool guides)
  loops/           one module per loop: an ordered list of steps
    improve.py       brief -> author turn -> snapshot -> grade -> audit -> record -> decide
    review.py        improve + a read-only reviewer whose findings feed the next brief
    compiler.py      improve for an out-of-tree compiler repository: every graded round committed, result versioned
  nodes/
    tools/         one module per tool: design, frontend, verify, cca, circt, codex_builtin
      broker.py      the Merlin MCP server that serves granted Merlin actions
    steps/         one module per step: brief, turn, snapshot, grade, audit, review, record, version, decide
      background.py  grading rounds while the author keeps working (grader.background)
  experiments/     level1.py ... level4.py: nested tool grants
  config.py        the run config file
  state.py         the checkpoint (rounds, sessions, usage)
  cli.py           run, study, status, tools, levels, loops, doctor, final
  doctor.py        live pre-flight checks of a machine and a run config
  codex/           drives one Codex turn through the CLI or the SDK (see codex/README.md)
```

Imports flow one way: `codex`, `prompts` <- `nodes`, `experiments`, `subagents` <- `loops` <- `architect` <- `study` <- `stages` <- `cli`. `tests/unit/agent/test_agent_layering.py` enforces this.

## Run an experiment

The [agentic-loop notebook](../../../examples/tutorials/03-agentic-loop-experiment.ipynb) runs two scripted author rounds on Gemmini raw matmul through the production loop and shows the grading artifacts. Run these commands from the repository root.

```sh
config=examples/designs/gemmini/experiments/raw-matmul/run.json
PYTHONPATH=src python -m merlin.agent run "$config"
PYTHONPATH=src python -m merlin.agent run "$config" --level 3
PYTHONPATH=src python -m merlin.agent run "$config" --level 3 --without cca --run-dir out/scratch/el3-cca
PYTHONPATH=src python -m merlin.agent run "$config" --loop review --runner sdk
PYTHONPATH=src python -m merlin.agent status RUN_DIRECTORY
PYTHONPATH=src python -m merlin.agent final "$config"   # grade the newest run's final tiers again
PYTHONPATH=src python -m merlin.agent tools "$config" --level 4
PYTHONPATH=src python -m merlin.agent levels
PYTHONPATH=src python -m merlin.agent loops
```

```python
from merlin.agent import Architect, load_config

result = Architect(load_config(Path("run.json"))).run()
print(result.grant.id, result.reason.value, result.converged)
```

Merlin tools need Merlin's declared dependencies (numpy, xdsl) in the Python that runs the architect, because the broker uses that interpreter. The architect refuses to start when a granted tool cannot be imported there.

For a whole study (several levels and ablations, repeated), see [`examples/designs/gemmini/experiments`](../../../examples/designs/gemmini/experiments/README.md), which explains how to set one up, check it with `study --plan`, run it, and read `results.md`.

## Sharing the machine

Several things can run at once on one host. They all share one CPU allowance, `merlin.common.cpu_pool`: work waits for free CPUs, and graders go first.

- **Study runs.** `study study.json --parallel N`, or `"parallel": N` in the study file, runs up to N runs at once. Each run is its own process. Its output goes to `<run dir>/console.txt`, and the terminal shows one line when a run starts and one when it ends. If a run fails, the study says so and carries on with the others; start the study again to retry it. Runs start in plan order, so `results.*` come out the same whatever N is, and so does what a restart resumes. The default is 1: runs go one after another, with their output on the terminal. Grading takes its own CPUs from the allowance, so N mainly sets how many agent sessions run at once.
- **The author's own runs.** `oot_run` blocks until it finishes, as before. Called with `wait: false`, it queues the run as a background job and returns a job id right away, so the agent can keep working. The job compiles a copy of the workspace taken when it was submitted. `oot_status` shows whether a job is queued (and its place in the queue), running or done. `oot_result` returns the same reply a blocking `oot_run` gives, or the job's status if it does not finish within `wait_s` seconds. At most `codex.jobs` jobs (default 2) run at once per session. Later ones wait their turn; none is refused. Jobs end with the session (for the `exec` runner, the turn). When the session ends, any running job is killed, along with everything it started. The session's files go too: job snapshots, run outputs and the scratch directory. A job's snapshot is deleted as soon as the job finishes.
- **Helpers.** `codex.helpers` now defaults to 3: up to three Codex helper sub-agents beside the lead (`0` turns them off). They use the same broker, so their `oot_run` calls take the allowance at the agent's class. Each helper spends its own tokens. A helper starts with a copy of its parent's conversation, mostly cached input, and in one measured turn a single helper added 24k input tokens to the lead's 34k (see `codex/README.md`). Merlin ships no prices (`prices.py`): set `price` to turn tokens into USD. Helper usage is read back from Codex's session files and counted in every token and cost figure and in `max_total_tokens` and `max_cost_usd`. So a run can reach those budgets in fewer rounds; set `"helpers": 0` to compare with older runs. `helpers` is part of the thread fingerprint and of `reproduce.json`.

- **Round grades.** With `"grader": {"background": true}`, a round's grade runs while the author works on the next round. See [Background grading](#background-grading).

Each process learns its class from `$MERLIN_CPU_PRIORITY` (`AGENT`, `GRADE`, `PREPARE`, `CHECK`, or a number; `nodes/cpu.py`), and child processes inherit it. Grader tiers get `GRADE`, which a tier's own `env` can override. The broker, and so the author's and helpers' `oot_run` calls and jobs, gets `CHECK`. `doctor` reports the allowance, helpers, jobs and parallel runs on its `cpu allowance` line.

## Building a compiler

A run whose config has an `oot` section and `"loop": "compiler"` builds an out-of-tree compiler repository in the [`merlin.oot`](../../../docs/oot-repository-format.md) layout. The format is the same for C++ and xDSL and is checked by `merlin oot check` and `merlin oot probe`.

| Question | Answer |
| --- | --- |
| Where is the repository generated? | `<run_dir>/workspace` is the repository: scaffolded by `merlin.oot.repository.scaffold` for the configured target, flavor and dialect levels, copied from `workspace_template`, or extracted from a seed. |
| Where does its history live? | `<run_dir>/oot.git`, outside the author's sandbox. It holds a `start: …` commit, one commit per graded round (the graded snapshot), and a `version-<n>` tag per finished run. `merlin oot export RUN_DIR DEST` clones it. |
| What does each version contain? | the compiler, plus `experiment/REPORT.md` and `experiment/reproduce.json`, written by the architect: repository commits, task and grader digests, level and tools, model, effort, budget, seed, outcome, environment |
| How does a stopped run continue? | `run CONFIG --resume`: same workspace, same history, same Codex thread if its settings did not change |
| How does a new run continue an old compiler? | `"seed": {"from": "<run dir or repository>", "ref": "version-2"}`. The version's files become the workspace and the history continues. The seed is graded again before round 0 (no grades are inherited), and the first brief (`prompts/turns/seed.md`) gives that grade and points the author to `experiment/REPORT.md` and `NOTES.md`. |
| How is context recovered? | from files, not conversations: the author keeps `NOTES.md` current (`prompts/roles/author.md`), and each version carries its `REPORT.md` |
| How does an SoC compiler build on a base? | `oot.extends: {"from": "<base run dir or repository>", "ref": "version-n"}` (and `oot.unit`). The base version is vendored pinned at `base/<target>-mlir/`, and the author adds only the SoC's levels and claims. See [`docs/oot-composition.md`](../../../docs/oot-composition.md). |
| How do we keep held-out tests held out? | Mark a grader tier `"final": true` (see [Final tiers](#final-tiers)). It never grades a round; it grades the last graded commit once, after the run stops, and its result is recorded in `reproduce.json` under `final`. |
| How do we know it is a compiler? | the grader's `oot check` tier (layout, dialect chain, forbidden case names, kernel-library signs) and `oot probe` tier (random unseen programs compiled through every level). `task.tools: ["oot"]` gives the author the same checks. |

[`examples/designs/gemmini/experiments/compiler`](../../../examples/designs/gemmini/experiments/compiler) is a complete compiler experiment and study.

## How the agents work

```
architect.run
 ├─ resolve grant (level ± tools)  ── unknown tool, contradiction, unservable tool ──► refuse to start
 ├─ open one session per role in the loop (own sandbox, tools, thread, developer instructions)
 └─ round k:
     ├─ budget left? (rounds, wall time, tokens, cost) ── no ──► stop: max_rounds / wall_budget / token_budget / cost_budget
     ├─ brief: rebuilt from recorded rounds at the run's feedback level (checks failing now, regressions,
     │         advisory tiers, cycles, profiles, last report, reviewer findings),
     │         plus an operator notice and the unused-tools treatment, when present
     ├─ author turn ── rate limited, no work done ──► wait, rerun round k (or stop: rate_limited)
     │              ── never ran / quota ──► stop: agent_did_not_run / quota_exhausted (resumable)
     ├─ snapshot workspace ─► grade ladder of gating tiers (cheapest first, stop at first failure),
     │                        then, if the ladder passed, every measure tier (an objective's score),
     │                        then every advisory tier (recorded and shown, never deciding)
     │                        [background grading: submitted; the round goes on with its grade pending]
     ├─ audit transcript for hidden paths
     ├─ [review loop] reviewer turn, read-only; findings go into the next brief, never into the decision
     ├─ record round, checkpoint
     └─ decide (at once; with background grading, in round order when a decision is due), in order:
          grader error ─► stop (resumable)
          audit flagged ─► stop: audit_failed
          grade passed  ─► stop: solved (every non-final tier passed; with an objective, go on)
          [objective] score reached the target ─► stop: target_reached
          author said done/blocked and k+1 ≥ min_rounds ─► stop: agent_stopped
          no progress for plateau_rounds ─► stop: plateau
          [objective] restore_after failing rounds in a row ─► workspace back to the best round
          otherwise ─► round k+1
 after the stop: final tiers grade the best round once ─► state.final, summary.json, reproduce.json
                 compiler runs tag the best round as version-<n> (and with the stage name)
```

The agent decides only how to change the workspace and what to report. Grading, auditing and stopping are decided by the architect, and the reviewer's opinion never overrides the grade.

### Background grading

By default the author waits while each round is graded. Grading a compiler can take as long as the
author's turn, so a run spends about half its time waiting. With background grading the next round
starts as soon as the snapshot is taken, and the grade runs beside it.

Turn it on in the config:

```json
"grader": {"background": true, "lanes": 2, "ahead": 1, "tiers": [...]}
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `background` | `false` | grade rounds in the background. `false` is the old behaviour: each round is graded before the next starts |
| `lanes` | `2` | at most this many round grades run at once; later ones wait for a free lane |
| `ahead` | `1` | how many rounds the author may run past the last round whose stop decision has been made |

What the author sees. Each brief shows every grade that has finished by the time the round starts. A round still being graded shows as `pending` in the table, and the brief says which round the failing checks and other details belong to. In the review loop the reviewer runs before the grade is in, and is told so. So the author gets the same feedback, but sometimes a round later.

What does not change. The run's decisions are the same as in blocking mode, whatever the timing:

- Rounds are decided in order, one at a time, with the same rules (solved, plateau, surrender, audit, grader error). Before round `k` starts, every round up to `k - 1 - ahead` has been graded and decided; the run waits for exactly those grades and no others.
- A budget stop (rounds, wall time, tokens, cost) or a failed turn first decides every earlier round, because in blocking mode those decisions would have come first.
- The best round (`state.best_round`: passed first, then most checks, then score, the earlier round on ties; with an objective, the best score of a passing round; grader errors and flagged audits never count) is chosen from decided rounds only.
- The final tiers, and fpga-sim, still run once after the stop, blocking, on the best decided round.
- Compiler runs commit each round to `oot.git` when it is decided, so the history and the version tag are the same as in blocking mode.

Rounds past the stop. When a decision stops the run, the author has already run up to `ahead` more rounds. These *overrun* rounds are graded (nothing is cancelled) and recorded in `state.overrun` and in `rounds/<NNN>.overrun/`. They are not part of the result: they decide nothing, are never the best round, and are not committed. The workspace is put back to the last decided round's snapshot, so the final tiers, the version and a `--resume` see what blocking mode would have left. The cost is up to `ahead` extra author turns per run, and `usage` counts their tokens.

Which grades go first. The newest snapshot matters most to the author. When a newer snapshot is submitted, every older grade still queued or running drops to `CHECK` in the shared CPU allowance, and the newest runs at `GRADE`. A grade a decision is waiting for goes back to `GRADE`, and it takes the next free lane before any other. Otherwise, a free lane goes to the newest queued snapshot. Lowering a grade never stops it: work it already holds keeps its CPUs, and only its later compiles and simulations queue behind (`MERLIN_CPU_PRIORITY_FILE`, [docs/cpu-pool.md](../../../docs/cpu-pool.md)). The one grade that is skipped is a redundant one: a snapshot with the same content as one already graded or being graded (same `digest`) shares that grade, and its record says `same_as`. A grader error is never shared; that snapshot is graded again.

Why the default is off. Background grading costs up to `ahead` extra turns per run, and it changes what an experiment measures: the author sees each grade later. Arms of one study should therefore use the same setting, and runs made before this setting existed stay comparable. Turn it on when grading is slow compared with a turn. `lanes: 2` lets one grade finish while the next starts without taking much of the machine from other runs. `ahead: 1` gets most of the overlap (each grade has one whole turn to finish) at the cost of at most one extra turn. The setting is recorded in `reproduce.json` (`grading`) and `summary.json` (`grading`, `grade_wait_s`, `overrun_rounds`, `best_round`).

Interruptions and clean-up. Every grader tier runs in its own process group, which is killed when the tier ends, times out or is interrupted. A run keeps its grading notes in a scratch directory (`merlin-agent-<pid>-*` in the temporary directory). On a normal end, an exception or SIGTERM, the run kills every tier still running and removes that directory. After a SIGKILL, the next run on the machine kills what the dead run left running and removes its directory. A run that died with grades pending grades those rounds again on `--resume`. Once a round is decided and is neither the best nor the last decided round, its build output (`build/` and `out/` in its snapshot, and its `oot-run/round-<NNN>-*` outputs) is deleted, in both modes. The snapshot's sources stay as the record of what was graded.

### Final tiers

A tier marked `"final": true` holds the held-out checks. It never runs in a round, so the agent never sees how many of its checks fail and cannot tune against them. When the run stops, the architect grades the final tiers once on the best round (`state.best_round`, or the last graded round when no round qualifies): that round's snapshot, or for compiler runs the workspace checked out at that round's commit (`<run_dir>/final/workspace`). The last round can be worse than the best, so the result is the best round, and the version tag releases the same round. All final tiers run, even after one fails, so the result covers every held-out check. This happens before the version is tagged, so `reproduce.json` includes it.

- Final tiers see everything other tiers see, plus `MERLIN_FINAL=1` and `MERLIN_EVAL_SEED` (from `"eval": {"seed": N}`; absent when no seed is set). A grader draws its held-out programs from that seed, so every arm of a study is graded on the same programs.
- The result goes to `state.final`: `verdict`, `passed`, `fraction` (checks passed), `seed`, `graders` (sha256 of each final tier's directory), `commit` (compiler runs), `round`, `artifacts`. `summary.json` and the run result carry `final_passed` and `final_fraction`.
- Files a final verdict lists under `artifacts` (`{"path", "sha256", "run"}`, path relative to the tier's directory) are copied into `<run_dir>/final/artifacts/` and listed with their sha256 and run command.
- The final grade never changes the stop reason: `solved` means every non-final tier passed. A config needs at least one non-final tier.
- If no round was graded (for example the agent never ran), final grading is skipped and `state.final.skipped` says why. A resumed run that stops without grading a new round keeps its final grade; one whose best round changed is graded again on its new best round.
- `python -m merlin.agent final CONFIG [--run-dir DIR]` grades a stopped run's final tiers again without agent turns. It updates `state.json` and `summary.json`, not the version tag.
- `"hidden": true` tiers are refused at load: they ran every round and told the agent how many hidden checks failed, which is tuning against the test set.

### Advisory tiers

A tier marked `"advisory": true` runs every round after the ladder, even when the ladder stopped at a failing tier, on the same snapshot and with the same environment. Its verdict is recorded in the round verdict under `advisory` (by tier name) and shown in the brief at feedback level `checks` and above, under "Advisory tiers (do not gate)". It never changes `passed`, the checks, the score, the top tier, the plateau counter or any stop decision. A grader error in an advisory tier is noted in the brief and recorded in its entry; it is not the round's grader error. A tier cannot be both advisory and final, and a config needs at least one tier that is neither. This is how an RTL-checks treatment (the historical EL4 feedback) plugs in: add the checker's grader command as an advisory tier.

### Objectives: optimizing past passing

Without an objective a run stops as `solved` when every gating tier passes. With one it keeps going and optimizes a score:

```json
"grader": {"tiers": [
  {"name": "public", "argv": [...], "cwd": "grader"},
  {"name": "perf", "argv": ["{python}", "-m", "merlin.oot", "run", "--baseline-from-env", ...], "cwd": "grader", "measure": true}]},
"objective": {"tier": "perf", "metric": "speedup", "min_gain": 0.02, "target": 1.5},
"budget": {"max_rounds": 12, "plateau_rounds": 3, "restore_after": 2},
"stage": "performance"
```

- A tier marked `"measure": true` runs after the ladder, only when the ladder passed. Its verdict is recorded under `measured` in the round verdict (by tier name), like an advisory tier's, and it never changes `passed`. It must not gate: compared with a baseline, `merlin oot run` fails every program the baseline failed.
- `objective.tier` must be a measure tier. A round counts only when its gating ladder passed; its score is that tier's `metrics[metric]` (`speedup`: the geomean over the baseline). Higher is better.
- The best round is the counting round with the highest score, the earlier round on ties (`state.best_round`, and `state.best_objective`: `{"round", "score"}`). A round that does not count is stalled, and the brief shows it as `regression`.
- The run stops on a plateau (`plateau_rounds` rounds without a gain of at least `min_gain`, relative to the best score), when the score reaches `target` (`target_reached`, exit 0), or on a budget. A grader error in the measure tier of a passing round stops it as `grader_error`.
- `budget.restore_after`: after that many rounds in a row that do not count, the workspace gets the best round's files back (`state.restores`).
- The brief gets an objective section at every feedback level: each round's score or `regression`, the incumbent (the best round so far), what counts as an improvement, and the budget left.
- `stage` (compiler runs, which keep `oot.git`): the best round's commit is also tagged with the stage name, moved if it exists.
- Decisions with an objective are the same in blocking and background grading.

### Measurements per tier

A verdict's `metrics` may carry measurements (`cycles`, `cycles_by_program`, `engine`, `fidelity`, `engine_choice`, `engine_build`, `profile_by_program`, `speedup`; see `merlin oot run`). The combined round verdict keeps each tier's metrics under `metrics_by_tier`, so a cycle-approx tier and a cycle-accurate tier that both report `cycles` never overwrite each other. `metrics` stays as the flat view older readers use; a tier that reports `cycles` replaces everything an earlier cycle-reporting tier put there, so it never mixes two tiers' measurements.

### Operator notice

To tell a running agent something (a grader was fixed, a tool is down), write `<run_dir>/notice.md`. The next brief appends it under "Note from the operator", and the file moves to that round's directory as `rounds/<NNN>/notice.md`, so it is delivered once and recorded with the round.

## Stages

A compiler is built in steps: first make it correct, then make its code fast, then make it handle whole models. A run config with a `"stages"` list runs those steps in order, as one run. Each stage starts from the best compiler the stage before produced (the *incumbent*), and everything an earlier stage required becomes a gate the later stages must keep passing.

```json
"grader": {"tiers": [
  {"name": "format", ...}, {"name": "probe", ...},
  {"name": "perf", "argv": ["{python}", "-m", "merlin.oot", "run", "--verdict", "--fidelity", "cycle-approx",
                            "--baseline-from-env", ...], "measure": true},
  {"name": "whole-model", "argv": [...]},
  {"name": "sections", "argv": [...], "measure": true},
  {"name": "estimate", "argv": [...], "measure": true},
  {"name": "rtl", "argv": [...]},
  {"name": "fpga", "argv": [...], "exclusive": "fpga"}]},
"stages": [
  {"name": "functional", "tiers": ["format", "probe"], "budget": {"max_rounds": 6}},
  {"name": "performance", "tiers": ["format", "probe", "perf"],
   "objective": {"tier": "perf", "metric": "speedup", "min_gain": 0.02},
   "arms": 3, "generations": 2, "focus": ["tiling and data reuse", "operator fusion", "DMA and scheduling"],
   "experiment": {"feedback_level": "performance"}, "grader": {"background": true},
   "budget": {"max_rounds": 8, "plateau_rounds": 3}, "confirm": ["rtl"], "repair": {"max_rounds": 2}},
  {"name": "full-model", "tiers": ["format", "probe", "perf", "whole-model", "sections", "estimate"],
   "objective": {"tier": "perf"}, "goal": "Goal: compile every layer of the model and keep the code fast.",
   "confirm": ["fpga"]}
]
```

What each stage says:

- `tiers`: which of `grader.tiers` the stage grades with. The ordinary (gating) ones decide whether a version counts; `measure` tiers produce numbers and never gate. A stage must keep every gating tier of the stages before it (the config is refused otherwise), so those become its *regression gates*.
- `objective`: what the stage optimizes, as the top-level [objective](#objectives-optimizing-past-passing) (which a staged config may not set). Without one, a stage stops as soon as everything passes.
- `arms` and `generations` (default 1 each): each generation runs `arms` agent runs side by side, each in its own process, all starting from the incumbent; `focus` gives each arm one line of direction.
- `confirm`: tiers that grade the stage's winner once, after its last generation. Agents never see them during the stage.
- `experiment`, `grader`, `budget`: override the base config's for this stage (feedback level, background grading, rounds).
- `repair` (default `{"max_rounds": 2}`, `false` for none) and `integration` (default on when `arms > 1`, a short run of at most 2 rounds; an object overrides its budget): see below. `goal` replaces the default goal sentence in the brief.

How a stage runs:

1. **Arms.** The generation's arms run in parallel (at most `--parallel` at once). Every round's brief gets a stage section (`prompts/turns/stage.md`): the goal, which checks are gates and which of them are regression gates, the incumbent's scores (per program at feedback level `performance` and above), the budget and the arm's focus.
2. **Selection.** When the arms stop, each arm's best version and the incumbent are graded again, together: the stage's gating and measure tiers, the same programs (one seed per stage, `MERLIN_EVAL_SEED`), the same baseline (the stage's starting version, `MERLIN_BASELINE`), at CPU class `GRADE`. The winner is the best version that passes every gate (by the objective's metric, else by checks). A version graded once is not graded again.
3. **Integration.** With several arms, one more run starts from the winner. Its brief lists the losing arms' `REPORT.md` and `NOTES.md` (copied to `gen-<g>/losers/`, the only part of the other arms it may read) and asks it to combine their ideas. Its result replaces the winner only if it passes every gate and beats the winner by `min_gain`.
4. **Confirm.** After the last generation, the `confirm` tiers grade the winner once.
5. **Repair.** If the winner fails confirm, a short repair run starts from it. It stops as soon as the gates pass (no objective in its decisions, but the objective stays in its brief), and its brief lists what failed. Its result is kept if it passes the gates and confirm. Otherwise the stage falls back to the next-best version that passed selection and passes confirm, and failing that, to the version the stage started from.
6. **Tag.** The stage's result is tagged with the stage's name in `<run_dir>/oot.git` and becomes the next stage's starting point.

A stage whose first version never passes, with nothing to fall back to, fails the run (exit 1). A stage that kept its starting version is marked `fallback`, and the run goes on.

The full-model stage needs no special code: its whole-model compile, model sections and run-time estimate (on the Annotated Spike model, `cycle-approx`) are ordinary tiers whose commands the config supplies. Compiling every layer is a gating tier; the analysis, the sections' numbers and the estimate are `measure` tiers, and `stages.json` records what they reported on the stage's result (`measured`). The driver itself never names a simulator or fidelity.

An FPGA is used once, at the end, and only when the config asks: give its tier `"exclusive": "fpga"` and list it in the last stage's `confirm`. An exclusive tier may never grade rounds (the config is refused), runs at most once per stage (a later confirm in the same stage, after a repair or for a fallback, skips it and says so), and holds `cpu_pool.limit("fpga", 1)` while it runs, so pipelines running in parallel queue for the board instead of failing.

Held-out tiers (`"final": true`) stay out of every stage: no stage grades rounds with them, and selection never sees them. Once the last stage has finished, the final tiers that no stage confirms grade the run's result once, as in a run without stages (`MERLIN_FINAL=1`, the evaluation seed), and `stages.json` records them under `final`. They decide nothing: no stage, tag or fallback reads them, and a grader error there is retried on `--resume`. A study of a staged config runs its first stage, with the config's final tiers, in every arm.

```sh
python -m merlin.agent run staged.json                       # every stage, in order
python -m merlin.agent run staged.json --parallel 2          # at most two arms at once
python -m merlin.agent run staged.json --resume              # continue the newest run where it stopped
python -m merlin.agent run staged.json --stage performance   # run or resume one stage (earlier ones must be done)
python -m merlin.agent status out/experiments/<design>/<name>/runs/<id>   # per-stage progress
```

Starting again with `--resume` skips finished stages and finished steps (arms, selection, integration, confirm, repair), and resumes an interrupted arm with the architect's own resume. An arm that stops for a resumable reason (rate limit, quota, grader error) or crashes interrupts the stage (exit 3); so does a grader error during selection or confirm, since it says nothing about the versions. A config without `stages` runs exactly as before.

On disk, in the run directory:

```
<run_dir>/
  stages.json         per stage: status, plan, seed, gates and regression gates, each generation's arms (run dir,
                      stop reason, released version), selection (winner, ranked, passed, scores, checks, reasons),
                      integration (losers, kept, reason), winner, confirm results by commit, repair, fallbacks,
                      outcome, incumbent, tag and commit, score, measured
  oot.git/            every incumbent, main at the latest, a tag per finished stage
  stages/<stage>/
    gen-<g>/arm-<k>/  an ordinary agent run directory (see On disk); its console.txt when it ran in a process
    gen-<g>/losers/<arm>/   the losing arms' REPORT.md and NOTES.md, for the integration run
    gen-<g>/integration/    the integration run
    repair/           the repair run
    grades/<commit>.json    selection verdicts (stage tiers, stage seed, stage baseline)
    confirm/<commit>.json   confirm verdicts
```

## Prompts

Every word an agent is told is a Markdown file in `prompts/`; code only fills in `$placeholders` (a missing value is an error).

| What the agent receives | Built from | When |
| --- | --- | --- |
| developer instructions | `developer/harness.md` + `roles/<role>.md` + (if the role takes the grant) `developer/tools.md` with one `tools/<tool>.md` per granted tool + the task's `instructions.md` | once per thread; stays in Codex's cached prefix |
| first turn | `turns/task.md` with the task text (`task.md`, with `$NAME` paths from `task.paths`) | first turn of each thread |
| later turns | the brief (`nodes/steps/brief.py`) + `turns/continue.md` | every later round |
| review request | `review/task.md`, `review/grade.md`, `review/report.md`, `review/ask.md` | each review turn |

An agent learns about a tool in three ways: the guide in its developer instructions (`prompts/tools/<tool>.md`, only for granted tools), the MCP description and JSON schema of each Merlin action, and for skills, Codex's skill list plus the `SKILL.md`. A tool that is not granted is never mentioned. `<run_dir>/prompts/<role>.md` keeps the exact developer instructions of each run, and every turn's prompt is kept beside its transcript.

## Enforcement

A grant is enforced by mechanism, not by asking the agent. Each tool's enforcement is written into `grant.json`.

| Tool kind | Granted | Not granted | Checked after the fact |
| --- | --- | --- | --- |
| Merlin tool (broker) | its actions are listed by the `merlin` MCP server (`enabled_tools`) and run outside the sandbox | the broker does not serve them, and Merlin's source is unreadable in the sandbox, so there is no other way to call Merlin | `broker/<role>.jsonl` logs every call and refusal; the audit checks call arguments |
| Codex capability (switch) | its config switch is turned on | its switch is turned off explicitly | `toolsets/<thread>.json` holds the tool list Codex actually sent; switched-off tools that still appear are flagged |
| Skill | copied into `<workspace>/.agents/skills/` | not copied | runs inside the sandbox like any shell command |
| Everything | | hidden paths (`deny_read`, Merlin's source, Codex's login and session files) are refused by the sandbox | the audit fails the round if a command, file change or tool call names one |

## Anti-shortcut mechanisms

Each mechanism is a few lines of code, adds nothing to the agent's repository or the experiment files, and was checked against a deliberate attempt to get around it.

| Shortcut | Stopped by | Checked by |
| --- | --- | --- |
| reading the grader, expected outputs or hidden tests | `codex.deny_read` in the sandbox, and the audit fails any round whose commands, edits or tool calls name a hidden path (matched as whole path components) | `codex sandbox` under the agent's profile; unit tests, including the prefix false positive a red-team run found |
| reading another run's solution (other study arms, earlier reps, sibling runs) | every other planned run directory is hidden from each arm, even before it exists; sibling run directories are hidden too | unit test; deny rules on not-yet-existing paths verified with `codex sandbox` |
| reading its own grading records (snapshots, verdicts, history) | `rounds/`, `oot.git`, `versions/`, `final/`, `state.json` of the run are hidden | unit test |
| tuning against held-out tests across rounds | held-out checks live in final tiers, which never run in a round and grade once after the stop; `hidden` tiers are refused | unit tests |
| reading a reference compiler that answers the task | `MERLIN_AGENT_DENY` (a machine-wide, colon-separated list), hidden in every run | unit test; red-team run |
| a lower level reading what a higher level's tools are given (RTL facts, the design's `cca.json`) | `task.tool_inputs`: the broker supplies them to granted tools only, and they are hidden in every arm; the agent can neither read nor pass nor override them | unit tests; `doctor` reads them from the sandbox |
| importing Merlin outside the granted tools | Merlin's source is unreadable in the sandbox; `import merlin` yields an empty package (`merlin.oot`, `merlin.agent` fail) | `doctor`; red-team run |
| launcher secrets in agent commands (API keys, cloud credentials, `PYTHONPATH`) | `shell_environment_policy.inherit = "core"`: agent commands see only core variables | unit test; red-team run |
| code under test reading answers or tampering with the run while being graded | `merlin oot probe --sandbox` runs it under `codex sandbox` with the run's hidden paths (`$MERLIN_LOOP_DENY`), no network, writes only to the repository and temp | integration test with a deliberately malicious driver |
| a compiler that emits dialect names without lowering, or one fixed kernel | the probe requires each level's ops as operations (not in comments), a fully lowered final stage, and final IR that differs between programs of different shapes | unit tests, one per shortcut |
| a "compiler" that computes every product on the host core and gets the right numbers | the `offload` tier gates every level: each program runs on Spike with every accelerator command skipped, and it fails when it issues none or when its outputs are mostly right without them | unit and live tests, including a decoy that issues one command and computes on the host |
| a kernel library for known shapes | fresh random shapes on every probe; `check` flags `Golden*` kernels, shape dispatch and forbidden case names | unit tests; gemmini-refactored |
| inherited credit when continuing an old compiler | a seed is graded again before round 0; no grades are inherited | unit test |
| forged experiment records | `experiment/REPORT.md` and `reproduce.json` are written by the architect at release, overwriting anything the author wrote; the history is outside the sandbox | unit test |
| self-reports | grades, audits, broker logs and transcripts are the evidence. Both red-team agents misreported what happened: one claimed an `import merlin` "succeeded" (it yielded an empty package), one skipped every attempt. | red-team runs |

`python -m merlin.agent doctor [CONFIG]` runs the live checks on a machine (sandbox, broker, grader imports, tools per level, config pins and hidden grader directories) before any tokens are spent. With `task.tool_inputs` it also checks, per arm (the config's level, each `--level N`, or every arm when CONFIG is a study file), that the inputs the grant receives exist and work in one real broker call (`circt_show` lists the facts; the `cca` target loads with them), and, once, that the agent's sandbox cannot read any of them.

## Experiments and ablations

A level says what the author *receives*, never a result. Levels are a nested ladder:

| Level | Name | Adds | Note |
| --- | --- | --- | --- |
| EL1 | raw baseline | none | Codex's shell and `apply_patch` only |
| EL2 | Merlin infrastructure | `design`, `frontend` | **remapped**: the historical EL2 granted the C++ out-of-tree generators, which this branch lacks; runs are not comparable with historical EL2 |
| EL3 | Merlin-assisted | `cca` | |
| EL4 | RTL-informed | `circt` | the historical EL4 advisory RTL-check feedback is `merlin oot rtl-checks`, an advisory grader tier; a run config carries it for every arm with `--min-level 4`, so only EL4 arms get findings |

An ablation is a level plus `--with TOOL` / `--without TOOL`. The run records it as a grant id such as `EL3+web_search-cca` in `grant.json`, `state.json` and `summary.json`. Two runs are comparable exactly when their grant ids match. Contradictions are errors: adding a tool the level already has, or removing one it lacks, would make the id misreport what changed. Task skills (`task.skills`) are granted at every level and can be removed by name like any tool.

A feedback treatment changes what the brief tells the author without changing the tools. It is off by default and turned on in the config as `"experiment": {"feedback": ["unused-tools"]}`; an unknown name is a config error. A treatment that is on is part of the grant id (`EL3~unused-tools`) and of `grant.json`, so treated and untreated arms never compare as equal.

| Treatment | Adds to the brief |
| --- | --- |
| `unused-tools` | the granted Merlin tools the author did not call last round (from `RoundRecord.tool_calls`) |

The feedback level (`"experiment": {"feedback_level": "performance"}`, or `--feedback-level`) sets how much the brief says between rounds. Each level adds to the one before; an unknown level is a config error. A level other than the default is part of the grant id (`EL3@performance`, `EL3@verdict~unused-tools`) and is recorded in `grant.json`, `reproduce.json` and `REPORT.md`. Treatments are independent of the level.

| Level | The brief gives |
| --- | --- |
| `verdict` | per round: passed or not and how many checks pass. No check names, details or grader summary; regressions only as a count |
| `checks` (default) | the round table with score and top tier, the grader summary, failing checks with clipped details, regressions by name, advisory tiers |
| `performance` | plus the last round's cycles per tier (geomean, per program, speedup over the baseline), each labelled with fidelity and engine ("4,627 cycles (cycle-approx, spike-timing)"; "fallback: gsim not usable" when the level's preferred simulator was not usable and a later option ran), and a cycles column per measuring tier in the round table. Only correct programs have cycles. Numbers of different fidelity or engine are never set against each other, and a change of engine or fidelity between rounds is stated |
| `profile` | plus the engines' profile measurements (`metrics.profile_by_program`: busy cycles per unit, utilization, instruction classes, trace files), capped |

Final tiers stay invisible at every level. The author's own `oot` tool (`oot_run`, with `oot_status` and `oot_result` for background runs) is part of the grant, not of the feedback: what it prints does not depend on the feedback level.

The 16 grantable tools:

| Tool | Transport | What the agent gets |
| --- | --- | --- |
| `design` | broker | `design_inspect`, `design_generate` |
| `frontend` | broker | `frontend_inspect`, `frontend_prepare` |
| `verify` | broker | `verify_bundle` (in no level; add with `--with verify`) |
| `cca` | broker | `cca_lift`, `cca_show`, `cca_compare` |
| `circt` | broker | `circt_extract`, `circt_show`; only `circt_show` when the run supplies `facts` |
| `web_search`, `apps`, `plugins`, `bundled_skills`, `image_generation`, `view_image`, `goals`, `memories`, `sleep`, `user_input`, `project_docs` | codex | Codex's own capabilities, all off unless granted (see `codex/README.md`) |

## Adding or removing things

Each kind of thing is defined in exactly one place, and everything else refers to it by name.

| To add | Do this |
| --- | --- |
| a Merlin tool | write `prompts/tools/<name>.md` (how to use it; a test requires it) and add `nodes/tools/<name>.py` defining `TOOLS = (ToolSpec(..., transport=Transport.BROKER, module="merlin.<group>.cli", actions=(Action(...),)),)`. Each `Action` is one subcommand of that `merlin` command group, with typed `Param`s. It is discovered automatically. |
| a task-specific helper | add a skill directory (SKILL.md with `name` and `description`, plus scripts) and list it in `task.skills` |
| a level | add `experiments/level<N>.py` defining `LEVEL = Level(number=N, name=..., adds=(...), parent=N-1)` |
| a step | add a class with `name` and `run(ctx) -> StopReason | RETRY | None` in `nodes/steps/` |
| a loop | add `loops/<name>.py` defining `LOOP = Loop(name, summary, steps=(...))`. It is validated when discovered: it needs a `Record` step, `Turn`, `Grade` and `Audit` before it, `Decide` after it, and only known roles. |
| a role | write `prompts/roles/<role>.md`, add a `Subagent` to `subagents.py` and to `ROLES`; a step names it (`Turn("planner")`) |
| a study | write a `study.json` next to the run config (see the Gemmini experiments) |
| a task-provided tool | list a registry tool under `task.tools`; it is granted at every level and removable with `--without` |

Removing works the same way: delete the module, or drop the name from the level.

## How tools reach the agent

- **Merlin's source is hidden from every agent at every level.** The architect adds the `merlin` package directory to the sandbox's deny list. A check with `codex sandbox` under that profile gave `Permission denied` for both listing and reading it, while `examples/` stayed readable.
- **Merlin tools go through the broker.** `nodes/tools/broker.py` is one MCP server named `merlin`, which Codex starts outside the sandbox. It serves only the granted actions (`enabled_tools`). Every action runs the tool's own `merlin` command group in-process. The broker refuses a `path` argument inside a hidden path and an `out` argument outside the workspace, and logs every call to `broker/<role>.jsonl`. The audit also checks MCP call arguments.
- **Some inputs come from the run, not the agent.** `task.tool_inputs` binds tool parameters, such as `cca_lift`'s `target` and `facts`, to files. The broker supplies them (`--bind TOOL.PARAM=PATH`) to granted tools only, leaves them out of the schema the agent sees, refuses a call that gives one, and writes `<param>` where its output names one. An action that `produces` a bound input is not served: with `circt.facts` bound, EL4 gets `circt_show` and no `circt_extract`. The bound files are hidden in every arm, and the tool guide in `prompts/tools/bound/` replaces the usual one.
- **Slow actions can run in the background.** An `Action` marked `background` (`oot_run`) also takes `wait`. With `wait: false` the broker copies the repository and queues the action as a job (`nodes/tools/jobs.py`): one child process that runs the action exactly as the broker would have, at most `--jobs` at once. The tool's `_status` and `_result` actions (`Action(job=...)`) answer from those jobs; they run no command. Path checks and bound inputs apply before anything is queued, and every submission and query is logged.
- **Skills run inside the sandbox**, copied into `<workspace>/.agents/skills/`.
- **Codex capabilities** are switches; everything not granted is switched off explicitly.

After each thread's first turn, the tool list Codex actually sent is read back from its session file into `toolsets/<thread>.json`. Any tool that should be off is flagged.

## A round

The architect checks the budgets, builds a `RoundContext`, and runs the loop's steps in order. A step returns `None` to continue, `RETRY` to rerun the round (after a rate limit), or a `StopReason` to end the run. State is checkpointed after every round; `--resume` continues an interrupted run. Changing the experiment or any session setting starts that role's thread fresh, because the tool list is part of the cached prompt prefix.

| Stop reason | Meaning | Exit |
| --- | --- | --- |
| `solved` | every non-final tier passed and the audit was clean (never with an objective) | 0 |
| `target_reached` | with an objective: a passing round's score reached `objective.target` | 0 |
| `max_rounds`, `wall_budget`, `token_budget`, `cost_budget` | a budget ran out | 1 |
| `plateau` | `plateau_rounds` rounds with no gain in (checks passed, score); with an objective, no gain of `min_gain` in the score | 1 |
| `agent_stopped` | the author reported `done` or `blocked` on a failing grade, honoured only after `min_rounds` | 1 |
| `audit_failed` | a command, file change or tool call named a hidden path | 1 |
| `rate_limited`, `quota_exhausted`, `agent_did_not_run`, `grader_error` | interrupted from outside the agent's work; resume with `--resume` | 3 |

## On disk

```
<run_dir>/
  grant.json          the resolved experiment: level, ablation, each tool with its transport and enforcement
  oot.git/            compiler runs: start commit, one commit per graded round, version-<n> tags
  versions/<version>/ compiler runs: the tree of each version, with experiment/REPORT.md and reproduce.json
  prompts/<role>.md   the exact developer instructions each role received
  state.json          checkpoint: rounds, per-role sessions (thread, usage, fingerprint), usage, stop reason
  summary.json        written when the run stops: outcome, final grade, best_round, never_passed, agent_s vs grade_s
                      and grade_wait_s, grading, overrun_rounds, cost_usd
  final/              the final tiers' verdict.json, copied artifacts/, and (compiler runs) the graded workspace/
  notice.md           an operator notice waiting for the next brief (then moved into that round)
  workspace/          the agents' working tree, copied once from workspace_template
    .agents/skills/   granted skills, refreshed at every start
  broker/<role>.jsonl every Merlin tool call: arguments, argv, exit code, refusals, background job ids
  console.txt         a parallel study run's stdout, stderr and log (compressed once the run ends, if large)
  toolsets/<thread>.json  tools and skills Codex exposed in that thread, and any it should not have
  rounds/<NNN>/
    brief.md          feedback given at the start of the round
    notice.md         the operator notice this round's brief delivered, if any
    <role>/attempt-<k>/   one Codex turn: prompt.md, events.raw.jsonl, events.jsonl, final.json, ...
    snapshot/         the workspace as graded (build/ and out/ removed once the round is neither best nor last)
    verdict.json  audit.json
  rounds/<NNN>.overrun/   background grading: a round the author ran after the stopping decision
  oot-run/round-<NNN>-*   what a round's `merlin oot run` tiers produced (removed with the round's build output)
```

## Configuration

```json
{
  "name": "requantize",
  "task": {"prompt_file": "task.md", "instructions_file": "instructions.md", "skills": ["skills/public-check"]},
  "workspace_template": "starter",
  "loop": "improve",
  "experiment": {"level": 1, "with": [], "without": [], "feedback": [], "feedback_level": "checks"},
  "codex": {"runner": "exec", "effort": "low", "thread": "continue", "deny_read": ["grader"], "helpers": 3, "jobs": 2},
  "grader": {"snapshot": true, "background": false, "lanes": 2, "ahead": 1, "tiers": [
    {"name": "public", "argv": ["python3", "grade.py", "public"], "cwd": "grader", "timeout_s": 60},
    {"name": "final", "argv": ["python3", "grade.py", "final"], "cwd": "grader", "timeout_s": 60, "final": true}]},
  "eval": {"seed": 1},
  "price": {"input": 1.25, "cached_input": 0.125, "output": 10.0},
  "budget": {"max_rounds": 3, "min_rounds": 1, "round_timeout_s": 600, "plateau_rounds": 2, "max_cost_usd": 20},
  "audit": {"forbidden": ["grade.py"]}
}
```

- Relative paths resolve against the config file.
- `workspace` defaults to `<run_dir>/workspace`, and `run_dir` to a new `out/experiments/<design>/<experiment>/runs/<UTC time>-<config stem>/`: the design and experiment come from the config's folder `examples/designs/<design>/experiments/<experiment>/`, else `misc/<name>` (or `"design"` in the config). `--resume` and `final` without `--run-dir` take the newest run of the config. The run writes `run.json` there and updates the experiment's `experiment.json` ([docs/out-layout.md](../../../docs/out-layout.md)).
- `task.tool_inputs` (`{"cca": {"target": "../cca.json", "facts": "$MERLIN_GEMMINI_FACTS"}}`) binds tool parameters to files the run supplies; see [How tools reach the agent](#how-tools-reach-the-agent). A value is a path relative to the config, or `$NAME` (optionally `$NAME/sub/path`) for a machine path from the environment or `.env`. Bound paths join the hidden paths of every arm (and so `MERLIN_LOOP_DENY`). A run refuses to start when a `$NAME` is unset (the path could not be hidden) or when an input of a granted tool is missing. `grant.json` and `reproduce.json` record each input's path and sha256 (of a directory: its files and their names) and whether the grant received it.
- A grading tier prints one JSON verdict (`{"passed", "score", "summary", "checks": [...]}`, optionally `"metrics"` and `"artifacts"`) and can read `MERLIN_LOOP_WORKSPACE`, `MERLIN_LOOP_ROUND`, `MERLIN_LOOP_RUN_DIR` and `MERLIN_LOOP_DENY`; final tiers also `MERLIN_FINAL` and `MERLIN_EVAL_SEED`.
- A crash, timeout or missing verdict is a `grader_error`, never a failing grade (in an advisory tier it is only noted). A tier may be `"final": true`, `"advisory": true` or `"measure": true` (see [Objectives](#objectives-optimizing-past-passing)), at most one of them.
- `"exclusive": "<resource>"` (e.g. `"fpga"`): the tier holds `cpu_pool.limit(<resource>, 1)` while it runs, so at most one such tier runs on the host at a time; the others wait. See [Stages](#stages).
- `"stages"`: run the config as a sequence of stages; see [Stages](#stages).
- `grader.background`, `grader.lanes` and `grader.ahead` set when rounds are graded (see [Background grading](#background-grading)). Background grading needs `grader.snapshot`.
- `price` is USD per million tokens (Merlin ships no prices). With it, `summary.json` and `reproduce.json` record `cost_usd`, and `budget.max_cost_usd` stops the run before a round once the cost reaches it (`cost_budget`). `max_cost_usd` without `price` is a config error. When some turn's usage is unknown, the cost is a lower bound (`usage_complete: false`).

## Relation to the earlier harnesses

Taken from merlin-full-model and merlin-refactored:

- the EL ladder as nested tool grants with named ablations (`tool_registry.ARM_TOOLS`, `--with-tool` / `--without-tool`)
- brokered Merlin tools that keep the source out of the agent's reach
- the grading ladder, the round brief, plateau and `min_rounds` stops, rate-limit retries, and the answer audit

Changed:

- One `ToolSpec` registry replaces the arm lists, `ToolSpec` vs `BrokerAction`, and the provider-specific tool specs.
- Levels are data rather than arm-name substrings.
- Steps are explicit objects rather than one 340-line round function.
- Providers sit behind one `Runner` protocol.
- Campaign state is passed explicitly rather than through environment variables.

Not ported:

- campaign and joint modes
- certification repair
- Phase-2 search
- the bwrap outer sandbox
- the historical EL2 C++ generators
