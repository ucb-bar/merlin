# Variables set for child processes

Merlin starts other programs: **grader** tiers, the tool server of an agent, the compiler under test, simulators. It tells them what to do through the variables on this page. You do not set them. After this page you can read them in a log and use them in a grader of your own.

## What a grader tier receives

A grader tier is a command that prints a JSON verdict. It finds its work in these variables:

| Variable | Holds |
| --- | --- |
| `MERLIN_LOOP_WORKSPACE` | The directory to grade, by default a snapshot of the author's workspace. |
| `MERLIN_LOOP_ROUND`, `MERLIN_LOOP_RUN_DIR`, `MERLIN_ROUND_DIR` | The round index, the run directory and the directory of this round. |
| `MERLIN_SNAPSHOT_DIGEST` | The digest of the graded snapshot. |
| `MERLIN_LOOP_DENY` | Paths the code under test must not read. |
| `MERLIN_FINAL`, `MERLIN_FROZEN_EVALUATION` | `1` in a final tier, and in a grade made after authoring has stopped. |
| `MERLIN_EVAL_SEED` | The seed from which final tiers draw their programs. |
| `MERLIN_BASELINE`, `MERLIN_BASELINE_RECEIPTS` | The measurements a speed tier compares with. |
| `MERLIN_PROGRESS_TIER`, `MERLIN_DEVELOPMENT_PROGRESS` | Where a tier reports partial results while it runs. |
| `MERLIN_OOT_DESIGN`, `MERLIN_NATIVE_TARGET` | The design directory and the target the tier grades for. |
| `MERLIN_GRADE_SESSION`, `MERLIN_AGENT_SCRATCH` | The scratch directory of the session, removed when the session ends. |

A minimal tier that uses them:

```sh
#!/bin/sh
if make -C "$MERLIN_LOOP_WORKSPACE" test >&2; then
  echo '{"passed": true, "summary": "make test"}'
else
  echo '{"passed": false, "summary": "make test failed"}'
fi
```

The study inputs reach a tier the same way, under the names the study declares ([Variables for study inputs](variables-for-study-inputs.md)).

## What marks the conditions of a run

| Variable | Holds |
| --- | --- |
| `MERLIN_COMPILER_PROFILE` | The kind of compiler the author starts from. |
| `MERLIN_AGENT_AUTHORS_LOWERING` | `1` while an agent writes the compiler. Merlin then refuses to load a finished compiler for the same design. |
| `MERLIN_EXCLUDE_HW_CTRL` | `1` when the study withholds the control facts of the hardware. `merlin design inspect --control` honours it from your shell too. |
| `MERLIN_REQUIRE_REUSABLE_PLAN` | `1` when a compile must produce a plan that later runs can reuse. |
| `MERLIN_DISPATCH_OOT`, `MERLIN_DISPATCH_ENGINE`, `MERLIN_DISPATCH_CANDIDATES`, `MERLIN_DISPATCH_SELECTION` | The compiler, the simulator and the files of a dispatch schedule search. |

## What shares processors and caches

| Variable | Holds |
| --- | --- |
| `MERLIN_CPU_PRIORITY` | The class of the child: a grader tier queues as `GRADE`, a tool of the agent as `CHECK`. |
| `MERLIN_CPU_HELD` | The slots the parent holds, so that the child does not queue behind its own parent. |
| `MERLIN_CPU_CANDIDATE` | One identity for all tiers that grade the same snapshot. |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS` | Thread counts of numeric libraries, set to the slots held unless you set them. |
| `HF_HOME`, `TORCH_HOME`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `CCACHE_DIR`, `MERLIN_SHA256_CACHE` | Download and build caches inside the Merlin cache. |

```console
$ merlin cache env
```

prints the cache variables as shell assignments for this checkout.

Next: [Variables of the tutorial notebooks](variables-of-the-tutorial-notebooks.md)
