# Generate the functional compiler

The repository holds no finished Gemmini compiler. An agent writes one from an empty starter, against tests that Merlin derives from the design. The run checks correctness and Gemmini placement only, with Spike and Verilator and without a model capture or timing panel. [run-claude.json](run-claude.json) uses Claude Code as the author and [run.json](run.json) uses Codex.

1. Install Merlin, LLVM and the simulators as in the [main README](../../../../README.md). Set `MERLIN_EXT_CHIPYARD`, `MERLIN_MLIR_INSTALL` and `MERLIN_EXT_SPIKE_TIMING`. Point `MERLIN_M2M_DIR` at a checkout of the `model2mlir-frontend` commit in [sources.lock.json](../../../../sources.lock.json). Install and log in to the author's command line tool.

   Spike's Gemmini model needs [a rounding fix](../../../designs/gemmini/sims/libgemmini-rounding.patch). Apply it before you build the model, then pin your own builds. A run refuses to grade with a build that is not pinned. Keep the changed pins out of shared commits.

   ```sh
   patch -d "$SPIKE_TIMING/examples/gemmini" -p1 < examples/designs/gemmini/sims/libgemmini-rounding.patch
   python "$SPIKE_TIMING/examples/gemmini/build.py" --build-dir "$MERLIN_EXT_SPIKE_TIMING"
   merlin oot sims --target gemmini --repin spike
   merlin oot sims --target gemmini --repin verilator
   ```

2. Derive the public tests, and a second draw that the author cannot read. Choose your own seed and keep it out of the run directory.

   ```sh
   SPEC=examples/designs/gemmini/spec
   CONFIG=examples/experiments/gemmini/functional/run-claude.json
   CAPTURES=tests/fixtures/frontend
   merlin design support "$SPEC" --out "$WORK/derived" --bundle $CAPTURES/int8 --bundle $CAPTURES/fp32 \
     --bundle $CAPTURES/attention-int8 --bundle $CAPTURES/session-int8
   merlin design support "$SPEC" --seed "$SEED" --out "$WORK/fresh"
   ```

3. Bind the inputs, and list what the author may read. The sandbox then hides everything else outside the system directories, `/tmp` included. Merlin adds its own Python environment. Claude Code needs nothing from your home directory. Add `$HOME/.codex/packages` for a Codex author. Do not add `$HOME/.cache` or `$HOME/.local`, which can hold logs of earlier runs and credentials.

   ```sh
   export MERLIN_OPERATOR_PROGRAMS="$WORK/derived/programs" MERLIN_FRESH_OPERATOR_PROGRAMS="$WORK/fresh/programs"
   mkdir -p "$WORK/tmp"
   export TMPDIR="$WORK/tmp" CLAUDE_CODE_TMPDIR="$WORK/tmp"
   export MERLIN_AGENT_ALLOW="$TMPDIR:$PWD/$SPEC:$MERLIN_MLIR_INSTALL:$MERLIN_EXT_CHIPYARD/.conda-env/riscv-tools"
   merlin agent doctor "$CONFIG"
   ```

4. Start the run. The author may write for two hours, and grading does not count. If a version passes every check of a round, it is then graded on the hidden draw and on Verilator. A run refuses to start with less than 200 GB of free disk. Set `MERLIN_MIN_FREE`, for example to `30G`, on a smaller machine.

   ```sh
   merlin agent run "$CONFIG" --run-dir "$WORK/run"
   merlin agent status "$WORK/run"
   merlin oot export "$WORK/run" "$WORK/compiler"
   ```

   If no version passes, export the best one yourself and grade it on the hidden draw. `MERLIN_EXCLUDE_HW_CTRL` forbids Gemmini's hardware loops, as the run does. Use `--fidelity cycle-accurate --max-macs 300000` without the two limits for Verilator.

   ```sh
   export MERLIN_EXCLUDE_HW_CTRL=1
   merlin oot export "$WORK/run/stages/functional/gen-0/arm-0" "$WORK/compiler"
   merlin oot qualify "$WORK/compiler" --bundle "$WORK/fresh/programs" --whole-phase --verdict --fidelity functional \
     --limit-host-work --limit-code-growth --exact-float --timeout 600 --sandbox
   ```

5. Check every core ATen operation. The compiler runs its operations on Gemmini, and Merlin compiles the others for the CPU. `--sandbox` hides the expected results from the compiler. Add `--device FILE` to choose which operations belong to Gemmini.

   ```sh
   merlin design core --overload aten._fft_c2r.default --out "$WORK/core"
   merlin oot check-operators "$WORK/compiler" --design examples/designs/gemmini --derived "$WORK/derived" \
     --core "$WORK/core" --out "$WORK/check" --sandbox
   ```

[Test generation](../../../../src/merlin/testgen/README.md) explains the operator check.

## What the tiers check

`merlin design support` writes the PyTorch calls the search matched, imported as a user's program is, and the programs emitted from each region row. The run puts them in the author's starting repository, so the `operators` tier is feedback and not held-out evidence. The final `operators-fresh` tier grades the second draw.

| Check in `operators` | How the grader checks it |
| --- | --- |
| Host work | Replay each program on Spike and count host arithmetic and data traffic on program data. Fail a program above the limits in [host_work.py](../../../../src/merlin/oot/grading/host_work.py), unless `bundle.json` marks it `host_only` because the hardware cannot compute it alone. |
| Command order | Read the commands that each program issues on functional Spike. Fail a program that breaks an order, fence or local-address rule, even if its result is right. |
| Code growth | Compile one computation for each accepted form and region row at two sizes. Fail the compiler if the code grows more than the limit in [code_growth.py](../../../../src/merlin/oot/grading/code_growth.py). |

The `operators-rtl` tier runs the derived programs on Verilator, where the order of commands matters. A binary that passed is not simulated again in the same run. It leaves out the programs above its `--max-macs` limit and those that the derivation marks `slow`, and its verdict lists them under `larger_phases`. The limit counts loop steps and tensor elements. The programs above the limit can simulate for hours, and the `operators` tier runs them on Spike.
