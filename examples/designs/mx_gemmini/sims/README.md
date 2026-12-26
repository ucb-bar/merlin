# MX-Gemmini simulators

The design declares `spike-mx` for functional execution and `spike-mx-timed` for timing estimates. `verilator-mx`, the simulation of the RTL, is declared with `unavailable`: no simulator has been built from the pinned gemmini commit, so Merlin lists it and never chooses it. Use `merlin oot sims --target mx_gemmini --check` to inspect installed builds and their pins.

Gemmini integer commands can execute in the Spike extension even when the selected MX RTL does not implement the computation. A Spike result therefore does not qualify code for the RTL.

The Spike model also differs from the pinned RTL in the codebook flag. In the RTL, codebooks that a `LOOP_WS` loads for its operands leave the flag alone. In libgemmini 0b6b8300 they turn it on, together with a flag for each operand: a later matmul with E4M3 operands stops with `dual_throughput e4m3 ... is not enabled`, and E4M3 output comes out as codebook indices. A program that is to run on Spike therefore needs `MX_LUT_DISABLE` after every loop with codebooks, before the next E4M3 operand or output. Behind a loop with BF16 output the command changes nothing on the RTL.

## Where the builds are, and how they were made

The `.env` files say where each lives on a host:

| variable | holds |
|---|---|
| `MERLIN_EXT_CHIPYARD` | chipyard 1.14.0: Spike and the RISC-V toolchain |
| `MERLIN_EXT_MX_GEMMINI` | a clean checkout of gemmini at 6ef699ba (grammy117/gemmini, branch `mx-gem-patched`: `master` 27e74cd9 plus PRs 434 and 435), with its submodules `mxgen` (0fe52bc6), `software/libgemmini` (0b6b8300) and `software/gemmini-rocc-tests` (a8e1f335) initialised. It is checked against the pinned commits. |
| `MERLIN_EXT_MX_GEMMINI_SPIKE` | a directory with `libgemmini.so` |
| `MERLIN_EXT_MX_GEMMINI_VERILATOR` | a directory with `simulator-chipyard.harness-MxGemminiRocketConfig`; leave it empty until one is built from the pinned commit |

Set these paths in the environment or [the design's local configuration](../.env.example).

- **Which RTL configuration:** `MxGemminiRocketConfig` (`chipyard/GemminiConfigs.scala`), which is `mxDefault` in `ConfigsMx.scala`: the DIM-16 MX mesh with its codebook LUT and two vector units. `provenance/sources.json` names it as `hardware.config`. `MxNoVpuGemminiRocketConfig` is the same mesh without the vector units.
- **The model's hardware parameters:** `spike-mx` and `spike-mx-timed` pin a `gemmini-params` role: `software/libgemmini/params/mx_d16_fp4_e3m2x2_e4m3_lut_vpu.yaml` in the gemmini checkout, the file that describes that configuration. Spike passes it as `GEMMINI_PARAMS`. libgemmini 0b6b8300 reads its hardware from this file; without it, it models every format and feature on.
- **`libgemmini.so`:** built by libgemmini's own Makefile (`make libgemmini.so`, with `RISCV` set to chipyard's riscv-tools and chipyard's conda g++ on `PATH`). The sources are a clone of `software/libgemmini` at the pinned commit, with `software/gemmini-rocc-tests` cloned beside it as `../gemmini-rocc-tests`: the model includes its `mx/include/vpu_ref.h`.
- **The Verilator simulator:** chipyard 1.14.0's own build, in a copy of the chipyard tree whose `generators/gemmini` is the pinned gemmini checkout with `mxgen` initialised. No build file is edited: chipyard compiles `generators/gemmini/chipyard/GemminiConfigs.scala` into its `chipyard` project, and gemmini's build adds `mxgen/src/main/scala`. `make -C sims/verilator CONFIG=MxGemminiRocketConfig` then elaborates, lowers and compiles with chipyard's default flags (firtool, MacroCompiler, Verilator 5.022). `cycle-accurate.json` records the digest of the FIRRTL elaborated from the pinned source; the Verilator step has not been run on it. After the build, delete the `unavailable` line and run `merlin oot sims --repin verilator-mx`. The pinned gemmini commit is not on ucb-bar/gemmini yet: once both PRs land there, re-pin to that commit.
- **Host programs:** the MX tests are in gemmini-rocc-tests `mx/`. `mx/mxtests.py` writes `include/gemmini_params.h` from the same parameter file and builds them, so one ELF runs on Spike and on the RTL. The test environment comes from chipyard's riscv-tests.

After a rebuild, `merlin oot sims --repin <name> --design examples/designs/mx_gemmini` rewrites the option's digests and commits; commit the change with the reason for the rebuild.
