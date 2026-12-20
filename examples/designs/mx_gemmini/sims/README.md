# MX-Gemmini simulators

The design declares `spike-mx` for functional execution, `spike-mx-timed` for timing estimates, and `verilator-mx` for cycle-accurate execution. Use `merlin oot sims --target mx_gemmini --check` to inspect installed builds and their pins.

Gemmini integer commands can execute in the Spike extension even when the selected MX RTL does not implement the computation. Use the RTL engine to qualify code for the MX target.

## Where the builds are, and how they were made

The `.env` files say where each lives on a host:

| variable | holds |
|---|---|
| `MERLIN_EXT_CHIPYARD` | chipyard 1.14.0: Spike and the RISC-V toolchain |
| `MERLIN_EXT_MX_GEMMINI` | a clean checkout of gemmini at 87f80e7a (grammy117/gemmini, branch `mx-bugfix`: `master` 27e74cd9 plus four commits), with its submodules `mxgen` (0fe52bc6), `software/libgemmini` (0b6b8300) and `software/gemmini-rocc-tests` (a8e1f335) initialised. It is checked against the pinned commits. |
| `MERLIN_EXT_MX_GEMMINI_SPIKE` | a directory with `libgemmini.so` |
| `MERLIN_EXT_MX_GEMMINI_VERILATOR` | a directory with `simulator-chipyard.harness-MxGemminiRocketConfig` |

Set these paths in the environment or [the design's local configuration](../.env.example).

- **Which RTL configuration:** `MxGemminiRocketConfig` (`chipyard/GemminiConfigs.scala`), which is `mxDefault` in `ConfigsMx.scala`: the DIM-16 MX mesh with its codebook LUT and two vector units. `provenance/sources.json` names it as `hardware.config`. `MxNoVpuGemminiRocketConfig` is the same mesh without the vector units.
- **The model's hardware parameters:** `spike-mx` and `spike-mx-timed` pin a `gemmini-params` role: `software/libgemmini/params/mx_d16_fp4_e3m2x2_e4m3_lut_vpu.yaml` in the gemmini checkout, the file that describes that configuration. Spike passes it as `GEMMINI_PARAMS`. libgemmini 0b6b8300 reads its hardware from this file; without it, it models every format and feature on.
- **`libgemmini.so`:** built by libgemmini's own Makefile (`make libgemmini.so`, with `RISCV` set to chipyard's riscv-tools and chipyard's conda g++ on `PATH`). The sources are a clone of `software/libgemmini` at the pinned commit, with `software/gemmini-rocc-tests` cloned beside it as `../gemmini-rocc-tests`: the model includes its `mx/include/vpu_ref.h`.
- **The Verilator simulator:** chipyard 1.14.0's own build, in a copy of the chipyard tree whose `generators/gemmini` is the pinned gemmini checkout with `mxgen` initialised. No build file is edited: chipyard compiles `generators/gemmini/chipyard/GemminiConfigs.scala` into its `chipyard` project, and gemmini's build adds `mxgen/src/main/scala`. `make -C sims/verilator CONFIG=MxGemminiRocketConfig` then elaborates, lowers and compiles with chipyard's default flags (firtool, MacroCompiler, Verilator 5.022). The elaborated FIRRTL digest is recorded in `cycle-accurate.json`. The pinned gemmini commit is not on ucb-bar/gemmini yet: once it lands there, rebuild from that commit and re-pin.
- **Host programs:** the MX tests are in gemmini-rocc-tests `mx/`. `mx/mxtests.py` writes `include/gemmini_params.h` from the same parameter file and builds them, so one ELF runs on Spike and on the RTL. The test environment comes from chipyard's riscv-tests.

After a rebuild, `merlin oot sims --repin <name> --design examples/designs/mx_gemmini` rewrites the option's digests and commits; commit the change with the reason for the rebuild.
