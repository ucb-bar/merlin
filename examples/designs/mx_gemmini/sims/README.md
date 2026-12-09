# MX-Gemmini simulators

The design declares `spike-mx` for functional execution, `spike-mx-timed` for timing estimates, and `verilator-mx` for cycle-accurate execution. Use `merlin oot sims --target mx_gemmini --check` to inspect installed builds and their pins.

Gemmini integer commands can execute in the Spike extension even when the selected MX RTL does not implement the computation. Use the RTL engine to qualify code for the MX target.

## Where the builds are, and how they were made

The `.env` files say where each lives on a host:

| variable | holds |
|---|---|
| `MERLIN_EXT_CHIPYARD` | chipyard 1.14.0: Spike and the RISC-V toolchain |
| `MERLIN_EXT_MX_GEMMINI` | a clean checkout of the gemmini branch at 573c801c, with its submodules `mxgen`, `npu-exploration`, `software/libgemmini` and `software/gemmini-rocc-tests` initialised. It is checked against the pinned commits. |
| `MERLIN_EXT_MX_GEMMINI_SPIKE` | a directory with `libgemmini.so` |
| `MERLIN_EXT_MX_GEMMINI_VERILATOR` | a directory with `simulator-chipyard.harness-MxGemminiRocketConfig` |

Set these paths in the environment or [the design's local configuration](../.env.example).

- **`libgemmini.so`:** built by libgemmini's own Makefile (`make libgemmini.so`, with `RISCV` set to chipyard's riscv-tools and chipyard's conda g++ on `PATH`). The sources are a copy of `software/libgemmini`, with `software/gemmini-rocc-tests/include` placed beside it as `../gemmini-rocc-tests/include`, which the model includes.
- **The Verilator simulator:** chipyard does not contain the MX generator. An sbt project compiles the branch's `src/` and `mxgen/` against chipyard 1.14.0's `.classpath_cache/chipyard.jar`, using a copy of `MxGemminiRocketConfig` from the branch's `chipyard/GemminiConfigs.scala`, and runs `chipyard.Generator`. The elaborated FIRRTL digest is recorded in `cycle-accurate.json`. chipyard's `sims/verilator` make then runs with `sim_dir` pointing outside the chipyard tree and the FIRRTL marked up to date (`-o`), so it only lowers and compiles: firtool 1.75, MacroCompiler, Verilator 5.022.
- **The branch's tests:** `bareMetalC` tests are built with that directory's Makefile flags, `-DSPIKE_SIM` for Spike and `-DMX_ROCKET` for the RTL. The test environment comes from chipyard's riscv-tests. The `rocc-software` headers come from chipyard's gemmini-rocc-tests, because that submodule's HTTPS remote does not clone.

After a rebuild, `merlin oot sims --repin <name> --design examples/designs/mx_gemmini` rewrites the option's digests and commits; commit the change with the reason for the rebuild.
