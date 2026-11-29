# MX-Gemmini simulators

MX-Gemmini is the microscaling Gemmini on branch `gemmini-mx-cleanup-mixed-prec` of `ucb-bar/gemmini`, at 573c801c. Its submodules are MxGen 646707ec, libgemmini 2096107 and gemmini-rocc-tests 8fd7183. One file per fidelity level lists the simulators for that level in preference order. A run asks for a level (`merlin oot run --fidelity cycle-accurate`) and gets the first option that is installed and matches its pin. `merlin oot sims --target mx_gemmini` lists them with their state on this host.

| level | options, in order | what runs | on this host |
|---|---|---|---|
| functional | `spike-mx` | chipyard's Spike with the branch's libgemmini, loaded by `--extlib`. It models the MX commands: FP8/FP6/FP4 operands, E8M0 scale blocks, BF16 accumulation, the LUT and requant paths. | `matmul_tiled_fp8_64x64` and `matmul_tiled_fp4_64x64` pass, in under a second each |
| cycle-approx | `spike-mx-timed` | the same Spike and library with `GEMMINI_MODE=both`. libgemmini's timing model (`gemmini_perf.*`, `perf/`) prices every command, fence and host store. `rdcycle` returns the modelled time, and the model's summary becomes the profile. | `matmul_tiled_fp8_64x64`: 4,423 cycles, against 4,376 measured on `verilator-mx` |
| cycle-accurate | `verilator-mx` | the chipyard Verilator simulation of `MxGemminiRocketConfig`, with SimDRAM's `mm_magic` memory | both tests pass; `matmul_tiled_fp8_64x64` takes about 2.5 minutes |
| fpga-sim | none | no FireSim bitstream with the MX unit exists | |

**Caution: integer code.** libgemmini still executes Gemmini's integer (int8) commands, but the MX RTL does not compute them. Run through Merlin's harness, the Gemmini fixture compiler, which emits int8 matmuls, passes on `spike-mx` and `spike-mx-timed`. It fails every output on `verilator-mx`, where every element reads `0x7F7F7F7F`. A program for this target is correct only if it is correct on `verilator-mx`. The Spike levels are for MX code that the branch's own tests cover.

The model's header (`software/libgemmini/gemmini_params.h`) has `ACC_ROWS 1024`, while the elaborated RTL's has 512. The timing model's qualification has not been established; the branch's own notes report RTL-calibrated agreement on its kernels.

## Where the builds are, and how they were made

`.env` says where each lives on a host:

| variable | holds |
|---|---|
| `MERLIN_EXT_CHIPYARD` | chipyard 1.14.0: Spike and the RISC-V toolchain |
| `MERLIN_EXT_MX_GEMMINI` | a clean checkout of the gemmini branch at 573c801c, with its submodules `mxgen`, `npu-exploration`, `software/libgemmini` and `software/gemmini-rocc-tests` initialised. It is checked against the pinned commits. |
| `MERLIN_EXT_MX_GEMMINI_SPIKE` | a directory with `libgemmini.so` |
| `MERLIN_EXT_MX_GEMMINI_VERILATOR` | a directory with `simulator-chipyard.harness-MxGemminiRocketConfig` |

- **`libgemmini.so`:** built by libgemmini's own Makefile (`make libgemmini.so`, with `RISCV` set to chipyard's riscv-tools and chipyard's conda g++ on `PATH`). The sources are a copy of `software/libgemmini`, with `software/gemmini-rocc-tests/include` placed beside it as `../gemmini-rocc-tests/include`, which the model includes.
- **The Verilator simulator:** chipyard does not contain the MX generator. An sbt project compiles the branch's `src/` and `mxgen/` against chipyard 1.14.0's `.classpath_cache/chipyard.jar`, using a copy of `MxGemminiRocketConfig` from the branch's `chipyard/GemminiConfigs.scala`, and runs `chipyard.Generator`. This produces 529 MB of FIRRTL, recorded by sha256 in `cycle-accurate.json`. chipyard's `sims/verilator` make then runs with `sim_dir` pointing outside the chipyard tree and the FIRRTL marked up to date (`-o`), so it only lowers and compiles: firtool 1.75, MacroCompiler, Verilator 5.022. The build took about 4 minutes at `-j12` and takes 1.9 GB.
- **The branch's tests:** `bareMetalC` tests are built with that directory's Makefile flags, `-DSPIKE_SIM` for Spike and `-DMX_ROCKET` for the RTL. The test environment comes from chipyard's riscv-tests. The `rocc-software` headers come from chipyard's gemmini-rocc-tests, because that submodule's HTTPS remote does not clone.

After a rebuild, `merlin oot sims --repin <name> --design examples/designs/mx_gemmini` rewrites the option's digests and commits; commit the change with the reason for the rebuild.
