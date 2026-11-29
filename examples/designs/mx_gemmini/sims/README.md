# MX-Gemmini simulators

MX-Gemmini is the microscaling Gemmini on branch `gemmini-mx-cleanup-mixed-prec` of `ucb-bar/gemmini`, at 573c801c. Its submodules are MxGen 646707ec, libgemmini 2096107 and gemmini-rocc-tests 8fd7183. One file per fidelity level lists the simulators for that level in preference order. A run asks for a level (`merlin oot run --fidelity cycle-accurate`) and gets the first option that is installed and matches its pin. `merlin oot sims --target mx_gemmini` lists them with their state on this host.

| level | options, in order | what runs | on this host |
|---|---|---|---|
| functional | `spike-mx` | chipyard's Spike with the branch's libgemmini, loaded by `--extlib`. It models the MX commands: FP8/FP6/FP4 operands, E8M0 scale blocks, BF16 accumulation, the LUT and requant paths. | `matmul_tiled_fp8_64x64` and `matmul_tiled_fp4_64x64` pass, in under a second each |
| cycle-approx | `spike-mx-timed` | the same Spike and library with `GEMMINI_MODE=both`. libgemmini's timing model (`gemmini_perf.*`, `perf/`) prices every command, fence and host store. `rdcycle` returns the modelled time, and the model's summary becomes the profile. | `matmul_tiled_fp8_64x64`: 4,423 cycles, against 4,376 measured on `verilator-mx` |
| cycle-accurate | `verilator-mx` | the chipyard Verilator simulation of `MxGemminiRocketConfig`, with SimDRAM's `mm_magic` memory | both tests pass; `matmul_tiled_fp8_64x64` takes about 2.5 minutes |
| fpga-sim | none | no FireSim bitstream with the MX unit exists | |

`verilator-mx` declares `"concurrency": 8, "cpus": 1` in its `run`: at most eight of its runs at once on the host, across every Merlin process, each holding one slot of the host's CPU pool (`docs/cpu-pool.md`).

**Caution: integer code.** libgemmini still executes Gemmini's integer (int8) commands, but the MX RTL does not compute them. Run through Merlin's harness, the Gemmini fixture compiler, which emits int8 matmuls, passes on `spike-mx` and `spike-mx-timed`. It fails every output on `verilator-mx`, where every element reads `0x7F7F7F7F`. A program for this target is correct only if it is correct on `verilator-mx`. The Spike levels are for MX code that the branch's own tests cover.

The model's header (`software/libgemmini/gemmini_params.h`) has `ACC_ROWS 1024`, while the elaborated RTL's has 512. The timing model's qualification has not been established; the branch's own notes report RTL-calibrated agreement on its kernels.

## Where the builds are, and how they were made

The `.env` files say where each lives on a host:

| variable | holds |
|---|---|
| `MERLIN_EXT_CHIPYARD` | chipyard 1.14.0: Spike and the RISC-V toolchain |
| `MERLIN_EXT_MX_GEMMINI` | a clean checkout of the gemmini branch at 573c801c, with its submodules `mxgen`, `npu-exploration`, `software/libgemmini` and `software/gemmini-rocc-tests` initialised. It is checked against the pinned commits. |
| `MERLIN_EXT_MX_GEMMINI_SPIKE` | a directory with `libgemmini.so` |
| `MERLIN_EXT_MX_GEMMINI_VERILATOR` | a directory with `simulator-chipyard.harness-MxGemminiRocketConfig` |

Each variable is looked up in the process environment first, then in `examples/designs/mx_gemmini/.env`, then in the repository's root `.env`. The design's `.env` is untracked and holds this host's paths for the variables below; `.env.example` beside it is the tracked template that lists each one with what it points to. Shared host tools (`MERLIN_EXT_CHIPYARD`, LLVM, Python environments, `MERLIN_EXT_SEARCH`) stay in the root `.env`. A tracked file cannot be committed once and then hold local edits: git shows it as modified from then on, and `skip-worktree` holds only in one clone and breaks on pull. That is why the bindings live in a template plus an ignored copy.

`merlin oot sims --setup --design examples/designs/mx_gemmini` fills that `.env` from what the host already has, so nothing is cloned or rebuilt twice. For each variable it reports `ok` (set, and the checkout is at the pinned commit or the file has the pinned sha256), `found` (an existing checkout or build under `$MERLIN_EXT_SEARCH` matches; it is written to the design's `.env`), `missing` (the clone command, or the build to run) or `conflict`. `--dry-run` only prints. `--clone DIR` clones what is missing into `DIR`, never inside `$MERLIN_EXT_READONLY`. `merlin oot sims` shows where each option's variables came from (`environment`, `design .env`, `root .env` or `unset`).

- **`libgemmini.so`:** built by libgemmini's own Makefile (`make libgemmini.so`, with `RISCV` set to chipyard's riscv-tools and chipyard's conda g++ on `PATH`). The sources are a copy of `software/libgemmini`, with `software/gemmini-rocc-tests/include` placed beside it as `../gemmini-rocc-tests/include`, which the model includes.
- **The Verilator simulator:** chipyard does not contain the MX generator. An sbt project compiles the branch's `src/` and `mxgen/` against chipyard 1.14.0's `.classpath_cache/chipyard.jar`, using a copy of `MxGemminiRocketConfig` from the branch's `chipyard/GemminiConfigs.scala`, and runs `chipyard.Generator`. This produces 529 MB of FIRRTL, recorded by sha256 in `cycle-accurate.json`. chipyard's `sims/verilator` make then runs with `sim_dir` pointing outside the chipyard tree and the FIRRTL marked up to date (`-o`), so it only lowers and compiles: firtool 1.75, MacroCompiler, Verilator 5.022. The build took about 4 minutes at `-j12` and takes 1.9 GB.
- **The branch's tests:** `bareMetalC` tests are built with that directory's Makefile flags, `-DSPIKE_SIM` for Spike and `-DMX_ROCKET` for the RTL. The test environment comes from chipyard's riscv-tests. The `rocc-software` headers come from chipyard's gemmini-rocc-tests, because that submodule's HTTPS remote does not clone.

After a rebuild, `merlin oot sims --repin <name> --design examples/designs/mx_gemmini` rewrites the option's digests and commits; commit the change with the reason for the rebuild.
