# Atlas simulators

One file per fidelity level. Each file lists every simulator for that level in preference order (`merlin.oot.sims`; see `../../gemmini/sims/README.md` for how a level is chosen). Option names are unique across designs, so `--engine` names one simulator anywhere. An option with `"driver": null` is declared but not runnable: Merlin lists it with its pin state and never chooses it. An option with `unavailable` has a driver but no build yet (an FPGA image not built); it is listed with that reason and never chosen either.

| level | file | options, in order | status on this host |
|---|---|---|---|
| functional | `functional.json` | `npu-model-functional`: npu_model's functional interpreter for functional assembly (`.fs`) | declared, no driver yet; the checkout matches its pin |
| cycle-approx | `cycle-approx.json` | `npu-model`: npu_model's tick-based performance model (`scripts/run.py --hardware_config DefaultHardwareConfig`) | declared, no driver yet; the checkout matches its pin |
| cycle-accurate | `cycle-accurate.json` | 1. `verilator-atlas`: the full SoC, bringup-chipyard `EE290SimConfig` (Shuttle core, Saturn vector unit, Atlas tile) from atlas-npu `main`; 2. `atlas-arc`: a circt-arc (arcilator) model of AtlasCore alone | `verilator-atlas` runs and matches its pin (chosen); `atlas-arc` declared, no driver yet |
| fpga-sim | `fpga-sim.json` | `firesim-atlas`: the same SoC on an AWS F2 through FireSim (`EE290SimConfigFast`, FASED LLC + DDR3) | unavailable: no Atlas AGFI exists yet |

`verilator-atlas` declares `"concurrency": 4, "cpus": 1` in its `run`: at most four of its runs at once on the host, across every Merlin process, each holding one slot of the host's CPU pool. The SoC is larger than Gemmini's, so the cap is lower (`docs/cpu-pool.md`).

## cycle-accurate: the Verilator simulation

The RTL comes from two repositories. [atlas-npu](https://github.com/ucb-bar/atlas-npu) holds the Atlas tile, and its README says it is used only as a generator inside Chipyard. [bringup-chipyard](https://github.com/ucb-ee194-tapeout/bringup-chipyard) (`main`, `245f2a9`) holds the SoC configurations in `generators/chipyard/src/main/scala/config/AtlasConfigs.scala`. `EE290SimConfig` is the one atlas-npu's baremetal tests run on (`baremetal/Makefile`, `CONFIG ?= EE290SimConfig`). bringup-chipyard pins atlas-npu `0079c054`; the build checks out atlas-npu `main` (`eee27e2`) instead. `src/` and `chipyard/` are identical between the two, and the only commits in between change the baremetal assembler and bump npu-model.

Building it once, with the chipyard-1.14.0 conda environment (Verilator 5.022, firtool 1.75.0) and no change to that shared checkout:

```sh
git clone git@github.com:ucb-ee194-tapeout/bringup-chipyard.git atlas-chipyard && cd atlas-chipyard
git submodule update --init generators/{testchipip,rocket-chip,boom,rocket-chip-blocks,rocket-chip-inclusive-cache,icenet,constellation,bar-fetchers,shuttle,rerocc,hardfloat,diplomacy,tacit,atlas-npu} \
    tools/{cde,firrtl2,dsptools,rocket-dsp-utils,fixedpoint,DRAMSim2} sims/firesim
git submodule update --init --recursive generators/saturn
git -C generators/atlas-npu checkout main && git -C generators/atlas-npu submodule update --init dependencies/fpex dependencies/sp26-fp-units npu-model
PATH=$CHIPYARD/.conda-env/bin:$CHIPYARD/.conda-env/riscv-tools/bin:$PATH RISCV=$CHIPYARD/.conda-env/riscv-tools \
    make -C sims/verilator CONFIG=EE290SimConfig -j12      # about 21 minutes
```

atlas-npu's baremetal tests build with `make -C generators/atlas-npu/baremetal <test>` (the npu-model `uv` environment assembles them; the matmul golden generators also need numpy, numba and torch through `PYTHON=`). On this host `alu_basic` passes in 39 s of wall time, and `perf_mm_mxu0_64x64x64` passes all 1024 DRAM checks in 90 s (65,972 `mcycle`, MXU0 87 % utilised).

## fpga-sim: FireSim on F2

The FireSim target needs no new Scala: `WithDefaultFireSimBridges_WithFireSimConfigTweaks_chipyard.EE290SimConfigFast` composes FireSim's standard bridges and tweaks with bringup-chipyard's `EE290SimConfigFast`. That is `EE290SimConfig` without the Tacit trace encoder and its trace-sink DMA, which have no FireSim bridge. The platform configuration is the one the Gemmini image uses, `WithAutoILA_FRFCFS16GBQuadRankLLC4MB_BaseF2Config` (FR-FCFS DDR3 with a 4 MB LLC model). atlas-npu `main` already sizes VMEM at 1.5 MiB for FireSim ("1.5 MiB VMEM and Passing Firesim Tests").

Golden Gate elaboration, the F2 project sources (`replace-rtl`) and a Verilator metasimulation of the FireSim target all run locally. On this host the metasimulation passes `alu_basic` (54,053 `mcycle`) and `perf_mm_mxu0_64x64x64` (all 1024 DRAM checks, 91,793 `mcycle`, the same 291 Atlas compute cycles as the Verilator simulation). Its cycle counts are higher than the Verilator simulation's (32,123 and 65,972) because FireSim models DDR3 behind a 4 MB LLC and runs the buses at 1 GHz, where `EE290SimConfig` uses `mm_magic` at 500 MHz. Golden Gate needs firechip to compile, so the build also initialises the gemmini, nvdla, radiance and cva6 submodules; the metasimulation needs `EXTRA_VERILATOR_FLAGS="--assert -Wno-UNSIGNED"` because Saturn trips Verilator's `UNSIGNED` warning under `-Wall`. The F2 host driver (`FireSim-f2`) does not link here: it needs the AWS FPGA SDK's `libfpga_mgmt`, which FireSim's `infrasetup` builds on the run host. The bitstream does not: an F2 image is synthesised with Vivado 2024.1–2025.2 on a build instance (FireSim's default build farm is a `z1d.2xlarge`), uploaded to S3 and registered with `aws ec2 create-fpga-image`, which returns the AGFI. All of that goes through FireSim's manager and AWS. On this machine the manager and the F2 are started and stopped only by the `fpga-run-elf` and `fpga-run` wrappers, so a person has to authorise and run the build. `fpga-run-elf` also runs a fixed hardware configuration (the Gemmini image) through the `FsimRunElf` SSM document on the manager. Running Atlas ELFs needs the new hardware configuration added to the manager's hardware database (`config_hwdb.yaml`) and a way for the wrapper to choose it.

Once an AGFI exists, record it in `fpga-sim.json`: set `remote` to `{"hw_config": ..., "agfi": ..., "host_mhz": ...}` as Gemmini's file does, and remove `unavailable`.

## What a host sets

| variable | used by | points to |
|---|---|---|
| `MERLIN_EXT_ATLAS_CHIPYARD` | `verilator-atlas`, `firesim-atlas` (source check) | the bringup-chipyard checkout above |
| `MERLIN_ATLAS_VERILATOR` | `verilator-atlas` (optional) | the simulator binary itself, overriding the checkout's `sims/verilator/simulator-chipyard.harness-EE290SimConfig` |
| `MERLIN_EXT_NPU_MODEL` | `npu-model-functional`, `npu-model` | an npu_model checkout at the pinned commit |
| `MERLIN_EXT_ATLAS_ARC` | `atlas-arc` | the arc build directory (`mlc-overlay/runs/circt-arc/atlas/native_run/` holds the model) |

Each variable is looked up in the process environment first, then in `examples/designs/atlas/.env`, then in the repository's root `.env`. The design's `.env` is untracked and holds this host's paths for the variables below; `.env.example` beside it is the tracked template that lists each one with what it points to. Shared host tools (`MERLIN_EXT_CHIPYARD`, LLVM, Python environments, `MERLIN_EXT_SEARCH`) stay in the root `.env`. A tracked file cannot be committed once and then hold local edits: git shows it as modified from then on, and `skip-worktree` holds only in one clone and breaks on pull. That is why the bindings live in a template plus an ignored copy.

`merlin oot sims --setup --design examples/designs/atlas` fills that `.env` from what the host already has, so nothing is cloned or rebuilt twice. For each variable it reports `ok` (set, and the checkout is at the pinned commit or the file has the pinned sha256), `found` (an existing checkout or build under `$MERLIN_EXT_SEARCH` matches; it is written to the design's `.env`), `missing` (the clone command, or the build to run) or `conflict`. `--dry-run` only prints. `--clone DIR` clones what is missing into `DIR`, never inside `$MERLIN_EXT_READONLY`. `merlin oot sims` shows where each option's variables came from (`environment`, `design .env`, `root .env` or `unset`).

The `atlas-arc` model is a fresh elaboration (`5a0e200a`). It was built from atlas-npu `0079c054` (the same RTL as `main`), sp26-fp-units `9a0cc09c` and fpEX `ab0cf6f5` with Chisel 6.7.0, firtool 1.75 and CIRCT `267e183e0`. It is not the pinned gold AtlasCore dialect (`d0b4135a`). Record its results as "fresh elaboration 5a0e200a".

Both npu_model options pin upstream `main` at `b97b2f5`. atlas-npu `main` has npu_model at `337e9f2` as a submodule, so the model may be ahead of the RTL.

Run `merlin oot sims --check` to see each option and its pin state.
