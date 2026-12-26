# Atlas simulators

One file per fidelity level. Each file lists every simulator for that level in preference order (`merlin.oot.sims`; see `../../gemmini/sims/README.md` for how a level is chosen). Option names are unique across designs, so `--engine` names one simulator anywhere. An option with `"driver": null` is declared but not runnable: Merlin lists it with its pin state and never chooses it. An option with `unavailable` has a driver but no build yet (an FPGA image not built); it is listed with that reason and never chosen either.

| level | file | options, in order | availability |
|---|---|---|---|
| functional | `functional.json` | 1. `penguin`: Penguin on images of Atlas's instruction words (driver `device-image`), for `merlin design isa-tests`; 2. `npu-model-functional`: npu_model's functional interpreter for functional assembly (`.fs`) | `penguin` has a driver; `npu-model-functional` is declaration only |
| cycle-approx | `cycle-approx.json` | Historical `npu-model` declaration. For native binaries, use Penguin with the image grader below. | Penguin qualified on checked native images |
| cycle-accurate | `cycle-accurate.json` | 1. `verilator-atlas`: the full SoC, bringup-chipyard `EE290SimConfig` (Shuttle core, Saturn vector unit, Atlas tile) from atlas-npu `main`; 2. `atlas-arc`: a circt-arc (arcilator) model of AtlasCore alone | `verilator-atlas` has a driver; `atlas-arc` is declaration only |
| fpga-sim | `fpga-sim.json` | `firesim-atlas-tl100`: Penguin26 and its bring-up host on a shared F2 image. `firesim-atlas`: historical untethered recipe | TL100 requires the image owner’s manager or a compatible manager with image load permissions |

`verilator-atlas` declares `"concurrency": 4, "cpus": 1` in its `run`: at most four of its runs at once on the host, across every Merlin process, each holding one slot of the host's CPU pool. The SoC is larger than Gemmini's, so the cap is lower (`docs/cpu-pool.md`).

## Native image timing with Penguin

The Atlas image compiler publishes raw `program.bin` and a typed DRAM ABI.
`merlin oot grade-images` feeds the image directly to the pinned
Penguin executable with the capture's original tensors. It checks the
whole guarded memory frame and uses the device timing only after an exact
result and halt. The checked mode enforces the compiler's issue spacing.
`--interlocked` selects a distinct model mode and needs its own comparison
baseline. See the [compiler pilot](../experiments/compiler/README.md) for
the model build and how to pin and grade a panel.

## cycle-accurate: the Verilator simulation

The RTL comes from two repositories. [atlas-npu](https://github.com/ucb-bar/atlas-npu) holds the Atlas tile, and its README says it is used only as a generator inside Chipyard. [bringup-chipyard](https://github.com/ucb-ee194-tapeout/bringup-chipyard) (`main`, `245f2a9`) holds the SoC configurations in `generators/chipyard/src/main/scala/config/AtlasConfigs.scala`. `EE290SimConfig` is the one atlas-npu's baremetal tests run on (`baremetal/Makefile`, `CONFIG ?= EE290SimConfig`). bringup-chipyard pins atlas-npu `0079c054`; the build checks out atlas-npu `main` (`eee27e2`) instead. `src/` and `chipyard/` are identical between the two, and the only commits in between change the baremetal assembler and bump npu-model.

Building it once, with the chipyard-1.14.0 conda environment (Verilator 5.022, firtool 1.75.0) and no change to that shared checkout:

```sh
git clone https://github.com/ucb-ee194-tapeout/bringup-chipyard.git atlas-chipyard && cd atlas-chipyard
git submodule update --init generators/{testchipip,rocket-chip,boom,rocket-chip-blocks,rocket-chip-inclusive-cache,icenet,constellation,bar-fetchers,shuttle,rerocc,hardfloat,diplomacy,tacit,atlas-npu} \
    tools/{cde,firrtl2,dsptools,rocket-dsp-utils,fixedpoint,DRAMSim2} sims/firesim
git submodule update --init --recursive generators/saturn
git -C generators/atlas-npu checkout main && git -C generators/atlas-npu submodule update --init dependencies/fpex dependencies/sp26-fp-units npu-model
PATH=$CHIPYARD/.conda-env/bin:$CHIPYARD/.conda-env/riscv-tools/bin:$PATH RISCV=$CHIPYARD/.conda-env/riscv-tools \
    make -C sims/verilator CONFIG=EE290SimConfig -j12
```


## FPGA simulation

The FireSim option in [fpga-sim.json](fpga-sim.json) requires a compatible manager, the declared hardware image, and permission to load it. The deployment scripts check the driver and platform pins and record the ELF identity and UART result. See `prepare_tl100.py --help` and `check_tl100_run.py --help` for their inputs.

## What a host sets

| variable | used by | points to |
|---|---|---|
| `MERLIN_EXT_ATLAS_CHIPYARD` | `verilator-atlas`, `firesim-atlas` (source check) | the bringup-chipyard checkout above |
| `MERLIN_ATLAS_VERILATOR` | `verilator-atlas` (optional) | the simulator binary itself, overriding the checkout's `sims/verilator/simulator-chipyard.harness-EE290SimConfig` |
| `MERLIN_EXT_PENGUIN` | `penguin` | a penguin-perfmodel checkout at the pinned commit, built with `cargo build --release --features rtl-numerics` |
| `MERLIN_EXT_NPU_MODEL` | `npu-model-functional`, `npu-model` | an npu_model checkout at the pinned commit |
| `MERLIN_EXT_ATLAS_ARC` | `atlas-arc` | the arc build directory (`mlc-overlay/runs/circt-arc/atlas/native_run/` holds the model) |

Each variable is looked up in the process environment first, then in `examples/designs/atlas/.env`, then in the repository's root `.env`. The design's `.env` is untracked and holds this host's paths for the variables below; `.env.example` beside it is the tracked template that lists each one with what it points to. Shared host tools (`MERLIN_EXT_CHIPYARD`, LLVM, Python environments, `MERLIN_EXT_SEARCH`) stay in the root `.env`. A tracked file cannot be committed once and then hold local edits: git shows it as modified from then on, and `skip-worktree` holds only in one clone and breaks on pull. That is why the bindings live in a template plus an ignored copy.

`merlin oot sims --setup --design examples/designs/atlas` fills that `.env` from what the host already has, so nothing is cloned or rebuilt twice. For each variable it reports `ok` (set, and the checkout is at the pinned commit or the file has the pinned sha256), `found` (an existing checkout or build under `$MERLIN_EXT_SEARCH` matches; it is written to the design's `.env`), `missing` (the clone command, or the build to run) or `conflict`. `--dry-run` only prints. `--clone DIR` clones what is missing into `DIR`, never inside `$MERLIN_EXT_READONLY`. `merlin oot sims` shows where each option's variables came from (`environment`, `design .env`, `root .env` or `unset`).

The `atlas-arc` model is a fresh elaboration (`5a0e200a`). It was built from atlas-npu `0079c054` (the same RTL as `main`), sp26-fp-units `9a0cc09c` and fpEX `ab0cf6f5` with Chisel 6.7.0, firtool 1.75 and CIRCT `267e183e0`. It is not the pinned gold AtlasCore dialect (`d0b4135a`). Record its results as "fresh elaboration 5a0e200a".

Both npu_model options pin upstream `main` at `b97b2f5`. atlas-npu `main` has npu_model at `337e9f2` as a submodule, so the model may be ahead of the RTL.

Run `merlin oot sims --check` to see each option and its pin state.
