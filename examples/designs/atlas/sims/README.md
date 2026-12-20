# Atlas simulators

One file per fidelity level. Each file lists every simulator for that level in preference order (`merlin.oot.sims`; see `../../gemmini/sims/README.md` for how a level is chosen). Option names are unique across designs, so `--engine` names one simulator anywhere. An option with `"driver": null` is declared but not runnable: Merlin lists it with its pin state and never chooses it. An option with `unavailable` has a driver but no build yet (an FPGA image not built); it is listed with that reason and never chosen either.

| level | file | options, in order | reference configuration |
|---|---|---|---|
| functional | `functional.json` | `penguin-functional` runs Rust npu-model-rs with RTL arithmetic. `npu-model-functional` is the Python functional assembly interpreter (`.fs`) | Penguin runs raw instruction images with independent memory goldens. The Python interpreter still has no driver |
| cycle-approx | `cycle-approx.json` | `npu-model`: npu_model's tick-based performance model (`scripts/run.py --hardware_config DefaultHardwareConfig`) | declared, no driver yet; the checkout matches its pin |
| cycle-accurate | `cycle-accurate.json` | 1. `verilator-atlas`: the full SoC, bringup-chipyard `EE290SimConfig` (Shuttle core, Saturn vector unit, Atlas tile) from atlas-npu `main`; 2. `atlas-arc`: a circt-arc (arcilator) model of AtlasCore alone | `verilator-atlas` runs and matches its pin (chosen); `atlas-arc` declared, no driver yet |
| fpga-sim | `fpga-sim.json` | `firesim-atlas-tl100`: Penguin26 and its bring-up host on a shared F2 image. `firesim-atlas`: historical untethered recipe | TL100 requires the image owner’s manager or a compatible manager with image load permissions |

`verilator-atlas` declares `"concurrency": 4, "cpus": 1` in its `run`: at most four of its runs at once on the host, across every Merlin process, each holding one slot of the host's CPU pool. The SoC is larger than Gemmini's, so the cap is lower (`docs/cpu-pool.md`).

Build Penguin at the pinned revision with `cargo build --locked --release --features rtl-numerics`.
The driver checks a normal halt, the declared hardware, numerics and tile size, and every
byte in each requested memory dump against a precomputed golden. It refuses stale outputs and ELF images.
The binary digest identifies the tested Linux build. Run `merlin oot sims --target atlas --check` to verify it.

## cycle-accurate: the Verilator simulation

The RTL comes from two repositories. [atlas-npu](https://github.com/ucb-bar/atlas-npu) holds the Atlas tile, and its README says it is used only as a generator inside Chipyard. [bringup-chipyard](https://github.com/ucb-ee194-tapeout/bringup-chipyard) (`main`, `245f2a9`) holds the SoC configurations in `generators/chipyard/src/main/scala/config/AtlasConfigs.scala`. `EE290SimConfig` is the one atlas-npu's baremetal tests run on (`baremetal/Makefile`, `CONFIG ?= EE290SimConfig`). bringup-chipyard pins atlas-npu `0079c054`; the build checks out atlas-npu `main` (`eee27e2`) instead. `src/` and `chipyard/` are identical between the two, and the only commits in between change the baremetal assembler and bump npu-model.

Building it once, with the chipyard-1.14.0 conda environment (Verilator 5.022, firtool 1.75.0) and no change to that shared checkout:

```sh
git clone git@github.com:ucb-ee194-tapeout/bringup-chipyard.git atlas-chipyard && cd atlas-chipyard
git checkout --detach 245f2a9d203be685176cc01e26e28029c5593202
git submodule update --init generators/{testchipip,rocket-chip,boom,rocket-chip-blocks,rocket-chip-inclusive-cache,icenet,constellation,bar-fetchers,shuttle,rerocc,hardfloat,diplomacy,tacit,atlas-npu} \
    tools/{cde,firrtl2,dsptools,rocket-dsp-utils,fixedpoint,DRAMSim2} sims/firesim
git submodule update --init --recursive generators/saturn
git -C generators/atlas-npu checkout --detach eee27e2113e832ea9678500b1f33fb89fc29d569
git -C generators/atlas-npu submodule update --init dependencies/fpex dependencies/sp26-fp-units npu-model
PATH=$CHIPYARD/.conda-env/bin:$CHIPYARD/.conda-env/riscv-tools/bin:$PATH RISCV=$CHIPYARD/.conda-env/riscv-tools \
    make -C sims/verilator CONFIG=EE290SimConfig -j12      # about 21 minutes
```

For a fresh toolchain, Chipyard's `build-setup.sh riscv-tools` includes the toolchain extras. Elaboration uses Espresso and the simulator links against `libriscv` and `libfesvr`. The Merlin host harness also needs the pinned `toolchains/riscv-tools/riscv-tests` submodule and its `env`. Check the elaborated FIRRTL against `build.firrtl_sha256` in `cycle-accurate.json`, then use `merlin oot sims --target atlas --check` to verify the executable pin.

atlas-npu's baremetal tests build with `make -C generators/atlas-npu/baremetal <test>` (the npu-model `uv` environment assembles them; the matmul golden generators also need numpy, numba and torch through `PYTHON=`). On this host `alu_basic` passes in 39 s of wall time, and `perf_mm_mxu0_64x64x64` passes all 1024 DRAM checks in 90 s (65,972 `mcycle`, MXU0 87 % utilised).

## FireSim Penguin26 TL100

The F2 image `agfi-01801609946571cda` uses a 500 MHz guest chip with no DRAM port.
Its 32-bit serial TileLink connects to a 100 MHz bring-up host and a 16 GiB FASED
memory model. The F2 bitstream was built at 30 MHz. The guest-visible and
DMA-addressable ranges must be qualified separately before linking large programs.

Stage the shared archive locally from the Merlin checkout.

```sh
python3 examples/designs/atlas/sims/prepare_tl100.py ARCHIVE \
    --out out/experiments/atlas/tl100/platform \
    --manager-driver /absolute/manager/path/driver-bundle.tar.gz
```

The staging command verifies the archive manifest and pinned driver, PMU and
smoke payload hashes. Add the generated hwdb entry to the image owner's
us-east-1 FireSim manager at revision `da2a1cbc`. Put the driver and the smoke
workloads at the paths visible to that manager. The profile reserves the
`fpga-run-atlas-tl100` wrapper name for this route. The installed west-region
`fpga-run-elf` wrapper targets a different SoC and hardware configuration.

Launch one `f2.6xlarge` slot using the manager's approved wrapper. Keep the
run-farm teardown paired with the launch. Begin with the supplied `hello_world`,
fixed PMU check and pop-NaN diagnostic, followed by a compiled device workload.
Use CHIP ELFs with `PENGUIN26_EXIT_TOHOST=ON`. Save the hardware summary and
UART output for each workload. Confirm the run used this profile's AGFI and
that the guest reports the expected results. The 228-counter header at
`sw/pmu_check-src/tile_pmu_platform.h` belongs to this image. Set
`ATLAS_F2_PMU_PLATFORM` to the staged `platform.json` when packaging with
the Atlas deployment CLI. The standalone `atlascc` checkout wraps this CLI in
`tools/f2-pmu/build_payload.py`. See the
[compiler pipeline and replay evidence](../../../../docs/atlas-tl100.md).

Use `+max-cycles=2000000000 +fesvr-step-size=128` for smoke runs. The
pinned FireSim scheduler parses `max-cycles` through `atoi`. The bundled driver
also narrows that value to a signed 32-bit integer. A run that needs more
cycles requires the manager's bounded wall-clock watchdog without a cycle
plusarg, or a separately verified driver.

After the compiled workload exits, use the manager's observed ELF digest and
hardware summary to check the UART record against the exact kit.

```sh
python3 examples/designs/atlas/sims/check_tl100_run.py PLATFORM_DIR KIT_DIR UARTLOG HW_CFG_SUMMARY \
    --tested-elf-sha256 DIGEST
```

The check requires the image identity, successful guest completion, every
ordered PMU event, and the exact output hash. It emits a JSON receipt with both
guest cycles and FireSim timing.

## What a host sets

| variable | used by | points to |
|---|---|---|
| `MERLIN_EXT_ATLAS_CHIPYARD` | `verilator-atlas`, `firesim-atlas` (source check) | the bringup-chipyard checkout above |
| `MERLIN_ATLAS_VERILATOR` | `verilator-atlas` (optional) | the simulator binary itself, overriding the checkout's `sims/verilator/simulator-chipyard.harness-EE290SimConfig` |
| `MERLIN_EXT_NPU_MODEL` | `npu-model-functional`, `npu-model` | an npu_model checkout at the pinned commit |
| `MERLIN_EXT_PENGUIN` | `penguin-functional` | clean Penguin checkout at `2bfb6b41` |
| `MERLIN_PENGUIN_MODEL` | `penguin-functional` | pinned `npu-model-rs` binary built with `rtl-numerics` |
| `MERLIN_EXT_ATLAS_ARC` | `atlas-arc` | the arc build directory (`mlc-overlay/runs/circt-arc/atlas/native_run/` holds the model) |

Each variable is looked up in the process environment first, then in `examples/designs/atlas/.env`, then in the repository's root `.env`. The design's `.env` is untracked and holds this host's paths for the variables below; `.env.example` beside it is the tracked template that lists each one with what it points to. Shared host tools (`MERLIN_EXT_CHIPYARD`, LLVM, Python environments, `MERLIN_EXT_SEARCH`) stay in the root `.env`. A tracked file cannot be committed once and then hold local edits: git shows it as modified from then on, and `skip-worktree` holds only in one clone and breaks on pull. That is why the bindings live in a template plus an ignored copy.

`merlin oot sims --setup --design examples/designs/atlas` fills that `.env` from what the host already has, so nothing is cloned or rebuilt twice. For each variable it reports `ok` (set, and the checkout is at the pinned commit or the file has the pinned sha256), `found` (an existing checkout or build under `$MERLIN_EXT_SEARCH` matches; it is written to the design's `.env`), `missing` (the clone command, or the build to run) or `conflict`. `--dry-run` only prints. `--clone DIR` clones what is missing into `DIR`, never inside `$MERLIN_EXT_READONLY`. `merlin oot sims` shows where each option's variables came from (`environment`, `design .env`, `root .env` or `unset`).

The `atlas-arc` model is a fresh elaboration (`5a0e200a`). It was built from atlas-npu `0079c054` (the same RTL as `main`), sp26-fp-units `9a0cc09c` and fpEX `ab0cf6f5` with Chisel 6.7.0, firtool 1.75 and CIRCT `267e183e0`. It is not the pinned gold AtlasCore dialect (`d0b4135a`). Record its results as "fresh elaboration 5a0e200a".

Both npu_model options pin upstream `main` at `b97b2f5`. atlas-npu `main` has npu_model at `337e9f2` as a submodule, so the model may be ahead of the RTL.

Run `merlin oot sims --check` to see each option and its pin state.
