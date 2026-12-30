# Atlas simulators

One file per fidelity level. Each file lists every simulator for that level in preference order (`merlin.oot.sims`; see `../../gemmini/sims/README.md` for how a level is chosen). Option names are unique across designs, so `--engine` names one simulator anywhere. An option with `"driver": null` is declared but not runnable: Merlin lists it with its pin state and never chooses it. An option with `unavailable` has a driver but no build yet (an FPGA image not built); it is listed with that reason and never chosen either.

| level | file | options, in order | availability |
|---|---|---|---|
| functional | `functional.json` | `penguin-functional`: Penguin's result words on a raw image | declaration only |
| cycle-approx | `cycle-approx.json` | `penguin-perfmodel`: Penguin's timing on a raw image, through the image grader below | Penguin qualified on checked native images |
| cycle-accurate | `cycle-accurate.json` | 1. `verilator-atlas`: the full SoC, bringup-chipyard `EE290SimConfig` (Shuttle core, Saturn vector unit, Atlas tile) from atlas-npu `main`; 2. `atlas-arc`: a circt-arc (arcilator) model of AtlasCore alone | `verilator-atlas` has a driver; `atlas-arc` is declaration only |
| fpga-sim | `fpga-sim.json` | `firesim-atlas-tl100`: Penguin26 and its bring-up host on a shared F2 image. `firesim-atlas`: historical untethered recipe | TL100 requires the image owner’s manager or a compatible manager with image load permissions |

`verilator-atlas` declares `"concurrency": 4, "cpus": 1` in its `run`: at most four of its runs at once on the host, across every Merlin process, each holding one slot of the host's CPU pool. The SoC is larger than Gemmini's, so the cap is lower (`docs/cpu-pool.md`).

## Native image timing with Penguin

The Atlas image compiler publishes raw `program.bin` and a typed DRAM ABI.
`merlin oot grade-images` feeds the image directly to the pinned
Penguin executable with the capture's original tensors. It checks the
whole guarded memory frame and uses the device timing only after an exact
result and halt. Penguin checks some issue dependencies. Study panels
pin the RTL facts so Merlin can check register and DMA hazards as well.
`--interlocked` selects a distinct model mode and needs its own comparison
baseline. See the [compiler pilot](../../../experiments/pilots/compiler-smoke.yaml) and run its preview with --design atlas --expanded to inspect the runner and panel inputs.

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
| `MERLIN_EXT_PENGUIN_PERFMODEL` | `penguin-functional`, `penguin-perfmodel` | a penguin-perfmodel checkout at the pinned commit |
| `MERLIN_EXT_ATLAS_ARC` | `atlas-arc` | the arc build directory (`mlc-overlay/runs/circt-arc/atlas/native_run/` holds the model) |

Each variable is looked up in the process environment first, then in `examples/designs/atlas/.env`, then in the repository's root `.env`. The design's `.env` is untracked and holds this host's paths for the variables below; `.env.example` beside it is the tracked template that lists each one with what it points to. Shared host tools (`MERLIN_EXT_CHIPYARD`, LLVM, Python environments, `MERLIN_EXT_SEARCH`) stay in the root `.env`. A tracked file cannot be committed once and then hold local edits: git shows it as modified from then on, and `skip-worktree` holds only in one clone and breaks on pull. That is why the bindings live in a template plus an ignored copy.

`merlin oot sims --setup --design examples/designs/atlas` fills that `.env` from what the host already has, so nothing is cloned or rebuilt twice. For each variable it reports `ok` (set, and the checkout is at the pinned commit or the file has the pinned sha256), `found` (an existing checkout or build under `$MERLIN_EXT_SEARCH` matches; it is written to the design's `.env`), `missing` (the clone command, or the build to run) or `conflict`. `--dry-run` only prints. `--clone DIR` clones what is missing into `DIR`, never inside `$MERLIN_EXT_READONLY`. `merlin oot sims` shows where each option's variables came from (`environment`, `design .env`, `root .env` or `unset`).

The `atlas-arc` model is a fresh elaboration (`5a0e200a`). It was built from atlas-npu `0079c054` (the same RTL as `main`), sp26-fp-units `9a0cc09c` and fpEX `ab0cf6f5` with Chisel 6.7.0, firtool 1.75 and CIRCT `267e183e0`. It is not the pinned gold AtlasCore dialect (`d0b4135a`). Record its results as "fresh elaboration 5a0e200a".

Both Penguin options pin `6184baa`. The compiler pilot's `2bfb6b41` is 10 commits ahead of it and changes no `rtl-math` file.

Run `merlin oot sims --check` to see each option and its pin state.

## AtlasCore register and numerical checks

For the selected `atlas-npu` revision `0079c054`, build the standalone bench from
the same AtlasCore FIRRTL used for extraction. The source digest below is for
the reviewed elaboration. The test requires Verilator assertions. The example
used firtool 1.75.0 and Verilator 5.022.

```sh
echo "bbb97b390962601169460912b4f7ad70dc8fca8442c5624230a36e3fd2b43473  $ATLAS_FIR" | sha256sum -c -
bench="$PWD/examples/designs/atlas/sims/atlas_core.cc"
build=$(mktemp -d)
firtool "$ATLAS_FIR" --disable-annotation-unknown --split-verilog -o "$build"
(cd "$build" && verilator --cc --exe --build --assert -Wno-fatal --top-module AtlasCore \
    -j 3 -f filelist.f "$bench" -o "$build/atlas-core")
export MERLIN_ATLAS_CORE="$build/atlas-core"
export MERLIN_ATLAS_CORE_SHA256=$(sha256sum "$MERLIN_ATLAS_CORE" | cut -d' ' -f1)
# Optional for the standalone bench. Replay the same images with the grader's issue checks.
export MERLIN_ATLAS_FACTS="$MERLIN_RTL_FACTS"
(ulimit -c 0 && python -m pytest -q tests/integration/designs/atlas/test_rtl_issue.py)
```

The bench checks the complete guarded frame, including the signed BF16
matrix readout and the vector output. It times device execution from
start through halt and DMA drain. Its TileLink responder accepts requests
four cycles out of seven and replies in order after at least three to six
cycles. This is one memory scenario. Instruction upload and the host CPU
are outside that timer.

### Software issue rules

A BF16 matrix readout writes a pair of matrix registers. A vector operation
can read that pair and write a new pair, which either matrix engine can
read as its BF16 accumulator seed. For example, the sequence
`VMATPOP_BF16 → VRELU → VMATPUSH_ABF16 → VMATMUL_ACC` uses both directions
of the declared route. A handoff requires a reaching write to the actual
registers. Issue distances and resource conflicts still apply.

`ScalarCore.scala:13–27,223–248,282–317` requires software to avoid hazards.
A distance counts **issue to issue**. A scalar instruction occupies one
cycle, `DELAY n` adds n more, and a channel wait can take additional cycles
depending on outstanding DMA. A DMA wait on one channel establishes no
completion on another. Scalar halt alone promises no DMA drain.

| Producer and consumer on the selected 32-row build | Minimum issue distance | RTL basis |
|---|---:|---|
| Weight push to product on the same slot | 1 on MXU0, 32 on MXU1 | SystolicArraySequencer streams rows. InnerProductTreesSequencer excludes an active fill. |
| Product to BF16 pop of the same accumulator | 64 on MXU0, 4 on MXU1 | The sequencers check the first row of writeback. Later rows stream behind it. |
| BF16 pop to a reader of either output register | 33 | Each sequencer writes a pair for 32 rows. AtlasCore.scala:238–261 joins the busy masks. |
| ReLU, add, subtract or multiply to store of either output register | 66 | VectorFSM.scala:200–218,442–481 retains the pair through the final write of 64 beats. |
| VLOAD to a reader or another VLOAD, VSTORE to another VSTORE | 35 | LSU.scala:193–203,322–325 includes the response stages. |
| SELD to a pack reading the same scale | 4 | ScalarCore.scala:456–474 and ScalingFactorRegFile.scala. An early pack can silently use the old scale. |

The MXU pairs can wrap from bank 63 to 0. VPU pairs must be even-aligned.
`SELI` and `SELD` write the 32 scale slots. The names at 0x860–0x87f in
`ScalarISA.scala` have no corresponding scale decode in `CSRFile.scala`.

The distances are necessary for these dependencies, and other resources
can delay issue further. A measured elapsed time from Penguin or Verilator
is specific to the implementation and memory model. In particular, Penguin
6184baa9 accepted several one-cycle-early MREG reads that failed RTL
assertions. Use the RTL controls when qualifying a schedule.

For panels prepared with `merlin design study-panel --image-runner`, set
`MERLIN_RTL_FACTS` to the directory containing the same `facts.json`.
The image grader lifts the executed path up to 100,000 instructions and checks
the declared register holds and setting dependencies before timing. It credits
explicit delays and scalar instructions, and assumes no extra memory stalls.
It requires completion before conflicting VMEM accesses, reuse of a channel or
cyclic command slot, and halt. Waiting on an idle channel is legal. These
checks cover the declared operands. Resource contention, unlisted operations
and the duration of transfers still need a simulator.
