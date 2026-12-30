# Atlas simulators

One file declares each fidelity level and lists its simulators in order of preference. The [Gemmini simulators page](../../gemmini/sims/README.md) explains how Merlin chooses one and what a pin is.

| Level | File | Simulator | State |
|---|---|---|---|
| Functional | `functional.json` | `penguin-functional`: the result words of Penguin on a raw image | Declared without a driver |
| Cycle approximate | `cycle-approx.json` | `penguin-perfmodel`: the timing of Penguin on a raw image | Declared without a driver |
| Cycle accurate | `cycle-accurate.json` | `verilator-atlas`: the whole SoC, a Shuttle core with the Saturn vector unit and the Atlas tile | Runnable once built |
| | | `atlas-arc`: an arcilator model of the Atlas core alone | Declared without a driver |
| FPGA simulation | `fpga-sim.json` | `firesim-atlas-tl100`: the Penguin26 configuration and its bring-up host on FireSim | Runnable with access to its image |
| | | `firesim-atlas`: the `EE290SimConfigFast` SoC on FireSim | No image built, never chosen |

Merlin lists a simulator without a driver, shows whether its pin matches, and never chooses it. `--engine NAME` selects one simulator by name.

`verilator-atlas` declares `"concurrency": 4, "cpus": 1`: at most four runs at once on a host, each holding [one CPU slot](../../../../docs/12-output-directories-and-cache/cpu-slots-shared-between-runs.md).

## Build Penguin

Penguin is [penguin-perfmodel](https://github.com/ucb-ee194-tapeout/penguin-perfmodel), the performance model of Atlas. Check out the commit that `functional.json` pins, set `NPU_CONFIG=atlas` and build with the arithmetic of the RTL:

```sh
NPU_CONFIG=atlas cargo build --release --features rtl-numerics
```

Set `MERLIN_EXT_PENGUIN_PERFMODEL` to the checkout. A compiler for Atlas writes a raw `program.bin` and a typed DRAM layout. `merlin oot grade-images` feeds that image to Penguin with the original tensors of the capture. It checks the whole guarded memory frame and uses the timing only after an exact result and a halt. The checked mode enforces the issue spacing of the compiler. `--interlocked` selects another timing mode of the model, which needs a baseline of its own.

To see the runner and the inputs of a study, preview the [smoke pilot](../../../experiments/pilots/compiler-smoke.yaml):

```sh
merlin agent describe examples/experiments/pilots/compiler-smoke.yaml --design atlas --expanded
```

The result tables under `provenance/tables/` were read from a later Penguin revision, which `provenance/sources.json` records. Both revisions have the same `rtl-math` files.

## The arcilator model

`atlas-arc` has no driver and Merlin ships no build script for it. The declaration records the sources and tool versions of one model: atlas-npu, sp26-fp-units and fpEX at the pinned commits, Chisel 6.7.0, firtool 1.75 and CIRCT `267e183e0`. If you build one, set `MERLIN_EXT_ATLAS_ARC` to a directory that holds `mlc-overlay/runs/circt-arc/atlas/native_run/libatlas_model.so` and `AtlasCore_model.h` beside it.

## FPGA simulation

`firesim-atlas-tl100` needs three things that Merlin does not distribute: a FireSim manager, the FPGA image the declaration describes, and permission to load that image. The image ids and the launch command belong to an AWS account, so [fpga-sim.json](fpga-sim.json) names variables instead of values.

Two scripts beside this page prepare and check a run. `prepare_tl100.py` verifies the image archive and stages the pinned driver. `check_tl100_run.py` verifies the platform, the completion and the output hashes of a run. Both print their arguments with `--help`.

## More pages

- [Build the Verilator simulation](build-the-verilator-simulation.md): the pinned sources, the build commands and the check
- [Variables a host sets](variables-a-host-sets.md): where Merlin finds each build
