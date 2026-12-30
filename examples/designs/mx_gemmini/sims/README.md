# MX-Gemmini simulators

| Level | Simulator | State |
|---|---|---|
| Functional | `spike-mx`: Spike with the `libgemmini` extension | Runnable once built |
| Cycle approximate | `spike-mx-timed`: the same model with timing estimates | Runnable once built |
| Cycle accurate | `verilator-mx`: the RTL of `MxGemminiRocketConfig` | Declared without a build. Merlin lists it and never chooses it |

```sh
merlin oot sims --target mx_gemmini --check
```

The command lists the installed builds and compares them with their pins. A result on Spike does not qualify code for the RTL: read [where Spike differs from the RTL](where-spike-differs-from-the-rtl.md) before you trust one. The [Gemmini simulators page](../../gemmini/sims/README.md) explains how Merlin chooses a simulator and what a pin is.

## The pinned sources

All three simulators build from one Gemmini checkout: commit `6ef699ba` of [grammy117/gemmini](https://github.com/grammy117/gemmini), branch `mx-gem-patched`. This public fork is `master` `27e74cd9` of [ucb-bar/gemmini](https://github.com/ucb-bar/gemmini) plus two of its pull requests. PR 434 moves the `mxgen` submodule to `0fe52bc6`. PR 435 makes a configuration that a store reads take effect in program order.

Initialize three submodules: `mxgen` (`0fe52bc6`), `software/libgemmini` (`0b6b8300`) and `software/gemmini-rocc-tests` (`a8e1f335`). `--check` compares each with its pin.

The RTL configuration is `MxGemminiRocketConfig` in `chipyard/GemminiConfigs.scala`, which is `mxDefault` in `ConfigsMx.scala`: the 16-lane MX mesh with its codebook table and two vector units. `provenance/sources.json` names it as `hardware.config`. `MxNoVpuGemminiRocketConfig` is the same mesh without the vector units.

## Build the Spike extension

Clone `software/libgemmini` at the pinned commit with `software/gemmini-rocc-tests` beside it as `../gemmini-rocc-tests`. The model includes `mx/include/vpu_ref.h` from there. Set `RISCV` to the riscv-tools of Chipyard 1.14.0, put its conda `g++` on `PATH`, and run:

```sh
make libgemmini.so
```

Both Spike simulators pass `software/libgemmini/params/mx_d16_fp4_e3m2x2_e4m3_lut_vpu.yaml` to the model as `GEMMINI_PARAMS`. The file describes the hardware of the pinned configuration. Without it the model turns every format and feature on.

## Build the Verilator simulation

Copy the Chipyard 1.14.0 tree and replace `generators/gemmini` with the pinned checkout, `mxgen` initialized. No build file needs an edit. Then build with the default flags of Chipyard (firtool, MacroCompiler, Verilator 5.022):

```sh
make -C sims/verilator CONFIG=MxGemminiRocketConfig
```

`cycle-accurate.json` records the digest of the FIRRTL that the pinned sources elaborate to. After the build, delete the `unavailable` line of `verilator-mx` and run:

```sh
merlin oot sims --repin verilator-mx --design examples/designs/mx_gemmini
```

## Test programs

The MX tests live in `mx/` of gemmini-rocc-tests. `mx/mxtests.py` writes `include/gemmini_params.h` from the same parameter file and builds the tests, so one ELF runs on Spike and on the RTL. The test environment comes from the riscv-tests of Chipyard.

## What a host sets

| Variable | Points to |
|---|---|
| `MERLIN_EXT_CHIPYARD` | Chipyard 1.14.0: Spike and the RISC-V toolchain |
| `MERLIN_EXT_MX_GEMMINI` | The Gemmini checkout at the pinned commit, without local changes |
| `MERLIN_EXT_MX_GEMMINI_SPIKE` | A directory with `libgemmini.so` |
| `MERLIN_EXT_MX_GEMMINI_VERILATOR` | A directory with `simulator-chipyard.harness-MxGemminiRocketConfig`. Leave it empty until you build one |

Set them in the environment or in the design's `.env`, which you create from [.env.example](../.env.example). After a rebuild, `--repin` rewrites the digests and commits of that simulator.
