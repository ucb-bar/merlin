# Variables a host sets

The declarations in this folder say which builds are correct. The `.env` files, which are untracked and specific to each host, say where those builds are.

| variable | used by | points to |
|---|---|---|
| `MERLIN_EXT_CHIPYARD` | `spike`, `verilator`, and the toolchain | the chipyard 1.14.0 checkout (Spike in `.conda-env/riscv-tools`, the Verilator simulator in `sims/verilator`) |
| `MERLIN_GEMMINI_VERILATOR` | `verilator` (optional) | a Verilator simulator binary, used instead of chipyard's |
| `MERLIN_EXT_SPIKE_TIMING` | `spike-timing`, and `spike`'s `libgemmini.so` | the install that `examples/gemmini/build.py` of the timing fork of Spike writes: `spike`, `libtiming_provider.so`, `model.json` (the calibrated model) and `libgemmini.so` |
| `MERLIN_GEMMINI_GSIM` or `MERLIN_GSIM_EMU_GEMMINI` | `gsim` | the gsim emulator binary, with its `build_receipt.json` beside it |
| `MERLIN_EXT_GSIM` | `gsim` | the gsim checkout (its commit is checked) |
| `MERLIN_EXT_FIRESIM_RESULTS` | `firesim` | the S3 prefix the launch command stores runs under, `s3://<bucket>/firesim-runs/` |
| `MERLIN_EXT_GEMMINI_AGFI` | `firesim` | the AGFI id (`agfi-...`) of the FireSim image built for the pinned hardware config; a run must report it |
| a launch command on `PATH`, plus AWS credentials | `firesim` | a command you supply that runs ELFs on your FireSim image. Merlin ships none. The [driver](../../../../src/merlin/oot/engines/drivers/firesim.py) gives the name it looks for, the arguments and the output it expects |

Set these in the environment or in a local copy of [the template](../.env.example). The bucket and the image id belong to one AWS account, so [fpga-sim.json](fpga-sim.json) names their variables instead of values; `firesim` stops with an error naming the variable when one is unset. Use `merlin oot sims --setup --design examples/designs/gemmini --dry-run` to preview bindings from existing checkouts.
