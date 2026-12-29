# Gemmini simulators

The [runtime and execution notebook](../../../tutorials/10-runtime-and-execution.ipynb) surveys the host's configured platforms and runs one self-checking Gemmini ELF on the local engines.

| Fidelity | Options in preference order | Evidence |
| --- | --- | --- |
| Functional | `spike` | Instruction semantics |
| Cycle approximate | `spike-timing` | Estimated cycles from a timing model |
| Cycle accurate | `gsim`, `verilator` | Execution on elaborated RTL |
| FPGA simulation | `firesim` | Execution on the declared FPGA platform |

Merlin checks availability and build pins before selecting an engine. Use `--engine NAME` to request one engine. The verdict records the actual engine and build. Spike executes Gemmini commands synchronously, so use RTL or command-trace checks for ordering and fence behavior.

## What a host sets

These files say which builds are correct. The `.env` files, which are untracked and specific to each host, say where those builds are:

| variable | used by | points to |
|---|---|---|
| `MERLIN_EXT_CHIPYARD` | `spike`, `verilator`, and the toolchain | the chipyard 1.14.0 checkout (Spike in `.conda-env/riscv-tools`, the Verilator simulator in `sims/verilator`) |
| `MERLIN_GEMMINI_VERILATOR` | `verilator` (optional) | a Verilator simulator binary, used instead of chipyard's |
| `MERLIN_EXT_SPIKE_TIMING` | `spike-timing`, and `spike`'s `libgemmini.so` | the Annotated Spike install that spike-timing's `examples/gemmini/build.py` writes: `spike`, `libtiming_provider.so`, `model.json` (the calibrated model) and `libgemmini.so` |
| `MERLIN_GEMMINI_GSIM` or `MERLIN_GSIM_EMU_GEMMINI` | `gsim` | the gsim emulator binary, with its `build_receipt.json` beside it |
| `MERLIN_EXT_GSIM` | `gsim` | the gsim checkout (its commit is checked) |
| `fpga-run-elf` on `PATH`, plus AWS credentials | `firesim` | the host's FireSim wrapper |

Apply [`libgemmini-rounding.patch`](libgemmini-rounding.patch) in spike-timing's `examples/gemmini` before you run `build.py`. Without it, Spike rounds a scaled result just below a whole number up to the next one, for example 109 times 1/109 to 2, and calls a correct compiler wrong. The RTL returns 1. The digests in `functional.json` and `cycle-approx.json` are of builds without the patch, so repin after the build or pass `--unpinned`.

Set paths in the environment or in a local copy of [the template](../.env.example). Use `merlin oot sims --setup --design examples/designs/gemmini --dry-run` to preview bindings from existing checkouts.

## Checking and repinning

```sh
merlin oot sims --target gemmini          # every level: options in order, available, pin, and which one would run
merlin oot sims --target gemmini --check  # exit 1 when an installed option differs from its pin
merlin oot sims --repin gsim              # maintainers, after a rebuild: rewrite gsim's entry from this host and print the diff
```

`--repin` reads the binary digests, the source commits and any build settings the engine reports. It refuses a source checkout with uncommitted changes. Commit the changed file with the reason for the rebuild.

## Code placement noise

`run.placement_cycles` is how far the cycle count of identical code moves when only its address changes. It was
measured on 12 random products (`max_dim` 32) from the Gemmini test compiler, each linked at 8 offsets within a
64-byte line: 25 to 56 cycles between the best and worst offset on gsim, 28 to 65 on `spike-timing`. The Verilator
build shares gsim's RTL and memory model, so it uses gsim's value. `oot_compare` treats a smaller difference as none.
