# Gemmini simulators

One file per fidelity level. Each file lists every simulator that level has, in preference order (`merlin.oot.sims.v1`):

| level | file | options, in order | status on this host |
|---|---|---|---|
| functional | `functional.json` | `spike` | runs, matches its pin |
| cycle-approx | `cycle-approx.json` | `spike-timing` (Annotated Spike) | runs, matches its pin; estimates only, not qualified (median 28%, p95 42% error against the RTL) |
| cycle-accurate | `cycle-accurate.json` | `verilator`, then `gsim` | both run and match their pins; identical cycles for the same ELF (both use `mm_magic` memory) |
| fpga-sim | `fpga-sim.json` | `firesim` | final grader tiers only (`MERLIN_FINAL=1`, or `MERLIN_ALLOW_FPGA=1` by hand) |

A tier or command asks for a level, as in `merlin oot run --fidelity cycle-accurate`. The first option that is installed here and matches its pin runs. If an option is missing, or it differs from its pin and the run is not `--unpinned`, the next option runs. If no option is usable, that is a grader error, and the error lists why each option was skipped. The selection never falls back to another level. Only availability and the pin, both checked before any work, decide which option runs. Once an option has started, a failure such as a busy FPGA is the result of the run, not a reason to try the next option. Use `--engine NAME` to run one specific option with no fallback. Each verdict records which option ran (`metrics.engine`) and the level (`metrics.fidelity`). It also records `metrics.engine_choice`: `preferred` names the level's first option, `rank` is the position of the option that ran, and `skipped` lists each option passed over with its reason. `metrics.engine_build` records the option's pin state.

Each option names its generic `driver` in Merlin (`src/merlin/oot/engines/drivers`). The file also records its `sources` (repository and commit), its `build` facts, and its `binaries` by role, with each file's sha256. The `run` options hold what is specific to Gemmini: plusargs, Spike's extension name, the memory map and the window the timing model measures. `remote` holds the identifiers FireSim must report. Together these form the pin.

## What a host sets

These files say which builds are correct. `.env`, which is untracked and specific to each host, says where those builds are:

| variable | used by | points to |
|---|---|---|
| `MERLIN_EXT_CHIPYARD` | `spike`, `verilator`, and the toolchain | the chipyard 1.14.0 checkout (Spike and `libgemmini.so` in `.conda-env/riscv-tools`, the Verilator simulator in `sims/verilator`) |
| `MERLIN_GEMMINI_VERILATOR` | `verilator` (optional) | a Verilator simulator binary, used instead of chipyard's |
| `MERLIN_EXT_SPIKE_TIMING` | `spike-timing` | a directory with `spike`, `libtiming_provider.so`, `model.json` and `libgemmini.so` |
| `MERLIN_GEMMINI_GSIM` or `MERLIN_GSIM_EMU_GEMMINI` | `gsim` | the gsim emulator binary, with its `build_receipt.json` beside it |
| `MERLIN_EXT_GSIM` | `gsim` | the gsim checkout (its commit is checked) |
| `fpga-run-elf` on `PATH`, plus AWS credentials | `firesim` | the host's FireSim wrapper |

## Checking and repinning

```sh
merlin oot sims --target gemmini          # every level: options in order, available, pin, and which one would run
merlin oot sims --target gemmini --check  # exit 1 when an installed option differs from its pin
merlin oot sims --repin gsim              # maintainers, after a rebuild: rewrite gsim's entry from this host and print the diff
```

`--repin` reads the binary digests, the source commits and any build settings the engine reports. It refuses a source checkout with uncommitted changes. Commit the changed file with the reason for the rebuild.
