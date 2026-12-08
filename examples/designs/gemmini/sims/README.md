# Gemmini simulators

The [runtime and execution notebook](../../../tutorials/10-runtime-and-execution.ipynb) surveys the host's configured platforms and runs one self-checking Gemmini ELF on the local engines.

One file per fidelity level. Each file lists every simulator that level has, in preference order (`merlin.oot.sims`):

| level | file | options, in order | status on this host |
|---|---|---|---|
| functional | `functional.json` | `spike` | runs, matches its pin; chipyard's Spike with the Annotated Spike install's `libgemmini.so`, which decodes local addresses as the RTL does |
| cycle-approx | `cycle-approx.json` | `spike-timing` (Annotated Spike) | runs, matches its pin; estimates, calibrated against gsim: median 2.7-7%, p95 8.6-16.8% error on held-out lineages; no estimate for loop FSMs, output-stationary code, the cold-write epoch and typed masked writes |
| cycle-accurate | `cycle-accurate.json` | `gsim`, then `verilator` | both run and match their pins; identical cycles for the same ELF (both use `mm_magic` memory); gsim first because it is about 12% faster |
| fpga-sim | `fpga-sim.json` | `firesim` | final grader tiers only (`MERLIN_FINAL=1`, or `MERLIN_ALLOW_FPGA=1` by hand) |

A tier or command asks for a level, as in `merlin oot run --fidelity cycle-accurate`. The first option that is installed here and matches its pin runs. If an option is missing, or it differs from its pin and the run is not `--unpinned`, the next option runs. If no option is usable, that is a grader error, and the error lists why each option was skipped. The selection never falls back to another level. Only availability and the pin, both checked before any work, decide which option runs. Once an option has started, a failure such as a busy FPGA is the result of the run, not a reason to try the next option. Use `--engine NAME` to run one specific option with no fallback. Each verdict records which option ran (`metrics.engine`) and the level (`metrics.fidelity`). It also records `metrics.engine_choice`: `preferred` names the level's first option, `rank` is the position of the option that ran, and `skipped` lists each option passed over with its reason. `metrics.engine_build` records the option's pin state.

Each option names its generic `driver` in Merlin (`src/merlin/oot/engines/drivers`). The file also records its `sources` (repository and commit), its `build` facts, and its `binaries` by role, with each file's sha256. The `run` options hold what is specific to Gemmini: plusargs, Spike's extension name, the memory map and the window the timing model measures. The RTL options also declare how many of their runs the host takes at once (`run.concurrency`: 16 for gsim, 8 for Verilator, across every Merlin process) and how many CPU slots each holds (`run.cpus`: 1, both are single-threaded builds); see `docs/cpu-pool.md`. `remote` holds the identifiers FireSim must report. Together these form the pin.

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

Each variable is looked up in the process environment first, then in `examples/designs/gemmini/.env`, then in the repository's root `.env`. The design's `.env` is untracked and holds this host's paths for the variables below; `.env.example` beside it is the tracked template that lists each one with what it points to. Shared host tools (`MERLIN_EXT_CHIPYARD`, LLVM, Python environments, `MERLIN_EXT_SEARCH`) stay in the root `.env`. A tracked file cannot be committed once and then hold local edits: git shows it as modified from then on, and `skip-worktree` holds only in one clone and breaks on pull. That is why the bindings live in a template plus an ignored copy.

`merlin oot sims --setup --design examples/designs/gemmini` fills that `.env` from what the host already has, so nothing is cloned or rebuilt twice. For each variable it reports `ok` (set, and the checkout is at the pinned commit or the file has the pinned sha256), `found` (an existing checkout or build under `$MERLIN_EXT_SEARCH` matches; it is written to the design's `.env`), `missing` (the clone command, or the build to run) or `conflict`. `--dry-run` only prints. `--clone DIR` clones what is missing into `DIR`, never inside `$MERLIN_EXT_READONLY`. `merlin oot sims` shows where each option's variables came from (`environment`, `design .env`, `root .env` or `unset`).

## Checking and repinning

```sh
merlin oot sims --target gemmini          # every level: options in order, available, pin, and which one would run
merlin oot sims --target gemmini --check  # exit 1 when an installed option differs from its pin
merlin oot sims --repin gsim              # maintainers, after a rebuild: rewrite gsim's entry from this host and print the diff
```

`--repin` reads the binary digests, the source commits and any build settings the engine reports. It refuses a source checkout with uncommitted changes. Commit the changed file with the reason for the rebuild.

## The Gemmini Spike model and the RTL

Both Spike levels load the same `libgemmini.so`, which spike-timing vendors from ucb-bar/libgemmini `ea8f7ed7` with one change: it decodes Gemmini local addresses as the RTL's `LocalAddr` does. Rows come only from the address's data field, and an address is the no-op only when its accumulator, accumulate, read-full and garbage bits and every data bit are set, so forms such as `0xE0007FFF` that the RTL ignores are no longer indexed. Chipyard's own `libgemmini.so` decoded them differently and crashed on code the RTL runs; that is fixed. The timing provider decodes addresses with the same rules. On 255 distinct address-form ELFs (no-op forms, accumulator aliases, scratchpad garbage bits) every program passes on chipyard's Spike and on the install's Spike with this library, with output identical to the previous install's, and the EL2 compiler that the old library crashed on passes at both levels.

What still holds: Spike executes each Gemmini command at once, so it cannot see a race between the accelerator and the host. A compiler that returns before its final fence passes on Spike and can fail on the RTL. That is why the compiler experiment gates `rtl-checks` on `fence_before_return`.

## Calibration of the cycle-approx model

The `model.json` pinned in `cycle-approx.json` is the phase1-public v92 profile with four mechanisms added by spike-timing's `make_model.py`: caches start cold (gsim loads the program with `+loadmem`), DRAM serves separate 8-byte read and write channels, Rocket's multiplier finishes early on small operands, and byte and halfword loads take Rocket's slow bypass. One number was fitted: the DRAM request latency, 10 cycles. Against gsim on 789 programs from 5 graded sets (CPU-only, primitive weight-stationary, resident and refbackend lineages), on lineages held out of the fit (7 train/held-out splits), the median error is 2.7-7%, the p95 8.6-16.8%, and at least 97% of program pairs are ordered as gsim orders them. Over all 789 programs the median is 3.5% and the p95 13.0% (it was 18.9% and 35.8% before calibration). The install keeps `make_model.py` and `model-info.json` beside the model.
