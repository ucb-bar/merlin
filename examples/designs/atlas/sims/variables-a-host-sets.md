# Variables a host sets

The declarations say which builds are correct. These variables say where the builds are on one host.

| Variable | Used by | Points to |
|---|---|---|
| `MERLIN_EXT_ATLAS_CHIPYARD` | `verilator-atlas`, `firesim-atlas` | The bringup-chipyard checkout of [build the Verilator simulation](build-the-verilator-simulation.md) |
| `MERLIN_ATLAS_VERILATOR` | `verilator-atlas`, optional | A simulator binary to use instead of `sims/verilator/simulator-chipyard.harness-EE290SimConfig` in that checkout |
| `MERLIN_EXT_PENGUIN_PERFMODEL` | `penguin-functional`, `penguin-perfmodel` | A penguin-perfmodel checkout at the pinned commit |
| `MERLIN_EXT_ATLAS_TL100_AGFI`, `MERLIN_EXT_ATLAS_TL100_AFI` | `firesim-atlas-tl100`, `prepare_tl100.py` | The image ids (`agfi-...`, `afi-...`) of the FireSim image |
| `MERLIN_EXT_ATLAS_TL100_WRAPPER` | `firesim-atlas-tl100` | The name on `PATH` of the command that launches that image |
| `MERLIN_EXT_FIRESIM_RESULTS` | `firesim-atlas` | The S3 prefix the launch command stores runs under, `s3://<bucket>/firesim-runs/` |
| `MERLIN_EXT_ATLAS_ARC` | `atlas-arc` | The directory of an arcilator build |

Merlin looks a variable up in the process environment, then in `examples/designs/atlas/.env`, then in the `.env` at the repository root. The design's `.env` is untracked. Copy [.env.example](../.env.example) to create it. Tools shared by all designs, such as `MERLIN_EXT_CHIPYARD`, stay in the root `.env`.

`merlin oot sims --setup --design examples/designs/atlas` fills that file from checkouts and builds the host already has under `$MERLIN_EXT_SEARCH`. For each variable it prints one of four states:

| State | Meaning |
|---|---|
| `ok` | Set, and the checkout is at the pinned commit or the file has the pinned digest |
| `found` | A matching checkout or build exists. Its path is written to the design's `.env` |
| `missing` | Nothing matches. The line gives the clone command or the build to run |
| `conflict` | Two declarations need the variable at different commits |

`merlin oot sims` shows where each variable of a simulator came from: `environment`, `design .env`, `root .env` or `unset`. `--dry-run` only prints. `--clone DIR` clones what is missing into `DIR`, never inside `$MERLIN_EXT_READONLY`.
