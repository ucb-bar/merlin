# Variables for simulators

A design declares its simulators in `sims/`, and each declaration names the variables that say where a checkout or a build lives on your host. After this page you can bind those variables and adjust how simulators run.

## Bind the simulators of a design

Each bundled design lists its own variables, with a comment per variable, in a template: [gemmini](../../examples/designs/gemmini/.env.example), [atlas](../../examples/designs/atlas/.env.example), [mx_gemmini](../../examples/designs/mx_gemmini/.env.example). Copy it to **`.env`** in the same folder and fill it in, or let Merlin search:

```console
$ merlin oot sims --setup --dry-run --design examples/designs/gemmini
```

prints, for each variable, whether it is set and correct, found on this host, or missing. Without `--dry-run` the found paths go into the design's `.env`.

```console
$ merlin oot sims --design examples/designs/gemmini
design       fidelity        #  engine                 available  pin       chosen
gemmini      functional      0  spike                  no         absent
    spike: no spike: $MERLIN_EXT_CHIPYARD is not set (environment, gemmini/.env or root .env)
    from: MERLIN_EXT_CHIPYARD (unset), MERLIN_EXT_SPIKE_TIMING (unset)
```

Each row names the variables a simulator needs and what is wrong with them. The declarations pin a commit or a digest, so a path that holds another build is reported and never used silently. [Run one binary on several simulators](../10-run-programs/run-one-binary-on-several-simulators.md) shows the simulators at work.

## Variables shared by all designs

| Variable | Meaning |
| --- | --- |
| `MERLIN_EXT_<NAME>` | A checkout or a build of an external project. The declaration of a simulator says which name it reads and what the path must hold. |
| `MERLIN_EXT_CHIPYARD` | A Chipyard checkout: its Spike, its Verilator builds and its RISC-V compiler. |
| `MERLIN_EXT_SEARCH` | Colon-separated directories that `--setup` searches three levels deep. The checkouts and builds in the cache are always searched. |
| `MERLIN_EXT_READONLY` | Colon-separated directories that `--setup --clone DIR` never clones into. |
| `MERLIN_EXT_FIRESIM_RESULTS` | The storage prefix under which the FireSim launch command keeps its runs. |

## Adjust how simulators run

Export these; only the first is read from a `.env` file.

| Variable | Default | Meaning |
| --- | --- | --- |
| `MERLIN_GSIM_REQUIRE_RECEIPT` | off | `1` refuses a gsim emulator that has no `build_receipt.json` beside it. |
| `MERLIN_ALLOW_FPGA` | off | `1` lets a command outside a final grader tier use an FPGA simulator. |
| `MERLIN_FIRESIM_MAX_CYCLES` | the declaration's `run.max_cycles`, else 2,000,000,000 | Cycle limit of one FireSim run, at most 2^31 − 1. `none` removes the limit. |
| `MERLIN_DISPATCH_ENGINE_TIMEOUT` | `300` | Seconds one simulator run may take while a dispatch schedule is measured. |

```sh
MERLIN_ALLOW_FPGA=1 MERLIN_FIRESIM_MAX_CYCLES=none merlin oot run ...
```

runs a long program on the FPGA without a cycle limit; a run that stops advancing is still killed.

Next: [Variables for caches and parallel runs](variables-for-caches-and-parallel-runs.md)
