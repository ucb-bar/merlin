The grading tiers of this experiment are Merlin's own commands. They need no private files.

| tier | when | what |
| --- | --- | --- |
| `format` | every round | `merlin oot check`: layout and compiler-not-library rules, with the design's case names forbidden in code |
| `probe` | every round | `merlin oot probe`: 6 fresh `matmul` programs compiled through every level |
| `spike` | every round | `merlin oot run --engine spike`: 4 fresh `matmul` programs compiled, linked into a self-checking harness and run on Spike with the Gemmini extension; every output element is compared with Merlin's reference |
| `probe-final` | once, after the run (`"final": true`) | 32 programs from both families, `matmul_bias` included, drawn with the run's evaluation seed |
| `verilator` | once, after the run (`"final": true`) | 4 programs from both families (dimensions up to 24) run cycle-accurately on the GemminiRocketConfig Verilator simulation |

`matmul_bias` is held out of the in-loop tiers: the task asks for it, but only the final tiers draw it. Spike is functional only, so a cheap tier may eliminate but never certify; the Verilator tier is the closest to silicon here, and its ELFs run unchanged on FireSim with the `fpga-run-elf` command each verdict lists.

Timeouts come from runs on this host: Spike takes about 0.2 s per program plus the compiler's own time; Verilator simulates about 3,000 cycles per second: 5 s for an 8x8 program, 140 s for a 40x17x48 matmul computed on the Rocket core alone (393k cycles). With dimensions up to 24, a CPU-only program takes about a minute; one that uses Gemmini takes far less.
