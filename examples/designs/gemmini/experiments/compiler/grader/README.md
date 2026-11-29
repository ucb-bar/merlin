The grading tiers of this experiment are Merlin's own commands. They need no private files.

| tier | when | what |
| --- | --- | --- |
| `format` | every round | `merlin oot check`: layout and compiler-not-library rules, with the design's case names forbidden in code |
| `probe` | every round | `merlin oot probe`: 6 fresh `matmul` programs compiled through every level |
| `rtl` | every round | `merlin oot run --engine verilator`: 3 fresh `matmul` programs (dimensions up to 16) compiled, linked into a self-checking harness and run on the GemminiRocketConfig Verilator simulation; every output element is compared with Merlin's reference |
| `probe-final` | once, after the run (`"final": true`) | 32 programs from both families, `matmul_bias` included, drawn with the run's evaluation seed |
| `verilator` | once, after the run (`"final": true`) | 4 programs from both families (dimensions up to 24) run cycle-accurately on the GemminiRocketConfig Verilator simulation |
| `model` | once, after the run (`"final": true`) | `merlin oot qualify`: 3 integer contraction sites of a real model (`$MERLIN_QUALIFY_BUNDLE`), each at its own shape and on the operands the model feeds it, run on the Verilator simulation |

The `model` tier needs a model2MLIR int8 bundle in `MERLIN_QUALIFY_BUNDLE` (an `m2m.bundle.v1` directory, for example a ResNet-50 or SmolVLA int8 capture); without one it is a grader error, not a failing compiler. `--max-macs 2097152` keeps RTL time bounded. Measured with the earlier EL2 compiler: on SmolVLA int8 it chooses 3 of 47 sites (1x32x960, 50x32x720 and 50x720x32 as M x K x N), all correct, 3.5 minutes in total; on ResNet-50 int8 only the final fully connected layer is that small (1x2048x1000, 1.2 million cycles, about 7 minutes), and it is correct. Simulation time follows the number of output elements the harness checks as much as the multiply-accumulates. The tier qualifies the model's contraction layer, not the whole model (see "Model qualification" in `docs/oot-repository-format.md`).

`matmul_bias` is held out of the in-loop tiers: the task asks for it, but only the final tiers draw it. Every tier executes on the RTL, whose ELFs run unchanged on FireSim with the `fpga-run-elf` command each verdict lists.

This experiment does not use Spike. Gemmini's Spike model rejects code the RTL runs correctly: the compiler from an earlier EL2 run (graded on structure only) uses Gemmini's no-op address form (accumulator flags with every row bit set, `0xE0007FFF`), which the RTL ignores and the Spike model indexes, so it crashes. That compiler passed every RTL run tried (4x3x6 in 308 cycles, 18x73x9 in 1101) and failed every Spike run. A cheap tier may eliminate only when it agrees with the hardware; for Gemmini, small RTL runs (about 4 s each) are cheap enough to run every round. Spike remains the engine for targets it models faithfully, such as RVV (`--isa rv64gcv`).

There is no `spike-timing` tier either, although Annotated Spike answers in under a second with approximate cycles. As a gate it would judge correctness with the same Gemmini Spike model, so it would eliminate the compilers above that the RTL accepts; as a source of cycles it adds nothing to a ladder whose `rtl` tier already measures exact cycles on every round's programs, and in-loop tiers gate on correctness only. Its cycles are for the author: `oot_run` takes `engine: "spike-timing"` for quick comparisons between variants mid-turn (median error 28% against this RTL; see "Approximate cycles" in `docs/oot-repository-format.md`).

Timeouts come from runs on this host: Verilator simulates about 3,000 cycles per second: 5 s for an 8x8 program, 140 s for a 40x17x48 matmul computed on the Rocket core alone (393k cycles). With dimensions up to 24, a CPU-only program takes about a minute; one that uses Gemmini takes far less.
