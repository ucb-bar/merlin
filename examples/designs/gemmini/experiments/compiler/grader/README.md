The grading tiers of this experiment are Merlin's own commands. They need no private files.

| tier | when | what |
| --- | --- | --- |
| `format` | every round | `merlin oot check`: layout and compiler-not-library rules, with the design's case names forbidden in code |
| `probe` | every round | `merlin oot probe`: 6 fresh single and connected programs compiled through every level |
| `rtl` | every round | `merlin oot run --engine verilator`: 3 fresh single and connected programs (dimensions up to 16) compiled, linked into a self-checking harness and run on the GemminiRocketConfig Verilator simulation; every output element is compared with Merlin's reference |
| `public-phase` | every round | Compile and execute the complete small int8 frontend fixture (three contractions and the intervening host operations) and compare the full result to its captured golden. |
| `probe-final` | once, after the run (`"final": true`) | 32 programs from all three families, `matmul_bias` included, drawn with the run's evaluation seed |
| `verilator` | once, after the run (`"final": true`) | 4 programs from all three families (dimensions up to 24) run cycle-accurately on the GemminiRocketConfig Verilator simulation |
| `model` | once, after the run (`"final": true`) | `merlin oot qualify`: 3 integer contraction sites of a real model (`$MERLIN_QUALIFY_BUNDLE`), each at its own shape and on the operands the model feeds it, run on the Verilator simulation |
| `whole-phase` | once, after the run | `merlin oot qualify --whole-phase` compiles each entire prepared phase, executes its artifact and compares every result byte to the bundle on Verilator. |

The `model` tier needs a model2MLIR int8 bundle in `MERLIN_QUALIFY_BUNDLE` (an `m2m.bundle.v1` directory, for example a ResNet-50 or SmolVLA int8 capture); without one it is a grader error, not a failing compiler. `--max-macs 2097152` keeps RTL time bounded. Measured with the earlier EL2 compiler: on SmolVLA int8 it chooses 3 of 47 sites (1x32x960, 50x32x720 and 50x720x32 as M x K x N), all correct, 3.5 minutes in total; on ResNet-50 int8 only the final fully connected layer is that small (1x2048x1000, 1.2 million cycles, about 7 minutes), and it is correct. Simulation time follows the number of output elements the harness checks as much as the multiply-accumulates. The tier qualifies the model's contraction layer, not the whole model (see "Model qualification" in `docs/oot-repository-format.md`).

`matmul_bias` is held out of the in-loop tiers: the task asks for it, but only the final tiers draw it. The `rtl` and `verilator` tiers execute complete programs and compare both outputs of each connected case. The checks do not attribute each product to an executed Gemmini dispatch. Whole-model qualification additionally requires a full phase executable, independently checked final outputs and evidence of device placement.

This experiment does not use Spike. Gemmini's Spike model rejects code the RTL runs correctly: the compiler from an earlier EL2 run (graded on structure only) uses Gemmini's no-op address form (accumulator flags with every row bit set, `0xE0007FFF`), which the RTL ignores and the Spike model indexes, so it crashes. That compiler passed every RTL run tried (4x3x6 in 308 cycles, 18x73x9 in 1101) and failed every Spike run. A cheap tier may eliminate only when it agrees with the hardware; for Gemmini, small RTL runs (about 4 s each) are cheap enough to run every round. Spike remains the engine for targets it models faithfully, such as RVV (`--isa rv64gcv`).

Timeouts come from runs on this host: Verilator simulates about 3,000 cycles per second: 5 s for an 8x8 program, 140 s for a 40x17x48 matmul computed on the Rocket core alone (393k cycles). With dimensions up to 24, a CPU-only program takes about a minute; one that uses Gemmini takes far less.
