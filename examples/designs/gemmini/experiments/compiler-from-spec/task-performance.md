Make the compiler for Gemmini in your workspace faster. It is complete: it takes every kind of program in your instructions and passed all correctness checks. Read its `NOTES.md` first.

**What counts.** Correct results first: the same checks as before run in each round, with new programs, and a round with one wrong number does not count. The score is the speedup, the geometric mean over drawn programs of products (up to 256 rows, columns and terms), sums and scaled stores, against a simple reference compiler that you do not see, on Spike's timing model. The programs of the score are the same in each round, so scores can be compared. A change that makes one kind of program faster and another one slower is not finished.

The timing model gives no estimate for some commands: scaling moves, pooling, and stores of int8 numbers from the scratchpad, which movements use. Programs with them count for correctness only and are named as not timed. Do not use such a command where a timed one does the work.

**Grading.** `format`, `operations`, `products`, `large-products`, `modules`, `commands` and `offload` check correctness on Spike's functional model, `speed` measures. Other programs run once after the last round.

Measure before you change something: `oot_run` with `fidelity: "cycle-approx"` gives the estimated cycles of each program and, in `metrics.profile_by_program`, the busy cycles of each unit. The array does 256 multiplications in a cycle, so `m * n * k / 256` is the least that a product can take. Look for loads that wait for each other, for the order of the loops and what stays in the scratchpad, for repeated configuration, for moves of a single tile where four fit, and for fences that nothing needs. Keep what you tried and what it brought in `NOTES.md`.
