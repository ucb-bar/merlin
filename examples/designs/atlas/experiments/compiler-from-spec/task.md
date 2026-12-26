Write the compiler for the Atlas accelerator in your workspace, in the `merlin.oot` repository layout: from placed MLIR (`merlin.placed`) to Atlas device images. It has to be right for every program of the described form, not only for the examples. The stage at the end of this brief says what counts now: correct programs first, then their cycles.

**What to read**

- `$IMAGE`: what an image is, how it receives its inputs and outputs, which programs come and how to run them.
- `$DESIGN`: the machine. `isa_operations.py` lists the operations, with the instruction that performs each, its sizes and where a register pair holds the numbers. `isa.py` is the instruction set with the scalar core, `isa_encoding.py` the fields and their bounds, `sw.py` the memories, `nums.py` the formats, the arithmetic of the matrix units and the tolerances.
- `$EXAMPLES/modules/panel.json`: example programs for the tool `oot_images`, modules captured from PyTorch and lowered to the calls that your compiler gets.
- `$EXAMPLES/penguin/npu-model-rs`: the simulator.

**Who does what.** Merlin decides which operations run on the device and hands over each one whole, on tensors of any size. Everything else is the work of the compiler: the cut into tiles and their order, loops, matrix registers, weight slots, accumulators, VMEM, DMA channels, and every wait.

**Easy to miss**

- The core has no interlocks, and the design states no latencies. Measure them on Penguin, also with other units at work, and keep them in one table that the scheduler reads. A wait that is one cycle too short can pass one program and fail the next.
- The state of the machine persists. A register, an accumulator, a weight slot, a scale register or the DMA base keeps its value until an instruction writes it, and at the start it is random. Set what a program needs once, and use that it stays.
- Everything has to stay inside VMEM (1 MiB) and the instruction memory (32768 words). A tensor can be larger than VMEM, and a product can need more tile instructions than fit. Then operands and results stream through VMEM, in loops of the scalar core. The waits hold on every pass of a loop, also on the first and the last one, and a branch reaches only as far as its field allows.
- A tensor that is no multiple of 32 leaves a rest in its last tiles, which takes part in every instruction. For a reduction it must hold numbers that do not change the result. The host can fill the rest of an input, but not of a value that the device computed.
- A value can have several readers, near and far. The result of a transpose can go into a product or a conversion, and the other way round.
- The matrix units and the vector unit do not all take the numbers of a register pair in the same order.
- Every BF16 addition loses bits, and the lanes of the vector unit cut them off instead of rounding. The tolerance also holds for a sum over thousands of numbers.

**What is graded.** Products and transposes are compared number by number, operations of the vector unit within the tolerance of the design, modules within a tolerance on each output. Penguin must not report a schedule error.

| Tier | Programs |
| --- | --- |
| `format` | the repository layout |
| `operations` | drawn operations, alone and together, with movements and shared values, a few of them long |
| `products` | large matrix products |
| `modules` | modules like the examples, and one that fills the memories |
| `speed` | the cycles of the modules, only in the performance stage |

Operands, sizes and combinations of the drawn programs are new in each round. After the last round other programs run once, more of them with tensors that do not fit into the memories.
