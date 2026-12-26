# From a design description to a compiler

Merlin reads what an accelerator can do from its design description, and uses the same description to choose the work for the device, to make the tests, and to grade a compiler. This page shows how the parts fit together and where to change something. It covers Gemmini, MX-Gemmini, Atlas and NVDLA.

## How it fits together

```
design description (spec/)
  |-- operations of the ISA ---> placement: which steps of a program the device does
  |                         \--> tests: drawn programs, small PyTorch networks
  v
PyTorch program -> model2MLIR -> placement -> compiler of the target -> simulator -> compared with the reference
```

1. **The description lists operations.** A row in `isa_operations.py` says what instructions compute, in which formats, on which memories and with which settings. See [design format](design-format.md).
2. **A table links them to PyTorch.** `merlin design aten` compares every computation with the ATen operators, so Merlin knows which operators the rows cover.
3. **Placement follows the rows.** A step goes to the device if a row does it and the compiler lists that row in its manifest (`isa_operations`). Everything else runs on the host.
4. **The compiler gets whole operations.** Merlin hands over a matrix product, vector operation or movement at its full size. Cutting it into tiles, using the memories and ordering the commands is the compiler's work. Block-scaled MX formats are the exception and still arrive as tiles.
5. **The tests come from the same rows.** Drawn programs combine the listed operations at random. `merlin design module-tests` makes small PyTorch networks, programs that move data between compute steps, and *memory strain* programs, whose matrix products do not fit into the memories.

`merlin design isa-tests` is an optional extra. It checks the description itself against the simulator, without a compiler.

## Run it

Each folder has the setup, the grading and the commands.

| Design | Folder | Simulator |
| --- | --- | --- |
| Gemmini | [compiler-from-spec](../examples/designs/gemmini/experiments/compiler-from-spec/README.md) | Spike |
| MX-Gemmini | [compiler-from-spec](../examples/designs/mx_gemmini/experiments/compiler-from-spec/README.md) | Spike |
| Atlas | [compiler-from-spec](../examples/designs/atlas/experiments/compiler-from-spec/README.md) | Penguin |
| NVDLA | [compiler-from-spec](../examples/designs/nvdla/experiments/compiler-from-spec/README.md) | NVIDIA's C model |

An agent writes the compiler in two stages. The functional stage starts from an empty repository and is graded on correct results only. The performance stage starts from that compiler and is graded on cycles too. A compiler written by hand goes through the same checks: `merlin oot new` creates the repository, and `merlin oot run` (for Atlas and NVDLA `merlin oot grade-images`) grades it ([OOT format](oot-repository-format.md)).

## Where to change what

| To | Change |
| --- | --- |
| add an operation or a format to a design | a row in its `isa_operations.py`, then run `merlin design isa-tests` |
| add a computation that no design had before | [`computations.py`](../src/merlin/contracts/isa/computations.py), then make the table again with `merlin design aten` |
| change what goes to the device | [`placement/`](../src/merlin/compiler/placement) and [`realize.py`](../src/merlin/contracts/isa/realize.py) |
| add a network to the tests | [`library.py`](../src/merlin/testgen/modules/library.py) |
| change the drawn programs | [`operation_programs.py`](../src/merlin/oot/grading/operation_programs.py), [`movement_programs.py`](../src/merlin/oot/grading/movement_programs.py), [`integer_programs.py`](../src/merlin/oot/grading/integer_programs.py) for a design with whole integer products |
| change what a compiler run grades | `run-functional.json` or `run-performance.json` in the folder of the run |

Placement, test generation and grading have no code for one design. Facts about one accelerator belong in its description.

## Known limits

- **No RTL in these runs.** Spike runs one command after the other, so it does not see a missing fence. A check of the command stream finds one only before the return.
- **Block-scaled MX formats** (FP8 with scales, FP4, FP6) are not part of the runs.
- **Steps with named inputs**, such as a mask or a padding value, can be described and tested, but are not placed on the device yet.
- **A concatenation** reaches the compiler as several inserts, and each one copies the whole matrix.
- **Repeated configuration writes** are not removed by Merlin. The compiler has to avoid them.
- **Networks are compared within one tolerance for each whole output** (a relative error of 1/16 for MX-Gemmini), so one wrong row in a long result can pass. Drawn programs are compared element by element.
- **Networks of integers are compared exactly, also if the design rounds differently from PyTorch** (NVDLA rounds halves away from zero, and its scales have 15 bits). The images are compared with the arithmetic of the device. The program around them is compared with PyTorch, with the rounding of PyTorch in place of each image. So a wrong image or a wrong placement fails. How far the outputs of the device are from PyTorch is part of the summary and has no limit, so look at it.
- **An image ends after an integer operation that has a tolerance of its own, if a later operation reads its result** (the average pooling of NVDLA). The image may be off by the tolerance there, and the next operation could make that larger than any limit says. So it runs in an image of its own, which starts from the expected values. The compiler never sees both in one image.
- **The seed of `module-tests`** changes only the random mixes. The other networks are the same in every set.
- **Speed on Gemmini:** Spike's timing model gives no estimate for a program that stores from the scratchpad.
