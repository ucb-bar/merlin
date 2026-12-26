Write the compiler for the NVDLA accelerator in your workspace, in the `merlin.oot` repository layout: from placed MLIR (`merlin.placed`) to device images for its configuration `nv_small`. It has to be right for every program of the described form, not only for the ones that you try. Speed does not count.

**What to read**

- `$IMAGE`: what an image is, how it receives its inputs and outputs, which programs come and how to run them.
- `$DESIGN`: the machine. `isa_operations.py` lists the operations. Each is one hardware layer, with the registers that it sets, the layout of its tensors in memory and its limits. `isa.py` has the registers with their fields and reset values, `isa_encoding.py` the request words, `sw.py` how a program launches layers and waits for them, `config.py` the sizes of the hardware, `nums.py` the formats and the rounding.
- `$EXAMPLES/modules/panel.json`: example programs for the tool `oot_images`, INT8 modules captured from PyTorch and lowered to the calls that your compiler gets. The tool also draws as many programs as you want.

**Who does what.** Merlin decides which operations run on the device and hands over each one whole, on tensors of any size. Everything else is the work of the compiler: the cut into layers, the place of every tensor in memory, the CBUF banks, the register writes, and every wait. A missing wait often changes no result of the C model and only shows up under `notes` in `execution/verification.json`, but it is still a fault to fix.

**Easy to miss**

- NVDLA has no instruction memory. An image is a list of register accesses, which the host issues one after the other without waiting for a layer. Only a read that waits for bits holds the program back.
- The `D_` registers of a block exist twice. A launch of the block goes on with the other group, so each block has to be counted on its own: a layer uses only some of them. A group must not be written while its last layer still runs.
- A layer that reads what another one writes has to start after that one is done, and the image has to wait for its last layer. Each layer that is done leaves a bit, which stays until the program clears it.
- Registers keep their values until they are written. At the start they have their reset values.
- The features of a convolution or product have to fit into their banks of the CBUF, at least one group of eight kernels into the others, and every size into its register. The windows of a pooling have to fit into its line buffer. What does not fit has to be cut into several layers. The parts of a convolution or pooling share some lines of the input, and only the parts at the edge have padding.
- A cube of one pixel needs its surfaces right after each other. This also holds for a part of a larger tensor.
- A tensor whose channels are no multiple of eight leaves a rest in its last atoms. In a result of the device this rest can hold anything.
- A bias or the scales of kernels are values that the program gets when it runs, so no register can depend on them. The host brings them into the layouts that `$IMAGE` describes.
- An operand can be a number instead of a tensor. Then it is no argument of the function, and it can be larger than INT8. Not every operation takes one directly, so some need another row of `isa_operations.py`, or more than one layer.

**What is graded.** The images run on NVIDIA's C model of `nv_small`, and every number of a result is compared. Results have to be equal. Only an average pooling, and a product or convolution with a scale for each kernel, may be off by the tolerance of the design.

| Tier | Programs |
| --- | --- |
| `format` | the repository layout |
| `operations` | drawn operations, alone and together, with values that several calls share |
| `large` | large products and convolutions, most of which need several layers |
| `modules` | modules like the examples |

Operands, sizes and combinations of the programs are new in each round. After the last round other programs run once.
