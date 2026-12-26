# Atlas device images: interface and simulator

## What an image is

`program.bin` holds little-endian 32-bit instruction words (`raw-le32`). They are loaded at word 0 of the instruction memory (131072 bytes), and execution starts there. The image ends with `ECALL`.

The image finds its inputs in DRAM and leaves its outputs in DRAM, at addresses that the compiler chooses and declares in `abi.json`:

```json
{
  "schema": "atlas.oot.tile-abi.v1",
  "entry": "forward",
  "inputs":  [{"index": 0, "address": 2415919104, "bytes": 1024, "dtype": "fp8_e4m3fn", "layout": "row_major"}],
  "outputs": [{"index": 0, "address": 2415921152, "bytes": 12288, "tiles": [2, 3], "dtype": "bf16", "layout": "bf16_column_halves"}]
}
```

- `inputs` and `outputs` follow the order of the arguments and results of `forward`.
- `dtype` is `fp8_e4m3fn` (1024 bytes for a tile of 32x32 numbers) or `bf16` (2048 bytes).
- `layout` is `row_major`, or for BF16 also `bf16_column_halves`: first columns 0 to 15 of all 32 rows, then columns 16 to 31 of all 32 rows. The host converts to the declared layout.
- A matrix of any size is stored as whole tiles, one after the other, row of tiles by row of tiles. `"tiles": [2, 3]` says that there are two rows of three tiles, and `bytes` counts all of them. Without `tiles` there is one.
- A tensor with three axes is several matrices of the same size, one after the other. For five matrices of two rows of three tiles `tiles` is `[5, 2, 3]`.
- A vector is stored as tiles that repeat its numbers across, and needs `along`. With `"along": "rows"` every column of row `i` has number `i`, with `"along": "columns"` every row of column `j` has number `j`. For a vector of 70 numbers `tiles` is `[3, 1]` or `[1, 3]`.
- Where a tensor ends inside of a tile, the host fills the rest of an input with 0, or with the number in `"fill"`, for example `"fill": "-inf"`. The rest of an output can hold anything, and of a vector the host reads the first column or row.
- An address is a multiple of 32 between `0x80000000` and `0xffffffff`. Buffers do not overlap, and all of them lie within 64 MiB. Further keys in `abi.json` are ignored.
- `scratch` is optional. It declares DRAM that the image uses for itself: `"scratch": [{"address": 2416967680, "bytes": 65536}]`.

An image may not count on anything else:

- All registers, accumulators, weight slots, VMEM, the upper part of the DMA address and the rest of DRAM hold random bits at the start. DRAM addresses have no upper part, so the image has to set it to zero.
- The image may write DRAM only inside its outputs and its `scratch` memory. The inputs stay as they are.
- Every DMA transfer is complete when the image reaches `ECALL`.
- How long a transfer takes is not known before it runs. `DMA_WAIT_ANY` is the only sign that it is complete, and it can return at once. A wait for another instruction's result has to be in the program even if a transfer usually covers it.

## Which programs come

`forward` is a list of calls without control flow. Each called function is one operation of the design on whole tensors, for example

```mlir
func.func private @__merlin_dispatch_1(%a: tensor<8x70xbf16>, %b: tensor<8xbf16>) -> tensor<8x70xbf16>
    attributes {merlin.placement = {kind = "operation", unit = "atlas", mapping = "mul", computation = ["mul"],
                                    operands = ["whole", "group"], ...}}
```

`mapping` is its name in `$DESIGN/isa_operations.py`, and the body of the function says the same in linalg. A result can go to any later calls and can be an output as well. Several calls can have the same function. The tensors can be far larger than VMEM.

**Operations of the vector unit.** The result has `group` rows of `element` numbers, both of any size. `operands` has one entry for each operand of the operation: `whole` (the full tensor), `group` (one number for each row), `element` (one row, the same for every group), or a number that is known at compile time and is no argument of the function. Either operand of a binary operation can have any of these forms. A reduction has `reduces`: with `"element"` it returns one number for each row, with `"group"` one for each column.

**Conversions.** `pack`, `unpack`, `mxu0_read_fp8` and `mxu1_read_fp8` convert between BF16 and FP8 with the scale 1.

**`transpose`.** The input is an FP8 matrix [m, n], and the result has the same numbers as [n, m], equal in every bit.

**`matmul`.** A whole product of FP8 matrices with a BF16 result. It is in no single row of `$DESIGN/isa_operations.py`, because both matrix units can compute any part of it (`mxu0_matmul`, `mxu1_matmul` and their forms with a start value):

```mlir
func.func private @__merlin_dispatch_2(%a: tensor<70x40xf8E4M3FN>, %b: tensor<50x40xf8E4M3FN>) -> tensor<70x50xbf16>
    attributes {merlin.placement = {kind = "operation", unit = "atlas", mapping = "matmul", computation = ["matmul"],
                                    operands = ["whole", "whole"], transposed = true, ...}}
```

The first factor is [m, k] and the result [m, n]. With `transposed = true` the second factor is [n, k], one row for each column of the result, and with `transposed = false` it is [k, n]. Several independent products of the same size are one call. Then all three tensors have a first axis that counts them. m, n and k can be any numbers. A factor that ends inside of a tile needs zeros in the rest.

Each number of a product has to be exactly what one of the two matrix units gives when it adds up the products in order of k, 32 in each instruction, with the BF16 partial sum of one instruction as the start value of the next. The units round differently. Which unit computes which number is free, but one unit has to do the whole sum of a number.

A PyTorch program can also have operations that stay on the host. Merlin then makes one image from each group of calls that need nothing from the host in between. The compiler sees only the images.

## Penguin

Penguin is a model of the Atlas core with the arithmetic and the timing of the RTL. The core has no interlocks: an instruction that uses a register, a memory bank or a unit too early is an error of the program. Penguin then stops and says which resource is busy, which instruction uses it, and from which cycle on the instruction could issue. An image counts only if it runs without such an error. With `--interlocked` Penguin waits instead, which separates wrong results from wrong timing.

The tool `oot_images` compiles programs with the compiler in the workspace, runs their images and compares the outputs. A run may take 50 million cycles.

- `operations=40, seed=3` draws programs of the operations in the manifest: each one alone, then other forms, several in one program, and calls that use each other's results. `only="matmul,add"` draws from these operations. With `max_dim=2048` the products get up to 2048 rows, columns and depth.
- `panel="PANEL/panel.json"` runs example programs, all of them or those in `names`.
- `program="my.mlir", seed=3` runs a placed program that you wrote or changed. Its inputs are random numbers between 1/8 and 4 with both signs, and the expected outputs come from the arithmetic in the placed functions. It takes minutes for large products.
- `interlocked=true` runs with interlocks.
- `out=".tmp/first"` keeps the files: for each program the input (`input.mlir`), the compiler's output (`compiled/`) and in `execution/` the reports (`verification.json`, `report.json`). After a failure there are also the memories before and after the run and the trace (`trace.log`, Konata format: when each instruction is fetched, issued and finished). A program with host operations has one directory for each image, `merlin_image_0` and so on.

The binary (`npu-model-rs`) can run any instruction words, for example to measure when a result is ready. Set `LD_LIBRARY_PATH` to its directory. `verification.json` shows a complete command line. Options: `--json FILE`, `-o TRACE`, `--dram FILE@ADDRESS`, `--vmem FILE@OFFSET`, `--dump-dram FILE@ADDRESS:BYTES`, `--dump-vmem FILE@OFFSET:BYTES`, `--max-cycles N`, `--pc WORD`, `--seed N` (random registers), `--interlocked`.
