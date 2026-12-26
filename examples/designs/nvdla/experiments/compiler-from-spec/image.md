# NVDLA device images: interface and C model

## What an image is

`program.bin` holds little-endian 64-bit words (`raw-le64`). Each word is one instruction of `$DESIGN/isa.py`: a register access in the lower 50 bits, with 0 in all bits above it. `word_count` in the receipt counts words.

A host makes the accesses in order, one after the other, and never waits for a layer by itself. A write puts its fields into the register. A read is a wait: its fields are the bits that the program waits for, and the host repeats the read until all of them are 1. A read without such bits happens once. There are no branches, and an image cannot use what it reads.

The image starts right after reset. Every register has its reset value (`CSRS` in `$DESIGN/isa.py`), and the CBUF flush is still running. The host reads the outputs as soon as the last access is done, so an image has to wait for its last layers.

The image finds its inputs in memory and leaves its outputs in memory, at addresses that the compiler chooses and declares in `abi.json`.

## `abi.json`

This is the whole file for a convolution with a bias: an image of 16 lines, 64 columns and 20 channels, 24 kernels of 3x3, and a result of 14 lines and 62 columns.

```json
{
  "schema": "nvdla.oot.cube-abi.v1",
  "entry": "forward",
  "inputs": [
    {"index": 0, "layout": "strided", "address": 2147483648, "bytes": 24576,
     "terms": [{"axis": 1, "stride": 512}, {"axis": 2, "stride": 8},
               {"axis": 3, "divide": 8, "stride": 8192}, {"axis": 3, "modulo": 8, "stride": 1}]},
    {"index": 1, "layout": "kernels", "address": 2147508224, "bytes": 4320, "axes": [0, 1, 2, 3]},
    {"index": 2, "layout": "strided", "address": 2147512544, "bytes": 48, "half": "low", "terms": [{"axis": 0, "stride": 2}]},
    {"index": 2, "layout": "strided", "address": 2147512592, "bytes": 48, "half": "high", "terms": [{"axis": 0, "stride": 2}]}
  ],
  "outputs": [
    {"index": 0, "layout": "strided", "address": 2147512640, "bytes": 20832,
     "terms": [{"axis": 1, "stride": 496}, {"axis": 2, "stride": 8},
               {"axis": 3, "divide": 8, "stride": 6944}, {"axis": 3, "modulo": 8, "stride": 1}]}
  ]
}
```

- `inputs` describes the arguments of `forward`, and `outputs` its results. `index` says which one, from 0 on.
- Every input has at least one entry, where an entry of `pairs` counts for both of its inputs. It can have several, for operations that need different layouts of it, and the host then writes it to all of them. Every output has exactly one entry.
- `address` is a multiple of 8 from `0x80000000` to `0xffffffff`, written as a decimal number. `bytes` is the size of the buffer.
- Buffers do not overlap, and all of them lie within 64 MiB.
- Other keys are ignored.

**`strided`** places every element on its own. The element with the index `i` is at

```text
address + sum over the terms of (i[axis] // divide) % modulo * stride
```

- `stride` counts bytes. `divide` is 1 if it is absent, and without `modulo` there is no remainder.
- Two elements of a tensor cannot share a byte, so every axis with more than one index needs its terms.
- `bits` is the size of an element in memory: 8 for INT8 and 16 for INT16 if it is absent. An INT8 input can have `"bits": 16`. The host then stores it as INT16 with the same values. INT16 is little-endian.
- `half` is for the bias of an operation with one scale, an INT32 input. NVDLA reads it as two arrays of INT16, so it needs two entries. The one with `"half": "low"` stores `low = (bias + 32768) % 65536 - 32768` of every element, and the one with `"half": "high"` stores `high = (bias + 32768) // 65536`. Then `bias = low + 65536 * high`. Both have 16 bits, also if `bits` is absent. No bias of a program is above 2147450879, which is the largest one with such halves.
- The first input of the example is a cube with packed lines. A line has 64 atoms of 8 bytes, so the line stride is 512, and a surface has 16 lines. The axis 0 counts images and has a single index here. With several images it needs a term as well, such as `{"axis": 0, "stride": 24576}`.

**`repeat`** is for an input whose numbers a layer reads more than once. The host writes every element again at each of the offsets `0, stride, ..., (count - 1) * stride`. With several entries it does so for every sum of their offsets. These are 22 numbers, one for each channel, in a cube with one line of 20 columns. Every pixel has the same numbers:

```json
{"index": 1, "layout": "strided", "address": 2147549184, "bytes": 480,
 "terms": [{"axis": 0, "divide": 8, "stride": 160}, {"axis": 0, "modulo": 8, "stride": 1}],
 "repeat": [{"count": 20, "stride": 8}]}
```

And these are 20 numbers, one for each column, the same in all channels:

```json
{"index": 1, "layout": "strided", "address": 2147549184, "bytes": 480,
 "terms": [{"axis": 0, "stride": 8}],
 "repeat": [{"count": 8, "stride": 1}, {"count": 3, "stride": 160}]}
```

An output has no `repeat`.

**`kernels`** is the layout in which NVDLA reads weights. It is for INT8 inputs only.

- `axes` names the axes of the tensor that are `[kernel line, kernel column, channel, kernel]`. A factor `b: [k, n]` of a matrix product has no kernel lines and columns, and its axes are `[null, null, 0, 1]`.
- The bytes follow each other without gaps, in this order: groups of 8 kernels; in a group the channels in steps of 8; in such a step the kernel lines, and in a line the kernel columns; there the kernels of the group; and for each kernel its up to 8 channels.
- The last group can have fewer than 8 kernels, and the last step fewer than 8 channels. They are not filled up. Only at the very end the host adds zeros up to a multiple of 8 bytes, and `bytes` has to include them.

**`pairs`** is the layout in which NVDLA reads the bias and the scales of an operation with a scale for each kernel. It is the only layout for an FP32 input. The operation needs two arrays of it, and here they are for 24 kernels:

```json
{"index": 2, "scale": 3, "layout": "pairs", "part": "low", "address": 2147512544, "bytes": 96},
{"index": 2, "scale": 3, "layout": "pairs", "part": "high", "address": 2147512640, "bytes": 96}
```

- `index` is the INT32 bias, and `scale` the input with the FP32 scales. Both have one number for each kernel.
- The host stores a pair of INT16 for each kernel, one kernel after the other: the kernel `k` has its first number at byte `4 * k` and its second one at `4 * k + 2`. With `"part": "low"` they are `(low, mantissa)`, and with `"part": "high"` they are `(high, power)`.
- A layer reads whole groups of eight pairs. If the kernels are no multiple of eight, `bytes` can include the rest of the last group, which gets `fill`.
- The host computes the four numbers in this way, where `round` gives the nearest integer. An image does not have to, and cannot:

```text
power    = the first of 1, 2, 4, ..., 2**14 for which mantissa <= 32767
mantissa = round(scale * 2**31 / power)
high     = clamp(round(bias * mantissa / 2**30), -32768, 32767)
low      = clamp(round(bias - high * 2**30 / max(mantissa, 1)), -32768, 32767)
```

**What the buffers hold besides the elements.** In an input the bytes without an element hold `"fill"`, a number from -128 to 255 that is written to each byte, or 0 if it is absent. In an output they can hold anything. This matters for the last atoms of a cube whose channels are no multiple of 8: a layer reads them, and can write any value there.

**`constants`** (optional) are bytes that the host writes before the image starts, at most 65536 in all. **`scratch`** (optional) is memory that the image uses for itself.

```json
"constants": [{"address": 2147553280, "data": "0a000a000a000a00"}],
"scratch": [{"address": 2147557376, "bytes": 65536}]
```

`data` is in hexadecimal, two digits for each byte.

## Rules for an image

- The outputs, the scratch memory and everything around the buffers start with random bits.
- The image may write only to its outputs and its scratch memory.
- Every element of every output has to be written.
- When SDP or SDP_RDMA works on a cube with one line and one column, the surfaces of the cube have to follow each other without gaps. Every surface stride of the two blocks is then 8 bytes, or 16 for an INT16 operand. This is so for the output of a product, a convolution and an elementwise layer, and for both inputs of an elementwise layer. With another stride the C model stops.

**Waits.** The hardware works on several layers at once, and only the program holds it back. A layer runs from its launch until its bit in `GLB_READ_S_INTR_STATUS` is set: `sdp_done_status<group>` if SDP writes the output, `pdp_done_status<group>` if PDP does. Bits such as `cacc_done_status0` or `cdma_dat_done_status0` only say that one block is done, and not that the output is in memory. The hardware has these rules:

- The first launch of CDMA comes after a wait for `CDMA_READ_S_CBUF_FLUSH_STATUS.flush_done`.
- The `D_` registers of a block in one group are not written while the last layer of this group runs.
- A block launches its two groups in turn, and a layer needs a launch of every block that it uses.
- A layer that reads what another one writes is launched after the wait for that one. The same holds for a layer that writes to memory which another one still reads or writes.
- A bit stays 1 until the program clears it with a 1 in `GLB_S_INTR_STATUS`. This has to happen after the wait for the bit and before the next launch that sets it. Otherwise the next wait returns at once, or the clear removes the bit of the new layer.
- The image ends after a wait for each of its last layers.

Layers that share no memory and no register group can run at the same time. SDP and PDP each finish their layers in order, so a wait for one layer also covers the earlier ones of the same block.

## Which programs come

The programs are files in the generic form of MLIR, and the functions below are shortened. `forward` is a list of calls without control flow. Each called function is one operation of the design on whole tensors, and its attribute `merlin.placement` says which:

- `mapping` is the name of a row in `$DESIGN/isa_operations.py`, and `computation` lists its steps. The padding of a pooling is not in this list.
- `operands` has one entry for each operand of the row in order, without the result: a form such as `"whole"`, or a number. A number is known at compile time and is no argument of the function.
- `ties = "away"` says that a scaled result is rounded with halves away from zero.
- `program` is there if the operation comes from a PyTorch program that scales or rounds a little differently. Ignore it: the body and the other attributes say what to compute.

The body of the function says the same in linalg. The tensors are INT8, except for a bias, which is INT32, and for the scales of kernels, which are FP32. They can be far larger than one layer allows. The operations `add_per_channel` and `multiply_per_channel` never come by themselves, but a compiler may use them, like every other row.

A result can go to any later calls and can be an output as well. A later call reads it as its first operand, or in an elementwise operation as either operand of the form `whole`. Kernels, the second factor of a product, biases and the scales of kernels are always arguments of `forward`. Several calls can read the same argument, and several calls can have the same function.

**Arithmetic.** Sums and products are exact integers, and a sum with its bias fits into INT32. A scaled result is `clamp(round(x * scale), -128, 127)`, computed exactly, with halves rounded away from zero. A scale is always a number that the format `scale` of `$DESIGN/nums.py` holds, and any of its numbers can come. Every result has to be equal to the expected one, except for averages and for operations with a scale for each kernel.

**Elementwise operations** (`scale`, `scale_relu`, `relu`, `clamp`, `add`, `add_relu`, `maximum`, `minimum`, `multiply`, `scaled_add`, `scaled_add_relu`). The result has `group` rows of `element` numbers, both of any size. The numbers of a row are the channels, and each row is one pixel.

```mlir
func.func private @__merlin_dispatch_1(%x: tensor<20x22xi8>, %b: tensor<22xi8>) -> tensor<20x22xi8>
    attributes {merlin.placement = {kind = "operation", unit = "nvdla", mapping = "add_relu", ties = "away",
                                    computation = ["add", "max", "mul", "quantize"],
                                    operands = ["whole", "element", 0.0 : f32, 0.689697266 : f32], ...}}
```

The forms are `whole` (the full matrix), `group` (one number for each row), `element` (one row, the same for every group), or a number. Either operand of a binary operation can have any of them, also when the other one is not `whole`. In the operands of the row, `zero` is always 0, and `scale` is the last number. A number in place of `x`, `b`, `low` or `high` is an integer in the range of INT8. Only `b` of `add`, `add_relu` and `multiply` can be larger, up to the range of INT16.

`scaled_add` and `scaled_add_relu` add two tensors with a scale each. Their operands are `x`, `ratio`, `b`, for relu `zero`, and `scale`:

```mlir
func.func private @__merlin_dispatch_2(%x: tensor<20x22xi8>, %b: tensor<20x22xi8>) -> tensor<20x22xi8>
    attributes {merlin.placement = {kind = "operation", unit = "nvdla", mapping = "scaled_add", ties = "away",
                                    computation = ["mul", "add", "mul", "quantize"],
                                    operands = ["whole", 1.65118408 : f32, "whole", 0.429992676 : f32], ...}}
```

The result is `clamp(round((x * ratio + b) * scale), -128, 127)`, with `max(x * ratio + b, 0)` in place of the sum for relu. It is computed exactly and rounded once, with halves away from zero. `ratio` is a number that the format `ratio` of `$DESIGN/nums.py` holds. It can be negative or 0. Not every pair of a ratio and a scale fits into the registers, and only pairs that fit come. Both `x` and `b` are always INT8 tensors, `whole`, `group` or `element`, and never a number.

**Pooling** (`max_pool`, `min_pool`, `average_pool`). The tensors are `[image, line, column, channel]`.

```mlir
func.func private @__merlin_dispatch_3(%x: tensor<2x14x11x22xi8>) -> tensor<2x5x9x22xi8>
    attributes {merlin.placement = {kind = "operation", unit = "nvdla", mapping = "average_pool", ties = "away",
                                    computation = ["pooling_nhwc_mean", "quantize"], operands = ["whole"],
                                    window = array<i64: 3, 5>, strides = array<i64: 3, 1>,
                                    pads = array<i64: 0, 0, 1, 2>, ...}}
```

`window` and `strides` are for lines and columns. `pads` is `[top, left, bottom, right]`, and without it there is no padding. Outside of the image, `max_pool` and `min_pool` see a number that never wins. `average_pool` sees 0 there and always divides by the whole window. An average may be off by 1. This tolerance then holds for the whole program.

**Matrix products** (`matmul`, `matmul_relu`, `matmul_bias`, `matmul_bias_relu`). The factors are `[m, k]` and `[k, n]`, the bias has n numbers, and the result is `[m, n]`.

```mlir
func.func private @__merlin_dispatch_4(%a: tensor<20x22xi8>, %b: tensor<22x17xi8>, %bias: tensor<17xi32>) -> tensor<20x17xi8>
    attributes {merlin.placement = {kind = "operation", unit = "nvdla", mapping = "matmul_bias_relu", ties = "away",
                                    computation = ["matmul", "add", "max", "mul", "quantize"],
                                    operands = ["whole", "whole", "element", 0.0 : f32, 0.00184696913 : f32], ...}}
```

**Convolutions** (`convolution`, `convolution_relu`, `convolution_bias`, `convolution_bias_relu`). The image is `[image, line, column, channel]`, the kernels are `[kernel line, kernel column, channel, kernel]`, the bias has one number for each kernel, and the result is `[image, line, column, kernel]`.

```mlir
func.func private @__merlin_dispatch_5(%x: tensor<2x14x11x22xi8>, %w: tensor<3x3x22x17xi8>, %bias: tensor<17xi32>) -> tensor<2x13x2x17xi8>
    attributes {merlin.placement = {kind = "operation", unit = "nvdla", mapping = "convolution_bias", ties = "away",
                                    computation = ["conv_2d_nhwc_hwcf", "add", "mul", "quantize"],
                                    operands = ["whole", "whole", "element", 0.000573992729 : f32],
                                    strides = array<i64: 1, 8>, dilations = array<i64: 1, 1>,
                                    pads = array<i64: 0, 2, 1, 2>, ...}}
```

`strides` and `dilations` are for lines and columns, and `pads` is `[top, left, bottom, right]`. An element outside of the image is 0.

The windows, kernels, strides, dilations and pads of a call always fit into the registers of a layer. The numbers of images, lines, columns, channels and kernels can be too large for one.

**A scale for each kernel** (`matmul_per_channel`, `matmul_per_channel_relu`, `convolution_per_channel`, `convolution_per_channel_relu`). These are products and convolutions that always have a bias, and whose last operand is not a number but a tensor of FP32 with a scale for each column or kernel.

```mlir
func.func private @__merlin_dispatch_5(%a: tensor<20x22xi8>, %b: tensor<22x17xi8>, %bias: tensor<17xi32>, %scale: tensor<17xf32>) -> tensor<20x17xi8>
    attributes {merlin.placement = {kind = "operation", unit = "nvdla", mapping = "matmul_per_channel", ties = "away",
                                    computation = ["matmul", "add", "mul", "quantize"],
                                    operands = ["whole", "whole", "element", "element"], ...}}
```

The image gets the bias and the scales as `pairs`, and a layer has the same registers whatever they are. The scales are from 0 to 0.24999237. The body computes `clamp(round((sum + bias) * scale), -128, 127)`, and the registers of the row in `$DESIGN/isa_operations.py` give this or a number that is 1 away. As for an average, the tolerance then holds for the whole program.

## The C model

NVIDIA's C model of `nv_small` computes every layer exactly, but it has no time. The `cycles` of a result are therefore the number of accesses of the image.

An image passes if it gives the right results on the C model. It fails if an output is wrong, if it changes a byte outside of its outputs and its scratch memory, if the C model stops, if a wait never ends, or if `abi.json` or a word is not valid.

The accesses of an image are also compared with the rules for waits. What breaks one of them is a note, such as "the image ends while the SDP layer launched by word 46 may still run". Notes do not decide whether an image passes, because the C model can give right results without a wait that the hardware needs. For a wrong image the first note is part of the summary, since a missing wait is often the reason.

The tool `oot_images` compiles programs with the compiler in the workspace, runs their images and compares the outputs. It stops a program after 120 seconds, or after 900 seconds with `max_dim` or `program`. An image that waits for a bit that never comes is found at once.

- `operations=40, seed=3` draws programs of the operations in the manifest: each one alone, then other forms, several in one program, and calls that use each other's results. `only="matmul,add"` draws from these operations. With `max_dim=1024` the products and convolutions get large in one direction or in several. Above 1024 a few convolutions cannot be computed, because one group of eight kernels fills the CBUF.
- `panel="PANEL/panel.json"` runs example programs, all of them or those in `names`. They come from PyTorch, and operations that NVDLA lacks stay on the host. Merlin then makes one image from each group of calls that need nothing from the host in between. The compiler sees only the images.
- `program="my.mlir", seed=3` runs a placed program that you wrote or changed. Its inputs are random numbers of the whole range, only a bias stays below 2^24 and the scales of kernels in their range, and the expected outputs come from the arithmetic in the placed functions.
- `out=".tmp/first"` keeps the files. For each program there are the input (`input.mlir`), the compiler's output (`compiled/`) and the files of the run in `execution/`. A program with host operations has one directory for each image, `merlin_image_0` and so on.
- `interlocked` changes nothing, since the C model has no interlocks to add.

The summary of a program names its first problem. `execution/verification.json` lists all of them under `problems`, and the notes under `notes`, also for an image that passes. After a failure `execution/` also has:

| File | Content |
| --- | --- |
| `requests.txt` | every word of the image as text: its number, the word, the instruction and its fields |
| `output0.npz` | the arrays `found` and `expected` of output 0, and so on for the others |
| `before.bin`, `final.bin` | the memory before and after the run. `memory` in `verification.json` has the address of the first byte |
| `cmod.log` | what the C model printed. It stops with a message if the registers of a layer do not fit together |
| `reached.bin` | the number of the last wait that the image reached, as a 32-bit word |
| `trace.bin` | the input of the C model |

Problems and notes speak of words by their number in `requests.txt`, from 0 on.

The binary (`nvdla-cmod`) runs a trace: `nvdla-cmod trace.bin`. `command` in `verification.json` has the complete command line. A trace is a list of commands. Each is one byte with the kind and then little-endian 32-bit numbers and data:

| Kind | Content | Effect |
| --- | --- | --- |
| 5 | address, size, the bytes | loads memory |
| 2 | register, value | writes a register |
| 3 | register, mask, value | reads a register until the bits of the mask have this value |
| 4 | address, size, expected bytes, length of the file name, the name | writes memory to a file |
| 255 | | ends the trace |

A register is the number in the lower 16 bits of its instruction words. Memory that no command loads holds zeros. Command 4 also compares the memory with the expected bytes and prints `match` or `FAIL`. In the traces of `oot_images` the expected bytes of `final.bin` are zeros, so this line and the last one say `FAIL` for every image, also for a right one. Only `final.bin` counts there.
