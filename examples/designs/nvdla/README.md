# NVDLA

A description of [NVDLA](https://nvdla.org/hw/v1/hwarch.html) in its smallest configuration, `nv_small`: 8x8 INT8 multipliers, a 128 KiB convolution buffer (CBUF) and 32-bit addresses. It has every register that the host can reach, and what the hardware computes with them.

| Block | What it computes | Operations |
|---|---|---|
| CDMA, CSC, CMAC, CACC with SDP | convolution or matrix product, with an INT32 bias for each kernel and ReLU, scaled to INT8. With `_per_channel` each kernel has its own scale | `convolution`, `matmul`, each with `_bias`, `_relu` or both, or with `_per_channel` and maybe `_relu` |
| SDP alone | elementwise work on one or two INT8 cubes, scaled to INT8. `scaled_add` has a scale for each of the two | `scale`, `scale_relu`, `relu`, `clamp`, `add`, `add_relu`, `add_per_channel`, `scaled_add`, `scaled_add_relu`, `multiply`, `multiply_per_channel`, `maximum`, `minimum` |
| PDP | pooling, with padding | `max_pool`, `min_pool`, `average_pool` |

Local response normalization (CDP) has its registers here and no operation yet. [`spec/__init__.py`](spec/__init__.py) lists what else is open.

## Instructions

NVDLA fetches no instructions. The host drives it with register accesses, so one instruction here is one register write or read. Its word is the 50-bit request that the hardware forms from the access:

| Bits | 49 | 48 | 47:16 | 15:0 |
|---|---|---|---|---|
| Field | nposted | write | data | register byte offset / 4 |

[isa.py](spec/isa.py) lists all 367 accesses. For example, `CDMA_D_LINE_STRIDE` has one operand, `line_stride`, and its address and write bit are fixed. 77 of them belong to features that `nv_small` lacks. They have a `compiler_use` that forbids them and says why.

## A layer

One operation is one hardware layer, and [isa_operations.py](spec/isa_operations.py) gives the registers it needs:

1. After reset, wait until `CDMA_READ_S_CBUF_FLUSH_STATUS` returns 1.
2. Write the `D_` registers of every block that the layer uses.
3. Write `D_OP_ENABLE` in each of these blocks, the last one in the pipeline first.
4. Wait for the layer's bit in `GLB_READ_S_INTR_STATUS`, and clear it with `GLB_S_INTR_STATUS`.

The `D_` registers exist twice. One group can be written while the other one runs a layer, and every launch goes on with the other group. The CSRs of a block therefore have two copies, and an operation makes them trade places. `lower` then writes only what differs from the last layer of the same group.

The settings are those of whole layers. A layer that does not fit into the CBUF, or whose windows do not fit into the line buffer of the pooling, has to be cut by the compiler.

## Build the C model and check the description

From the Merlin checkout:

```sh
git clone --depth 1 -b master https://github.com/nvdla/hw.git out/nvdla/hw
git -C out/nvdla/hw rev-parse HEAD   # 1a65f1f5b48268accaa47c95f95c2601918be095
examples/designs/nvdla/sims/build.sh out/nvdla/hw out/nvdla/sims
python examples/designs/nvdla/sims/check_isa.py --hw out/nvdla/hw --build out/nvdla/sims
```

The check compares every instruction with NVDLA's generated register file, in both directions. Then it runs each operation on the C model, NVIDIA's functional model, alone and in random sequences of overlapping layers, and compares every output byte with the meaning of the operation's steps.

All checks and all grading use the C model. It has no timing. The RTL served to fill in facts that the documentation leaves out, such as the size of the pooling line buffer. `build.sh` builds an RTL simulator only when asked for it with a last argument `rtl`, and nothing here runs it.

## Generate a compiler

[experiments/compiler-from-spec](experiments/compiler-from-spec/README.md) has an agent write the compiler from this description and grades it on the C model.

[Source provenance](provenance/sources.json)
