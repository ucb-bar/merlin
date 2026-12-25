# NVDLA

A first, partial description of [NVDLA](https://nvdla.org/hw/v1/hwarch.html) in its smallest configuration, `nv_small`. It covers one operation: an INT8 convolution with stride 1 and no padding, whose sums are scaled back to INT8. A matrix product is the same layer with 1x1 kernels.

`nv_small` has 8x8 multipliers, a 128 KiB convolution buffer (CBUF) and 32-bit addresses. NVDLA's C model and its RTL both build for it, and [check_isa.py](sims/check_isa.py) runs the same program on both.

## Instructions

NVDLA fetches no instructions. The host drives it with register accesses, so one instruction here is one register write or read. Its word is the 50-bit request that the RTL forms from the access:

| Bits | 49 | 48 | 47:16 | 15:0 |
|---|---|---|---|---|
| Field | nposted | write | data | register byte offset / 4 |

[isa.py](spec/isa.py) lists the 58 accesses that a layer needs. For example, `CDMA_D_LINE_STRIDE` has one operand, `stride`; its address and write bit are fixed.

A program runs one layer like this:

1. After reset, write `GLB_S_INTR_MASK` and wait until `CDMA_READ_S_CBUF_FLUSH_STATUS` returns 1.
2. In every block, write `S_POINTER` to select a register group, then the `D_` registers. Layer n uses group n mod 2, so a layer can be configured and launched while the previous one runs.
3. Write `D_OP_ENABLE` in the order SDP, CACC, CMAC_B, CMAC_A, CSC, CDMA.
4. Wait for the interrupt, find the layer in `GLB_READ_S_INTR_STATUS`, and clear it with `GLB_S_INTR_STATUS`.

Three rules are easy to miss:

- `CDMA_D_WEIGHT_BYTES` must not include padding beyond the next multiple of 8. The CBUF frees only what a layer reads, so any extra bytes shift the weights of the next layer.
- `line_packed` must be 1 when the line stride is 8 * width, and 0 otherwise. The C model stops if it is not.
- The C model needs ten registers that the RTL ignores for this operation, such as the `D_MISC_CFG` of each block. The RTL needs `CSC_D_ATOMICS`, which the C model ignores. All of them are in the ISA, so one program runs on both.

`surfaces` and `pack_weights` in [check_isa.py](sims/check_isa.py) show the memory layout of features and weights.

## Build the simulators and check the ISA

From the Merlin checkout, with Verilator 5 on the path:

```sh
git clone --depth 1 -b master https://github.com/nvdla/hw.git out/nvdla/hw
git -C out/nvdla/hw rev-parse HEAD   # 1a65f1f5b48268accaa47c95f95c2601918be095
examples/designs/nvdla/sims/build.sh out/nvdla/hw out/nvdla/sims
python examples/designs/nvdla/sims/check_isa.py --hw out/nvdla/hw --build out/nvdla/sims
```

The check first compares every instruction with NVDLA's generated register file. It then runs single layers and sequences of layers on both simulators and compares each output byte with an integer convolution. The layers it covers fit their features and weights in the CBUF together.

`build.sh` replaces the RAM cells in NVDLA's Verilator file list with the synchronous versions NVDLA also ships. The listed cells give wrong results under Verilator 5.022, even for NVDLA's own convolution traces.

## Not described yet

- Bias, padding, stride, dilation, activation and pooling.
- A mapping from Merlin's operations to the layer, so Merlin does not place work on NVDLA yet.
- A Merlin driver for the two simulators in [sims/](sims/).
- Other NVDLA configurations.

[Source provenance](provenance/sources.json)
