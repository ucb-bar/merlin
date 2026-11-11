# Pretrained patch Conv K768 from a raw BF16 image strip

This bounded compiler path starts from the observed SmolVLA vision patch
Conv2d input, rather than a host-created im2col matrix. It covers the first
32 adjacent, stride-16 patches in image row zero, the first 32 output
channels, and all 768 reduction positions. The whole source Conv2d remains
M1024×N768×K768 and is not covered here.

The source fixture contains a BF16 strip with shape `3×16×512`: the first
16 image rows from each of three channels. The host selects and compacts
these three channel-specific row segments and casts the **initial source
input** from FP32 to BF16 for staging. That is still input routing and
quantization on the host. The device does not receive a host-computed
im2col panel or any computed intermediate, and no numerical result returns
to the host between operations.

For these 32 nonoverlapping patches, each K32 panel is two adjacent image
rows in one channel. Atlas's physical BF16 tile stores those two rows in
the same order. The source checker proves the identity for **all 24** panels:

`raw[channel, 2*row_pair:2*row_pair+2, :].reshape(2,32,16)` equals
`activation_panel.reshape(32,2,16).transpose(1,0,2)` byte for byte.

`emit_patch768_raw_strip_virtual.py` records one semantic `raw_strip`
input and 24 checked panel aliases with exact channel, row-pair and byte
offsets. It places the 24 BF16 input slots contiguously in VMEM and emits
registered Atlas virtual pack→MXU0 ordered K768 accumulation→VPU scale and
bias operations. The model runner stages the raw `3×16×512` BF16 bytes with
one VMEM write; it does not stage separately transformed activation panels.
The 24 prequantized TorchAO E4M3 weight panels and immutable bias are
staged separately. The source uses E8M0 activation/weight codes **120/116**
and restores `2^-18` before adding bias.

The user-facing target mode is the single `--atlas-bringup-no-dram` flag:

```sh
PATH="$ATLAS_BIN:$PATH" PYTHONPATH=src python -m merlin.compile_cli \
  --atlas-bringup-no-dram --workload smolvla-patch-conv-k768-raw-strip \
  --output "$TMPDIR/patch768-raw-compiled" --json
```

The registered 19-pass `--atlas-compile` pipeline emits a **2,480-byte**
image, SHA-256
`07c99539708523a102ef26b520bc0edbbfe18e6557ea074feb5658e6e60c3a27`.
The bringup adapter applies its 65,536-byte practical IMEM limit, checks
the selected RTL, and rejects DMA/DRAM. The source request, virtual IR,
compiled IR, binary and receipts are in
[`fixtures/patch_virtual_k768_raw_strip`](fixtures/patch_virtual_k768_raw_strip).

Two seeded pinned `npu_model` runs matched an independent scalar MXU0
`fma_bits` oracle followed by RTL BF16 VPU multiply/add, and matched all
**1,048,576 VMEM bytes**, including untouched inputs and guards. Both took
**3,714 cycles / 619 retired instructions**. MXU0/VPU engine busy was
**85.57%/91.25%**; 786,432 valid MACs give **211.75 useful MACs/cycle**.
The output SHA-256 is
`fef6f37a20760f1452da342c617c755f3c160e8bf92d7bf11e01a81ad31dfa26`,
identical to the earlier panel-staged K768 tile. Zero-copy aliasing adds no
device gather cycles for this exact strip. Engine busy includes weight
push/pop and is distinct from useful arithmetic occupancy. No physical
board run is claimed.

This alias is specific to the first 32 horizontally adjacent patches. Other
patch rows and spatial tiles need a checked input-routing plan; arbitrary
im2col is not qualified. Initial BF16 strip selection/cast and immutable
weight uploads have no measured physical transport cost.

To reproduce the model check with a fresh compile output, use
`profile_patch768_virtual_compiled.py --raw-strip` with the pinned fixture,
Atlas source/build, and pinned `npu_model` source/Git directory. The profiler
checks every raw-panel alias and the full VMEM state twice.

An optional compiler cycle-profile pass produces a distinct **2,504-byte**
image with the same numerical result and an in-program DBG1 cycle interval.
Its two-run model and [guarded bulk board candidate](COMPILER_PATCH_K768_RAW_STRIP_PROFILED_BOARD_RUNNER.md)
are prepared separately. The original single-flag image and its hash above
remain unchanged.
