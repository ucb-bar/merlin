# Quantized-chain SmolVLA gate N128, compiled for no-DRAM bringup

This fixture hooks expert layer-0 gate during the first flow step **after**
the full 302-Linear TorchAO-transformed prefix and flow computation. It is
bound to checkpoint `lerobot/smolvla_base@c83c3163`, quantization ID
`d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6`,
and quantized prefix-cache SHA256
`7c72e5714aa05933793c03d2d1393906ac79fed172c9fec0d8017afe8c852fbf`.
It contains `M50×N128×K720`, the first 128 of 2,048 gate output channels.
The input is BF16, with Atlas E8M0 activation/weight codes 121/115. An
independent Atlas BF16 pack check matched all 36,000 captured activation FP8
bytes. The corresponding source-model single-site fixture differs in 15,720
of those bytes, so its VMEM input and output hashes cannot substitute here.

The registered Merlin `--atlas-bringup-no-dram` route emits semantic Atlas
virtual IR and runs the full Atlas-MLIR compile pipeline. Add
`--bringup-profile-kernel-cycles` for the paired board-compatible DBG1 window:

```bash
python -m merlin.compile_cli --atlas-bringup-no-dram \
  --bringup-profile-kernel-cycles \
  --workload smolvla-chain-gate-m50n128-mixed-group2-k720 \
  --bringup-compiler-bin "$ATLAS_BIN" \
  --bringup-compiler-source "$ATLAS_SOURCE" \
  --output "$FRESH_OUTPUT" --json
```

The profiled program is 11,424 bytes, with zero DMA and 184 useful matrix
updates. Its SHA256 is
`c4df9e3d247660c141726ae31398a0fbcdfeaaed1ae079f059b1f87c8598c5af`.
The same program serves the source-site case because shape and scale codes
match, but the **quantized-chain staged full-VMEM input SHA256** is
`a3fe219912a6f1f156f4b286a202beeff9493af3ebdf65fe58a9a782e2e233ef`.
Two seeded, RTL-numeric pinned `npu_model` replays matched independent MXU0
and MXU1 BF16 oracles, all eight output tiles, and every protected VMEM byte.
Every output tile hash differs from the source-site fixture; exact hashes are
in the committed model receipt.

| Model measure | Result |
| --- | ---: |
| DBG1/C11 target cycles | 20,116 |
| Full program cycles through drained ECALL | 20,123 |
| Retired instructions | 2,855 |
| Valid useful MACs, both MXUs | 4,608,000 |
| Valid useful MACs per DBG1 cycle, both MXUs | 229.07 |
| Valid nominal peak fraction per MXU | 11.185% |
| MXU0 / MXU1 / VPU full-window engine busy duty | 75.02% / 31.75% / 63.45% |
| BF16 Atlas result vs quantized-chain gate FP32 output MAE | 0.008040 |

The DBG1/C11 window is `atlas.dbg1_c00_delta32.v1`. The busy histogram uses
the wider 20,123-cycle model window. Productive fraction uses only 50 valid
M rows and a structural 1,024 MAC/cycle denominator per MXU; MXU1's physical
peak has not been calibrated. These are model predictions, not board or
FireSim DDR3 measurements. The chip's 1 MiB VMEM and practical 64 KiB IMEM
limits are met, but the full quantized prefix/flow chain has **not** run on
Atlas. In particular, the prefix KV alone exceeds 1 MiB even at one byte per
element; full action-chunk execution requires a streaming plan and transfer
accounting. This gate slice does not meet the requested 70–80% productive
utilization target.
