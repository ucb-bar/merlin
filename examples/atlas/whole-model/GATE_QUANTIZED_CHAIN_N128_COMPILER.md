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

## Bounded scheduling controls

Two additional compiler-generated, profile-enabled controls use the same
quantized-chain gate fixture and full 1 MiB VMEM guard. Both passed two seeded
RTL-numeric model replays with exact independent output oracles. The model
receipts include program, input-state, and output hashes for a later paired
board run. Their results are model predictions for the VMEM-only path.

| Control | DBG1 cycles | Retired instructions | Valid MACs / cycle | Nominal useful peak fraction | Interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| On-device BF16 pack, mixed MXU0/MXU1, grouped N2 | 20,116 | 2,855 | 229.07 combined | 11.185% per MXU | Representative slice |
| On-device BF16 pack, MXU0 only, grouped N2 | 22,888 | 2,891 | 201.33 | 19.66% MXU0 | Slower than mixed and numerically different because accumulation order changes |
| Host-prepacked FP8, mixed, grouped N2 with weight reuse | 9,219 | 1,242 | 499.84 combined | 24.406% per MXU | Diagnostic ceiling; host FP8 staging is not a valid no-ping-pong model path |

The MXU0-only program SHA256 is
`20eb579e42846cb2e0b7e3b91e59b811b160f3e1505444c4584308c8a33a0bd3`
and its prelaunch full-VMEM SHA256 is the representative
`a3fe219912a6f1f156f4b286a202beeff9493af3ebdf65fe58a9a782e2e233ef`.
The prepacked program SHA256 is
`284b72aac11f5deb0e3f1abff1f03a72ea2c533d00dec44ebff7a789e06c40d4`
and its prelaunch full-VMEM SHA256 is
`3093c71bd8bb2b86dcf8075feb15166b9dc243157887f56cc1c3e69652d5b1c1`.
The prepacked control narrows the gap but remains well below 70–80% and does
not qualify as a deployable SmolVLA quantization path.

## Sparse host-loader package

`fixtures/gate_quantized_chain_n128_sparse_loader/manifest.json` binds the
exact profiled program to three contiguous physical VMEM regions. The host
loader writes BF16 activations at byte address `0x84000` (94,208 bytes) and
FP8 weights at `0x9b000` (94,208 bytes), then checks the eight BF16 output
tiles as one 16,384-byte region at `0xb2000`. Each region has a SHA256 and a
little-endian word count; `program.bin` is 2,856 IMEM words. This sparse
package was exported during the same exact two-seed model replay and binds
the committed model receipt SHA. The model prelaunch full-VMEM SHA assumes a
`0xcd` fill of all 1 MiB; a sparse physical loader checks declared outputs
without claiming that full-state hash.

The matching sparse-loader memory initialization was separately replayed
with all VMEM initially zero, only the declared activation/weight regions
written, and the output region prefilled `0xcd`. Two model seeds passed exact
protected full-VMEM checks, yielded the same eight output hashes, and retained
DBG1=20,116. Its receipt is
`fixtures/gate_quantized_chain_n128_sparse_loader/sparse_zero_model_receipt.json`;
the sparse-zero prelaunch full-VMEM SHA256 is
`5995a9eebd25db514081f0ec5e69bff303a5425248dce7c1e2ba1e3a9b27840e`.

The improved two-tile-group lookahead compiler schedule is documented in
`GATE_CHAIN_PACK_SCHEDULING_ATTRIBUTION.md`. It retains the exact same staged
input and output hashes while reducing pinned-model DBG1 cycles to 18,948
(5.81% lower than this baseline). Its own sparse loader is under
`fixtures/gate_quantized_chain_pack_lookahead_sparse_loader/`.
