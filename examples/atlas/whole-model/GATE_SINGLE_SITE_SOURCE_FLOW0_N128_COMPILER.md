# Single-site source-flow0 SmolVLA gate N128, compiled for no-DRAM bringup

The source fixture hooks the gate input at the first flow step of the **FP32
source model** for the pinned seed-0 SmolVLA session. TorchAO is applied to
this one gate site. It is not the activation produced after the full
302-Linear TorchAO-transformed prefix and flow chain; that input can drift.
The checkpoint is `lerobot/smolvla_base@c83c3163`, and the scale plan has
quantization ID
`d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6`.
It captures layer-0 expert gate activations and the first 128 of 2,048 output
channels at `M50×N128×K720`. The input is BF16, the activation and weight FP8
bytes use Atlas E8M0 codes 121 and 115, and the output VPU scale is 2^-18.
The fixture records source FP32 and TorchAO FP32 outputs. Its 36,000 captured
activation FP8 bytes equal the bytes independently packed from the BF16 input
with Atlas code 121. The on-device pack remains in the compiled program.

Merlin's one mode flag and the registered Atlas-MLIR pipeline compile the
source-bound semantic virtual request:

```bash
python -m merlin.compile_cli --atlas-bringup-no-dram \
  --workload smolvla-session-gate-m50n128-mixed-group2-k720 \
  --bringup-compiler-bin "$ATLAS_BIN" \
  --bringup-compiler-source "$ATLAS_SOURCE" \
  --output "$FRESH_OUTPUT" --json
```

The result is an 11,400-byte program with 184 useful matmul instructions and
zero DMA instructions. It uses 1 MiB VMEM and fits the practical 64 KiB IMEM
limit. Program SHA256:
`69bbcb1ae92657410a23ca6c97c6429511cf4aa6ee07fdbd22e48419d93edd0e`.
The compiler-owned, two-seed RTL-numeric `npu_model` replay checks all eight
BF16 output tiles against independent MXU0/MXU1 ordered arithmetic and checks
all protected VMEM bytes. Its staged prelaunch full-VMEM SHA256 is
`60e41a11e5306acfe2a12e6681b9dab64e958e8989f4ad9e41637fd4d765f8f3`.
The paired `--bringup-profile-kernel-cycles` program is 11,424 bytes, SHA256
`c4df9e3d247660c141726ae31398a0fbcdfeaaed1ae079f059b1f87c8598c5af`.
It retains the same staged input and exact eight outputs. The model reports
**20,116 DBG1/C11 target cycles** for that program under measurement window
`atlas.dbg1_c00_delta32.v1`, versus 20,123 full start-to-drained-ECALL
cycles. Its busy histogram uses the full 20,123-cycle window. These two
windows must not be combined when comparing model, board, or FireSim timings.

| Model measure | Result |
| --- | ---: |
| Full program cycles through drained ECALL | 20,117 |
| Retired instructions | 2,849 |
| Valid useful MACs, both MXUs | 4,608,000 |
| Valid useful MACs per cycle, both MXUs | 229.06 |
| Valid useful fraction of nominal 1,024 MAC/cycle, each MXU | 11.18% |
| MXU0 / MXU1 / VPU engine busy duty | 75.02% / 31.75% / 63.45% |
| Source FP32 mean absolute error | 0.018864 |
| TorchAO FP32 mean absolute error | 0.007861 |

The table's 20,117 cycles and busy duty refer to the unprofiled program's
full execution window. The profile-enabled program yields 229.07 useful
MAC/cycle and 11.185% nominal productive peak per MXU over DBG1/C11.

Busy duty and useful MAC throughput are distinct. The nominal peak is a
structural 32×32×32 tile every 32 cycles, not a calibrated physical MXU1
peak. These timings use the pinned npu-model VMEM-only path and are **not**
physical board or FireSim DDR3 measurements. The fixture is one gate slice
from one source-model flow step, not an entire quantized layer or action
chunk. It does not meet the desired 70–80%
productive peak target. A physical run must compare exact binary, staged
full-VMEM input, output hashes, and the DBG1 target-cycle window before
calibrating this model estimate.

The earlier [N128 ablation](GATE_N128_PACK_WEIGHT_REUSE.md) uses scale codes
122 and 116 and remains separate schedule evidence. The source-captured full
session also has a 4,628,480-byte FP32 prefix KV state; even a one-byte-per-
element representation is 1,157,120 bytes and exceeds the entire 1 MiB VMEM.
Any full action-chunk run must stream that state and account for transfers.
