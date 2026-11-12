# Source-bound N128 pack and weight-reuse ablations

These five programs compute the same pinned pretrained SmolVLA gate slice:
`M=50` (padded to 64), `N=128`, `K=720`. The source fixture supplies distinct
weight tiles and E8M0 FP8 capture (activation code 122, weight code 116).
Merlin's single
`--atlas-bringup-no-dram` mode invokes the registered Atlas-MLIR pipeline;
the emitter supplies semantic virtual IR, not machine instructions. Every
program is below the 64 KiB practical IMEM limit, uses the 1 MiB VMEM without
DRAM or DMA, and produces bit-identical eight BF16 output tiles in two seeded
RTL-numeric `npu_model` replays. No physical timing is claimed here.

This fixture predates the separately captured full ten-step quantized session.
Its gate scale codes differ from that session's selected `[121, 115]` pair, so
these program/input/output hashes are **schedule ablation evidence only** for
that future session. A new source-bound fixture and oracle are required before
using a case in the full action-chunk estimate.

| One-flag workload suffix after `smolvla-gate-m50n128-mixed-group2-` | Activation source | Weight loads across M | Model cycles | Useful MAC/cycle, both MXUs | Useful nominal peak per MXU | Program bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `k720` | BF16, packed on Atlas | repeated | 20,117 | 229.06 | 11.18% | 11,400 |
| `prepacked-k720` | captured FP8, diagnostic | repeated | 14,066 | 327.60 | 16.00% | 6,612 |
| `weight-reuse-k720` | BF16, packed on Atlas | once | 101,713 | 45.30 | 2.21% | 22,040 |
| `mixed-group1-weight-reuse-k720`¹ | BF16, packed on Atlas | once | 26,825 | 171.78 | 8.39% | 15,856 |
| `weight-reuse-prepacked-k720` | captured FP8, diagnostic | once | 9,220 | 499.78 | 24.40% | 4,948 |

¹ Full workload name: `smolvla-gate-m50n128-mixed-group1-weight-reuse-k720`.

Useful MACs count only the 50 valid M rows: 2,304,000 for each MXU. The
nominal 1,024 MAC/cycle denominator is a structural 32×32×32 tile every 32
cycles, not a calibrated physical MXU1 peak. Engine busy duty is separately
recorded in each model receipt; it must not be read as productive utilization.
The measurement window is the complete model program through drained ECALL.
The model's VMEM-only timing path has its own `memory_path_id`; it is distinct
from the board path and from FireSim's requested DDR3 path.

The two FP8-input cases isolate compute scheduling from activation packing.
They are diagnostics because a chained BF16 layer still needs its activation
packed on Atlas. The on-device-pack weight-reuse attempt lowered 276 MXU
pushes to 96, but keeping both packed M tiles live caused Atlas-MLIR to emit
88 scalar pack-helper branches and 704 scalar stores. It retired 81,893
instructions and became slower. The prepacked weight-reuse control emitted
no scalar pack-helper branch and shows that weight reuse itself is useful.
One N tile per group leaves an accumulator available for native PACK relayout
and removes the scalar helper, but repeats activation packing four times; it
takes 26,825 cycles and keeps the VPU busy for 94.15% of them. The next
compiler change should bound packed-value live ranges or keep them resident
in VMEM while retaining the native VPU pack path. The physical-board
candidate remains the faster on-device-pack grouped baseline until that
change passes exact-output and two-seed model checks.

To reproduce a compiled case, set the pinned Atlas compiler binary/source
paths, then run:

```bash
python -m merlin.compile_cli --atlas-bringup-no-dram \
  --workload smolvla-gate-m50n128-mixed-group2-k720 \
  --bringup-compiler-bin "$ATLAS_BIN" \
  --bringup-compiler-source "$ATLAS_SOURCE" \
  --output "$FRESH_OUTPUT" --json
```

Replace the workload suffix using the table, or use the full name in footnote
1. The committed fixture folders
include exact source, compiler, program, and model receipts; the model
profiler checks source capture hashes, compiler/RTL identity, program hash,
both random-init seeds, all eight target-oracle outputs, and the protected
VMEM bytes. The model receipt includes prelaunch full-VMEM SHA for paired
board or FireSim comparison. These diagnostic runs do not establish a
70–80% productive peak result.
