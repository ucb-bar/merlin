# True-chain gate pack and accumulator scheduling attribution

The fully TorchAO-quantized-chain first-flow-step gate slice has source shape
M50×N128×K720. Its compiler-generated no-DRAM program issues 184 MXU tile
matmuls. At 32³ MACs per tile, these represent 6,029,312 issued tile MAC
positions; 4,608,000 positions belong to valid M rows and K elements, so
padding retains 76.43% of issued positions. This is distinct from the
11.185% **source-useful MACs per nominal MXU peak cycle** observed across
the whole DBG1 interval. The denominator is structural 1,024 MAC/cycle per
MXU, not a calibrated physical throughput.

| Source-equivalent compiler schedule | DBG1 cycles | Instret | VPU PACK instructions | VLOAD / VSTORE | MXU push / matmul / pop | Nominal useful peak per MXU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N2 groups, on-device BF16 pack | **20,116** | 2,855 | 184 | 368 / 16 | 276 / 184 / 100 | **11.185%** |
| N2 groups, next-panel VPU pack lookahead | **18,948** | 2,947 | 184 | 368 / 16 | 276 / 184 / 100 | **11.875%** |
| N4 group, on-device BF16 pack | 56,618 | 41,885 | Fewer packs, heavy scalar relayout | — | 184 matmuls | 3.974% |
| N2 groups, resident FP8 pack cache | 26,516 | 2,711 | 92 | 368 / 62 | 230 / 184 / 54 | 8.485% |

The baseline packs 92 BF16 activation tiles: 2 M blocks × 23 K panels ×
2 N groups. Each tile takes two VPU PACK instructions. Only 46 M×K tiles
are unique. The proposed resident cache packs each unique tile once, stores
23 FP8 tiles in compiler-managed VMEM scratch per M block, then restores
them for each N group. It preserves the same semantic kernel request and
exact output hashes, uses no host FP8 staging, and keeps the N2 accumulator
schedule. Its 46 extra VMEM stores and scratch restores increase scheduled
waits despite eliminating 92 PACK instructions. The generated program has
23,810 explicit delay cycles versus 17,266 in the baseline; these waits
include load-path, register-readiness, MXU weight-push, and VMEM-bank
hazards, and should not be interpreted as independent additive stalls.
The model's full protected VMEM and resident cache bytes passed exact checks
for both initialization seeds.

One further bounded compiler schedule moves the next K panel's independent
BF16 restore and VPU PACK immediately after the current panel's first MXU
update, while preserving the two-accumulator group and every input/output
byte. It passes the exact two-seed RTL-numeric/full-VMEM model gate and
improves DBG1 by 1,168 cycles (5.81%). The program remains 11,792 bytes,
zero DMA, and under 64 KiB IMEM. Its explicit delay total falls from 17,266
to 16,006 cycles, with the same 184 tile matmuls and 184 VPU PACK
instructions. This is a schedule improvement within the complete optimized
Atlas-MLIR pipeline, not a change to source quantization or an added host
operation. It is the **best source-equivalent modeled candidate** so far.
Its program SHA256 is
`e633b05924eba61f16077bca02e4ad6e1310243654d9c92b293c674d03978f52`.
The sparse host loader under
`fixtures/gate_quantized_chain_pack_lookahead_sparse_loader/` has the same
activation/weight/expected-output region hashes and addresses as the
baseline loader; only its program and model-receipt hashes differ.

The N4 schedule was a separate bounded control: it packs once per M×K
tile without a scratch cache, but holding four N accumulators across the K
loop triggers scalar relayout. Its 41,885 retired instructions and 56,618
DBG1 cycles make it unsuitable. The cache candidate also regressed, so the
lookahead N2 schedule remains the best source-equivalent program. The
host-prepacked FP8 weight-reuse control reaches 24.406% nominal per MXU but
is only a diagnostic ceiling and violates the desired on-device quantization
path. The synthetic repeated K32 panel reaches 72.55% nominal MXU0 peak
under long reuse; it is not a SmolVLA operation.

The next compiler work should reduce **VMEM restores and weight pushes per
useful matmul** while keeping at most two N accumulators live, ideally by
placing a reusable FP8 activation tile in a register across multiple N
updates or by scheduling a packed tile across groups with explicit
accumulator save/restore. It must be tested against this exact source fixture
and two-seed numerical/full-memory checks before it replaces the baseline.
No board or FireSim DDR3 utilization is inferred from these VMEM-only model
results.
