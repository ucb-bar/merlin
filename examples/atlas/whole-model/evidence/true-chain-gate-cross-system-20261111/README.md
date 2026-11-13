# True-chain SmolVLA gate N128: board and FireSim

This is one diagnostic gate projection from the pinned SmolVLA checkpoint and
TorchAO quantized chain, compiled through Merlin and the full Atlas-MLIR
bringup no-DRAM pipeline. It is **not** an expert layer or action chunk.
The [workload](workload.json) has one `gate_n128` phase. Its quantization ID
is `d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6`.

| Validated scenario | Baseline DBG1 | Lookahead DBG1 | C01 baseline / lookahead | Lookahead speedup |
| --- | ---: | ---: | ---: | ---: |
| Sophia Lake physical board, resident VMEM | 20,116 | 18,948 | 2,855 / 2,947 | 1.061642× |
| FireSim metasim, resident Atlas kernel with host FASED DDR3 staging | 20,116 | 18,948 | 2,855 / 2,947 | 1.061642× |

Every board run checked its full 1 MiB output state and restored the original
VMEM/IMEM before resuming the host. Both board variants used the same full
VMEM input and produced the same full VMEM output. FireSim clean and profiled
runs each checked 4,096 output words and the on-target DBG1/C01 values.
The independent two-seed `npu_model` replays predicted both exact board
states and the same 20,116/18,948 DBG1 and 2,855/2,947 C01 pairs.
The two FireSim variants used the same sparse host-staged input and produced
the same validated output. Their program hashes differ, so each speedup is a
compiler scheduling comparison. The [aggregate](aggregate.json) validates
all four receipts and reports the two within-scenario deltas as −1,168
cycles. It intentionally leaves board-versus-FireSim cycle deltas `null`:
the board hashes full VMEM while FireSim hashes declared sparse host inputs,
and their memory paths differ.

FireSim's corrected RTL `computeBusy` histogram gives baseline MXU0/MXU1/VPU
duty of 42.99%/15.55%/62.52% and lookahead duty of
45.64%/16.51%/66.46%. The three units overlap for 13.12% and 13.47% of
their respective DBG1 windows. `computeBusy` is engine activity, not
source-useful MAC utilization. The board has no matching physical per-unit
counters. FireSim uses the Micron sg093 FASED DDR3 timing model with SHA-256
`6b8b98ee152a5e5c325a3bddc73a5ba06e484ca4ab7201442ca0f4f6164bc431`.
The DDR3 transactions here stage inputs through the host SerialTL path;
Atlas performs no direct DRAM/DMA transfer inside the resident kernel ROI.
Neither the board's debug transfer time nor this FireSim run qualifies a
streamed layer or full-action-chunk inference latency. The board receipts do
not provide a measured Atlas clock for converting target cycles to seconds.

Provenance: physical receipts and restore evidence were copied unchanged
from Merlin board task commit `c7d4ed829`; FireSim receipts and proofs were
copied unchanged from Chipyard task commit `eff81cf3`. The FireSim proofs
bind raw AutoCounter, FASED, UART, and timing evidence by SHA-256. Raw logs
remain in those managed tasks. Rebuild the aggregate from this directory:

```sh
python examples/atlas/whole-model/aggregate_measurements.py \
  --workload examples/atlas/whole-model/evidence/true-chain-gate-cross-system-20261111/workload.json \
  --receipt examples/atlas/whole-model/evidence/true-chain-gate-cross-system-20261111/board-baseline.json \
  --receipt examples/atlas/whole-model/evidence/true-chain-gate-cross-system-20261111/board-lookahead.json \
  --receipt examples/atlas/whole-model/evidence/true-chain-gate-cross-system-20261111/firesim-baseline.json \
  --receipt examples/atlas/whole-model/evidence/true-chain-gate-cross-system-20261111/firesim-lookahead.json \
  --out examples/atlas/whole-model/evidence/true-chain-gate-cross-system-20261111/aggregate.json
```
