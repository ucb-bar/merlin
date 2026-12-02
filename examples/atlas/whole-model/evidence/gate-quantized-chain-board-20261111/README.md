# Physical quantized-chain N128 gate schedule comparison

Sophia Lake SoC executed two independently restored compiler-generated
versions of the same SmolVLA expert gate tile. The activation comes from the
fully TorchAO-quantized source chain at the first flow step. This is one gate
slice, not a full MLP or full action chunk. Both packages use the one-flag
Atlas no-DRAM compiler mode and contain no DMA instructions. Their exact
1 MiB staged VMEM SHA256 is
`a3fe219912a6f1f156f4b286a202beeff9493af3ebdf65fe58a9a782e2e233ef`;
their verified full 1 MiB output SHA256 is
`0d777092091488eb5b309babb3c05a8855d431275f28cb2ed7a37c05fb987e27`.

| Schedule | Program SHA256 | IMEM bytes | Board DBG1 cycles | Board C01 instructions |
| --- | --- | ---: | ---: | ---: |
| Baseline | `c4df9e3d247660c141726ae31398a0fbcdfeaaed1ae079f059b1f87c8598c5af` | 11,424 | 20,116 | 2,855 |
| VPU PACK lookahead | `e633b05924eba61f16077bca02e4ad6e1310243654d9c92b293c674d03978f52` | 11,792 | 18,948 | 2,947 |

Each physical counter pair equals the corresponding two-seed npu-model
receipt. The lookahead schedule saved **1,168 DBG1 cycles (5.81%)** at the same
input, output, memory path, and measurement window. The
[aggregate](aggregate.json) reports a 1.0616x speedup and retains separate
configuration IDs for the alternative schedules. Its `full_chunk_*` fields
are null because the [workload](workload.json) is diagnostic.

Each episode backed up the original 1 MiB VMEM and overwritten IMEM, checked
the model output across the entire 1 MiB, restored and verified both memories
against the backup hashes, and resumed the host. The
[restore evidence](restore-evidence.json) includes backup bytes, hashes,
timings, host identity, JTAG presence, and raw OpenOCD log hashes. The
[baseline](baseline-receipt.json) and [lookahead](lookahead-receipt.json)
receipts include the exact program/input/output hashes, counters, and JTAG
transfer timings; each [episode receipt](baseline-episode.json) and
[package manifest](baseline-manifest.json) is preserved, with corresponding
lookahead files alongside them. Raw logs remain in the managed board task's
`.tmp` folder under the basenames in `restore-evidence.json`.

The model state pair and two-seed receipts were committed by the compiler
workstream in Merlin `afb36d1ec`; the guarded package and runner changes are
Merlin `7a65b4a37` on this board task branch. Debug transfers and 1 MiB
initialization are not inference transfers (`inference_transfer_qualified` is
false). The board reports DBG1/C01 but no physical per-unit MXU/VPU busy
counter in this route, so no physical per-unit utilization is inferred here.
