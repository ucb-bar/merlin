# Pretrained gate32 runtime-pack stream

`generate_gate32_runtime_pack_stream.py` emits a repeated 32×32×32 pretrained
SmolVLA gate tile. Each panel packs its BF16 activation into Atlas FP8 with
E8M0 scale code 122 on the VPU, multiplies by the immutable FP8 weight on
MXU0, pops BF16, and applies the 2^-16 output scale on the VPU. The generated
program uses VMEM and MRF only: no DMA, DRAM, host intermediate, or runtime
weight reload. The TorchAO fixture and its receipt bind the source activation,
weight, packed FP8 bytes, and expected BF16 output.

The selected `overlapped_stores` schedule uses two packed activation MRF
buffers. It issues the next tile's matmul while the previous tile's VPU scale
and output stores drain. It places the next pop and pack on distinct MRF banks
and issues the following matmul only after those producers complete. VLI
constant initialization is hidden behind the initial VMEM loads. Every
VSTORE keeps its model-qualified 32-cycle spacing.

| Reused panels | Full cycles | MXU0 engine busy | VPU engine busy | Both busy | Image | VMEM window |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1,387 | 858 (61.86%) | 1,121 (80.82%) | 754 | 496 B | 19,456 B |
| 16 | 2,515 | 1,686 (67.04%) | 2,177 (86.56%) | 1,542 | 896 B | 35,840 B |
| 32 | 4,771 | 3,342 (70.05%) | 4,289 (89.90%) | 3,118 | 1,696 B | 68,608 B |

These fractions use the **complete program interval**, including setup,
stores, and drain. Engine busy is the union of in-flight commands, including
MXU push/pop and VPU pack/scale/VLI; it is not the fraction of cycles with
useful systolic MACs. The 32-panel program issues exactly 32 matmuls and
therefore performs 1,048,576 useful 32×32×32 MACs. Its independent MXU
instruction count is 65 (one weight push, 32 matmuls, 32 pops), and its VPU
instruction count is 65 (one VLI, 32 packs, 32 scales). The emitter also
reports 64 output VSTOREs and zero DMA operations.
The useful arithmetic rate is **219.8 MACs/cycle**, or **21.5%** of a nominal
1,024-MAC/cycle 32×32 array peak. This is a different metric from 70.05%
engine duty: weight push, accumulator pop, and systolic fill/drain occupy
the engine without delivering one full peak cycle of new MACs. Reusing each
packed activation across more output-channel tiles is the next path to
higher useful-MAC throughput; this repeated K32 gate probe does not measure
that larger schedule.

The [receipt](evidence/smolvla-gate32-runtime-pack-stream-model-v1.json) records
the emitted operation counts, image and source hashes, pinned model revision,
per-unit counters, full-interval fractions, and two identical model samples
for each panel count. Both repetitions use randomized initial MRF state and
compare all output panels, original input/weight VMEM, and guards byte for
byte against the pretrained fixture. Final packed activation buffers match
the TorchAO FP8 bytes. The selected [32-panel machine MLIR](gate32_runtime_pack_32_overlapped.mlir)
is committed verbatim.

This is a **pinned npu_model result only**. No physical board was used, and
hardware utilization remains unmeasured. The repeated identical tile isolates
the scheduling and quantization path; it is not a full distinct-token gate
layer or an end-to-end SmolVLA latency estimate.

## Prepared SoC runner; not executed

The [32-panel preparation](board_runners/mxu0_runtime_pack_32/preparation.json)
binds the exact fixture, model receipt, source, selected RTL, and 1,696-byte
image. The file-driven runner saves the entire **68,608-byte VMEM window plus
two guards** (17,154 words) and 424 IMEM words before staging. It reads back
BF16 source, FP8 weight, and image; polls finitely for ECALL; checks every
one of the **16,384 output words**, both guards, and cycle/instruction
counters; then stops Atlas, restores and verifies every saved VMEM/IMEM word,
and resumes the host only after identity and recovery checks pass. A failed
stop or restore leaves the host halted for manual recovery. This long JTAG
save/restore sequence should follow the smaller admitted board candidates.

The [offline verification](board_runners/mxu0_runtime_pack_32/verification.json)
regenerated the committed artifacts byte for byte and passed seven in-memory
Tcl scenarios: pass, output corruption, timeout, Atlas stop failure, VMEM
restore failure, IMEM restore failure, and wrong host identity. No USB or
JTAG was opened. Rerun `verify_gate32_runtime_pack_stream_runner.py` with the
committed gate32 fixture, Atlas source, and matching `atlas-opt`/`atlas-emit`
before the next connected-board session.
