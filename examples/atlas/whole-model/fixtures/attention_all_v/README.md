# Resident source V for every head-0 key

The pinned pretrained SmolVLA flow has 113 VLM prefix keys and 50 expert
keys. `capture_v_projection_all_keys.py` hooks both bias-free `v_proj`
modules, checks their first 64 output columns against the pinned full-head
PV operand, and checks the first 32 prefix rows and columns byte-for-byte
against the earlier V0 capture. TorchAO's Atlas-admitted MXU0 FP8 codes are
activation/weight **121/118** for K960 prefix and **122/116** for K720
expert. The attention V output code is **121**. The capture is source
evidence; it is not a board execution.

`build_v_projection_all_keys_virtual.py` emits six Merlin virtual programs.
Each performs complete source K reduction with MXU0, restores BF16 scale on
the VPU, packs to FP8, and uses XLU transpose to write the exact resident
`v{output}_{block}` slots consumed by the existing attention image. V3
combines prefix rows 96–112 and expert rows 113–127 on the VPU; V5 pads
keys 163–191 with zero. All other V slots begin as sentinels. The host
uploads only captured immutable BF16 activations and FP8 weights between
halted images. Q, K, V, P, and PV numerical intermediates remain in VMEM.
No image uses DMA or DRAM. Every image is below the 64 KiB bringup IMEM
bound and all slots fit in the 1 MiB VMEM address space.

The [connected receipt](connected_receipt.json) records a **15-image** chain
on one pinned `npu_model` Core: the earlier V0 verification image, Q,
K0–K5, V0–V5, then full-key masked attention. The earlier V0 image is
deliberately redundant as a byte-exact source bridge; its 4,684 cycles
are included in the chain total. The two randomized model seeds reproduce
the exact same full 1 MiB VMEM image after each phase. For each phase,
1,046,528 bytes outside the compiler's private 2 KiB PACK scratch match
an independently built state. Each V tile exactly matches the independent
ordered BF16 MXU0, scale, FP8 pack and transpose oracle, and PV matches
the independent integer MXU1 oracle.

| New V phase | Source keys | Image bytes | Model cycles | MXU0 busy | VPU busy |
| --- | --- | ---: | ---: | ---: | ---: |
| V0 | Prefix 0–31 | 6,372 | 9,640 | 82.97% | 86.91% |
| V1 | Prefix 32–63 | 6,372 | 9,640 | 82.97% | 86.91% |
| V2 | Prefix 64–95 | 6,372 | 9,640 | 82.97% | 86.91% |
| V3 | Prefix 96–112, expert 113–127 | 11,140 | 16,688 | 84.44% | 89.23% |
| V4 | Expert 128–159 | 4,976 | 7,722 | 79.82% | 84.38% |
| V5 | Expert 160–162 | 4,980 | 7,722 | 79.82% | 84.38% |

The new V phases take **61,052 model cycles**, with upload and image
replacement time excluded. The complete 15-image chain takes **141,972
model cycles**. Attention output differs by at most **0.004794** from the
quantized FP32 oracle and **0.026634** from source FP32; this is an
arithmetic diagnostic, not downstream accuracy evidence. The probability
mask, zero tail and FP8 pack are independently checked, but the BF16
softmax probabilities do **not** have a bit-exact independent oracle.

This remains the **first 32 expert query rows of head 0**. The other 18
query rows are a separate invocation. No physical board was used.

All six virtual V programs also compile independently through Merlin's
single `--atlas-bringup-no-dram` flag with a source-bound receipt. Every
[one-flag binary](v3.bin) has the same SHA as its image in the connected
model run; the `v0`–`v5` `.compile_receipt.json` files record the per-block
proofs. No generic source-side FP8 round trip or DRAM fallback is used.

To reproduce the connected model run, execute
`bash examples/atlas/whole-model/run_all_v_connected.sh` from the Merlin
checkout. Override `PRIMARY_TASK`, `MODEL_ROOT`, `PYTHON_BIN`, `ATLAS_BIN`,
`ATLAS_SOURCE`, `HEAD_CAPTURE` or `OUT_DIR` when the pinned checkout paths
differ. The runner regenerates and verifies the virtual sources, checks
the registered 19-pass compiler pipeline and selected RTL, compiles all
images with `--atlas-compile=program-size-limit-bytes=65536`, verifies the
machine stream and timing, and checks two same-Core model seeds. The
[pinned target](connected_target.bin) is compared byte-for-byte on replay.
