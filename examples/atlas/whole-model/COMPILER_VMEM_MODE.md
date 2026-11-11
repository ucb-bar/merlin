# Merlin and Atlas-MLIR VMEM-only compiler path

The source-derived gate, patch, and attention model programs in this task are
hand-scheduled Atlas **machine** IR. Their exact outputs, quantization
oracles, VMEM layouts, and counters are useful reference cases, but they do
not prove that Merlin and Atlas-MLIR compiled the SmolVLA operations. The
one-site TorchAO gate32 bridge verifies a selected Merlin request and binds
it to a reviewed machine template; it also is not general virtual lowering.

## Current compiler boundary

Atlas-MLIR's registered `--atlas-compile` pipeline expects `func.func`
containing `atlas.virtual_*` values. It runs MXU state spilling, virtual
verification, boundary conversion, virtual scheduling, spilling and register
allocation, machine lowering, machine scheduling, and timing verification.
The current virtual boundary ops are DRAM-based: the boundary conversion
pass creates virtual DMA operations and the direct lowerer also emits DMA for
`virtual_input_*` and `virtual_output_bf16`. The existing full-shape native
diagnostics therefore cannot serve this board's no-DRAM execution path.

`--schedule-atlas-stream` can optimize an **untimed physical stream**, but
that is only the last machine scheduling stage. On a source-derived N64 K720
gate reference it reduced exact modeled runtime from 4,845 to 3,548 cycles
after removing hand delays. It does not supply virtual allocation, boundary
placement, or general graph lowering. It rejected the existing timed input
until delays were removed. A six-key attention scheduler candidate passed
machine and timing verification but failed to halt in the pinned model, so it
is not a qualified replacement.

## Required resident VMEM mode

The intended user entry point is one Merlin compile flag,
`--atlas-bringup-no-dram`. It selects the pinned Sophia Lake bringup target,
the selected RTL, a 1 MiB VMEM limit, a 64 KiB practical IMEM limit, and the
Atlas virtual `atlas.resident_vmem` mode together. The flag must reject
unsupported layouts or operations without falling back to a DRAM program.
The build receipt must record this selection so the mode is reviewable.

The selected compiler mode must take a source-derived Merlin semantic graph,
emit Atlas virtual IR, and run the registered optimized `--atlas-compile`
pipeline. Its input and output values must live in checked, preinitialized or
writeable VMEM regions, with no DRAM access and no DMA instruction. The mode
must prove that pinned buffers, compiler scratch, spills, PACK relayout
scratch, and guards fit without aliasing inside the conservative 1 MiB VMEM
window. It must reject an unproved layout before emission. Immutable FP8
weights may be loaded between phases; no numerical intermediate may return
to the host.

The first executable acceptance case is the pinned pretrained gate32 K32
TorchAO capture with explicit E8M0 codes and selected Atlas arithmetic. It
must travel through Model2MLIR → Merlin's recognized graph and precision
request → Atlas virtual IR → `--atlas-compile` → `atlas-emit`. The image must
be ≤64 KiB, contain zero DMA operations, and exactly match an independent
target arithmetic oracle and the full VMEM/guard snapshot in two pinned
`npu_model` runs. Source F32 drift must remain separately reported.

After that, extend to the distinct-panel K720 gate, full M50×N2048 three
weight phases, K2048 down projection and connected 163-key masked attention.
The hand-scheduled reference results are comparison oracles for each step,
not substitutes for that compiler proof. No physical board run is part of
the current offline work.
