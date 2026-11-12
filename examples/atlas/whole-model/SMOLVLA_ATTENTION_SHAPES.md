# Pretrained SmolVLA expert-attention shape check

The source-bound [first-case inventory](../../../../model2mlir/workloads/smolvla/first_cases.json)
records 15 heads with Q=50, K=163, and D=64 in the expert attention. The
shape compiler checks this typed geometry, then compiles three **separate**
diagnostic bodies: per-head QK (50×163×64), per-head PV (50×64×163), and one
unmasked bounded BF16 softmax row of 163 columns. The captured graph records
eight calls to each attention matrix operation; those structural counts are
carried into the receipt.

The [shape receipt](evidence/smolvla-expert-attention-shapes-v1.json) records
one 576-byte image for QK and one for PV, each with a single launch and a
per-launch footprint of 40,960 and 32,768 bytes respectively. The softmax
row compiles to a 3,948-byte image across six column tiles. All images are
under the conservative 64 KiB instruction size limit, but their current
programs use the external device I/O window. Compilation does not establish
quantized source accuracy, a connected attention layer, device-resident
intermediates, model cycles, or board readiness.

To reproduce, build a source-matched Merlin native snapshot, then run
`compile_smolvla_attention_shapes.py` with the committed first-case JSON,
snapshot, Atlas source, matching `atlas-opt`/`atlas-emit` directory, and a
fresh output directory. The script verifies the source QK/PV types before
compiling and writes its own `receipt.json` with the input file hash.
