# Atlas MXU0 compiler

Implement the two empty xDSL conversions in this OOT for one ordered FP8 matrix product. Read the exported design in `$DESIGN` and the captured program and discovery report in `$PUBLIC`. The source accepts logical row-major A[M,K] and B[K,N] with M=N=K=32. Recognize the actual recurrence and emit typed `atlas_tile` IR, then a complete, verified `atlas_isa` stream. Reject unsupported inputs explicitly.

Load FP8 E4M3 operands and start each dot at positive zero. Preserve increasing K and round the accumulated sum to BF16 nearest-even at each step. The source widens the final BF16 exactly to FP32. The ABI returns the upper 16 bits of each FP32 word.

## Device ABI

The public capture also includes `dispatch-search.json` and `selected-plan.json`.
These describe the virtual sites and cover for this source and its public inputs.
The compile command receives this same `program.mlir` as its input. Use the
virtual choices as guidance. Check applicability on the source and design, and
allocate registers, schedule transfers and emit the device instructions in the OOT.

| DRAM address | Bytes | Contents |
| --- | ---: | --- |
| 0x90000000 | 1024 | A in row-major M,K order |
| 0x90000800 | 1024 | W = transpose(B) in row-major N,K order |
| 0x90001000 | 2048 | Little-endian BF16, two consecutive 32×16 row-major planes, columns 0–15 then 16–31 |

Use the same image for arbitrary admissible input bytes. Keep DMA inside the supplied frame. Preserve the operands, padding and 32-byte guards on either side of the output. Choose the instruction sequence, VMEM allocation, registers, DMA transfers and waits, vector loads and stores, MXU0 execution, synchronization, result writeback and normal halt. Consult the design, generated dialect verifiers and available hardware facts.

Implement `ABI = "atlas.mxu0.dram"` and `emit(text, out)` in the last conversion. Encode its final ISA stream into little-endian 32-bit words and return the relative `.bin` path. The starter records stages, passes and the image digest. The trusted evaluator independently encodes the ISA and executes the unchanged image in Penguin with public and fresh operands.
