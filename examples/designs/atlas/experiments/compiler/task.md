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

Use the same image for arbitrary admissible input bytes. Leave the 32 bytes on either side of the output untouched. Choose the instruction sequence, VMEM allocation, registers, DMA transfers and waits, vector loads and stores, MXU0 execution, synchronization, result writeback and normal halt. Consult the design, generated dialect verifiers and available hardware facts.

Implement `ABI = "atlas.mxu0.dram"` and `emit(text, out)` in the last conversion. Encode its final ISA stream into little-endian 32-bit words and return the relative `.bin` path. The starter records stages, passes and the image digest. The trusted evaluator independently encodes the ISA and executes the unchanged image in Penguin with public and fresh operands.

## Scheduling the selected hardware

The scalar core issues in order. Result readiness is the compiler's responsibility. Read `config.py` for capacities, `isa.py` for encodings, register groups and control flow, and `sw.py` for address units and mapping stages. Use `circt_show` for RTL storage ports, hierarchy and operand slices. These structural facts leave inter-instruction issue gaps unresolved.

For the pinned 32-row configuration, the following are timing bounds and obligations for constructing a schedule. Cycles are relative to the producer's issue. Penguin models row streams and separately checks register, bank and execution-port conflicts.

| Resource | Scheduling information |
| --- | --- |
| Tensor LSU | VLOAD reads VMEM and VSTORE reads an MREG over cycles 1–32. Their destination writes occupy cycles 3–34 in Penguin. The RTL also holds each same-direction engine busy through drain. A tensor covers 1 KiB aligned within one VMEM bank. |
| MREG | Registers `i` and `i + 32` share a physical bank. Allow at most one read and one write per bank per cycle and respect dependencies on pending rows. BF16 readout uses an even register and its successor. Each register supplies one 32×16 plane in DRAM as defined above. |
| MXU0 | Activation rows use the compute read port over cycles 0–31. The first accumulator row is written at cycle 63 in Penguin and the remaining 31 follow in order. Weight columns stream in and stay live through their last use. Track the two weight slots and the two accumulator banks independently. A free bank alone does not imply an available read port or tracker. |
| DMA | Host addresses and lengths are in bytes. DMA and vector base registers address VMEM in 4-byte words. Transfers must use aligned 32-byte beats within the 4 KiB command limit. A channel wait releases its earlier transfer. Keep its buffer and command-ring slot live until completion, including the last output store. |
| Scalar control | DELAY holds issue for its unsigned cycle immediate after its own issue. A branch has one delay-slot instruction and redirects in instruction words. Keep control transfers out of the slot. ECALL and EBREAK halt the scalar core without draining DMA. The IMEM limit is 128 KiB of 32-bit words. |

The row timings above come from Penguin `bb2d5cdf` (`hardware/lsu.rs` and `hardware/mxu.rs`). The RTL constraints come from Atlas `0079c054` (`ScalarCore.scala`, `LSU.scala`, `MregParams.scala`, `SystolicArraySequencer.scala` and `DMA.scala`). The model can permit some issue gaps before the RTL sequencer is ready. Timing qualification requires the pinned SoC.

During the round, run the starter tests and call `oot_check_public` from the compiler workspace. It compiles the current conversions in the grading sandbox, re-encodes their ISA and checks the public operands in Penguin. Its verdict includes schedule diagnostics and the numerical result. Recheck after changing the compiler. The submission grader also uses fresh private operands.
