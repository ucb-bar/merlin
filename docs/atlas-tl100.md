# Atlas on Penguin26 TL100

The shared FireSim image emulates the tapeout configuration and the bring-up FPGA together. The 500 MHz guest has no direct DRAM port. Guest traffic traverses 32-bit serial TileLink to the 100 MHz bring-up side and its FASED DDR3 model. The routed F2 bitstream runs at 30 MHz. The chip's UART and UART-TSI completion use the CHIP platform and its `tohost` convention. [Image, driver, and smoke instructions](../examples/designs/atlas/sims/README.md)

## From export to a checked ELF

The active migration branches retain Nicolas Reed's original Merlin, Atlas and model2MLIR commits. The standalone `atlascc` integration pins Merlin at `8d83ef009`, Atlas at `59b2a933`, and model2MLIR at `0a1cf419`. The atlascc follow-up `113e38a` resolves those pins from the upstream repositories. The full TL100 TinyLlama deployment used the active Merlin, Atlas and model2MLIR worktrees, including the CPU reduction fixes.

| Step | Code owner | Artifacts to inspect |
| --- | --- | --- |
| Export | Atlas TorchAO applies the admitted FP8 pack and exponent policy to a fixed-shape PyTorch program. It records operand roles, axis reductions, and state in the saved export. | Model archive, policy, PT2, source verification |
| Capture | model2MLIR opens the saved program, applies the source decompositions, and emits a typed tensor program with the Atlas source ops and lifted argument identities. | `capture/bundle/bundle.json`, per-program `model.mlir` |
| Partition | Merlin admits the typed program and selects legal interface forms. Atlas binds source intrinsics. Merlin assembles ordered host/device regions from SSA edges, computes their ABI, and emits the static driver with reusable workspace. | `compiled/mixed/program.json`, `compiled/oot/tile-*/lowered/tile/placement.json` |
| Lower host | Merlin outlines each region with read-only input buffers. Atlas's static host profile bufferizes it and expands BF16 arithmetic through FP32. Merlin places fixed temporaries in a caller-owned workspace that sequential regions reuse, then lowers to LLVM dialect and assembles RV64 objects. | `compiled/host-*/source.mlir`, `host.buffers.mlir`, `host.llvm.mlir`, `compile.json` |
| Lower device | Atlas compiles the selected bound tile. It emits the instruction image and a typed memory ABI used by the application callback. | `compiled/oot/tile-*/compiled/compile.json`, `tile.mlir`, `machine.mlir`, `program.bin`, `abi.json` |
| Assemble and check | The native link binds Merlin's driver, compiled leaves and Atlas images to CHIP startup and DDR. The independent exactness gate runs both the application and a mutation. The final ELF passes memory, stack, and instruction checks before packaging. | `objects/sections.json`, `check.json`, `link.json`, `kit/` |
| Execute and measure | FireSim uses the scoped HWDB entry and matching driver. The linked guest runs over serial-TL, reads the tile PMU, reports output hashes, and exits through `tohost`. | Raw UART, observed AGFI and hardware configuration, output hashes, and PMU events |

For the K32 package, the recorded device pass sequence is:

```text
convert-merlin-input-to-atlas-tile
lower-atlas-tile-to-virtual
reuse-atlas-immutable-weights
atlas-compile-unscheduled
convert-atlas-to-llvm
```

The first pass preserves the typed operand and result edges. The virtual program establishes transfers and compute operations. The reuse pass may reuse a weight load only with the required alias and lifetime evidence. The machine pipeline allocates resources and enforces waits before producing the image. The host driver executes each partition in dependency order and makes results available to the next reader.

## TinyLlama case

The captured workload has 22 decoder layers. Prefill consumes a 32-token prompt, then decode consumes one token and the KV cache written by prefill. Both phases quantize activations dynamically. A linear uses one exponent per tensor. Attention uses one exponent per head matrix, reduced over its final two dimensions. For a finite, positive BF16 maximum $a$, the reference exponent is $s=\lfloor\log_2(a)\rfloor-8$. An all-zero maximum gives $s=0$. The pack emits E4M3 codes and signed exponents. QK and PV preserve ascending K32 order and restore the sum of the two operand exponents and any captured PV shift to an FP32 result. The exported MLIR specifies the surrounding BF16 casts, masking, and softmax.

The functional NPU replay verified both phases against an independent checkpoint evaluator. The native application composes the two typed programs before partitioning. Prefill updates 44 K/V tensors with static slice writes. Decode reads those live tensors, consumes the captured next token, and updates one cache slot. The compiler shares 355 immutable arguments across the two phases and emits one driver with 925 host regions and 396 accelerator dispatches. Its public results include the logits and full K/V cache after each phase.

The pinned Golden Gate build reports 16 GiB of backed guest DRAM at `0x80000000`. The TL100 deployment profile limits placement to the intersection of that backing and the current Atlas compiler's 32-bit device address range. The composed application places 1.23 GB of immutable weights in this range. The measured host image with shared workspace occupies 533,952 bytes including its stack reservation. The application backing occupies 1,386,510,592 bytes before instruction images. The sizing ELF passed load-span and stack validation. [Native sizing evidence](../out/experiments/atlas/tl100/tinyllama-cpu-order/paired/sizing-audit.json)

The original host lowering summed the first RMSNorm left to right and differed from the source on 55 BF16 words before the first FP8 pack. model2MLIR now expresses the qualified PyTorch CPU's interleaved FP32 mean in the tensor program. After that fix, both full K/V caches matched. The remaining six logits words per phase came from the final BF16 projection. model2MLIR preserves the qualified oneDNN kernel's high-element-first pair order and 512-element FP32 partial sums. [RMSNorm comparison](../out/experiments/atlas/tl100/tinyllama-cpu-order/first-rmsnorm.json) · [Compiled head comparison](../out/experiments/atlas/tl100/tinyllama-cpu-order/logit-diagnostic/compiled-head.json)

The native application matched all 90 outputs after 35,904 tile launches in the functional NPU model. A one-byte input mutation caused an output mismatch with the same application, instruction images, and frozen reference. The standard deployment command repeated both checks and produced a sealed TL100 kit with positive and negative ELFs. [Deployment status](../out/experiments/atlas/tl100/tinyllama-cpu-order/f2-deployment/deploy-status.json) · [Bound exactness receipt](../out/experiments/atlas/tl100/tinyllama-cpu-order/f2-deployment/check.json) · [ELF link record](../out/experiments/atlas/tl100/tinyllama-cpu-order/f2-deployment/link.json)

The full-model FireSim run uses a separate run farm and a one-hour wall-clock
watchdog. The manager checks the transferred ELF digest before launch. The
UART output check and PMU receipt are published alongside the raw run logs.
[Full-model FireSim artifacts](../out/experiments/atlas/tl100/tinyllama-cpu-order/f2-run/)

## Review evidence

An isolated FireSim run on `agfi-01801609946571cda` passed UART boot and `tohost` completion, the PMU self-check, and Merlin's K32 reference hash check. The archived FP8 reproducer returned its expected 708 mismatching words. K32 recorded 314,635 guest cycles, 34 MXU1 compute cycles, and 2,048 bytes in each DMA direction. The checker authenticated the ELF, the image identity, and all 228 PMU entries. FireSim reported 409,584,258 target cycles and 27.5 seconds of FPGA run time including boot and result reporting. [K32 receipt and raw logs](../out/experiments/atlas/tl100/f2-smoke/)

The follow-up CPU probe wrote and read distinct patterns at `0x84000000`, `0xc4000000`, and `0xf0000000` after cache eviction. These points establish CPU access above the previous 1 GiB software limit. The same run verified Merlin's K64 reference hash and all PMU entries. K64 recorded 456,002 guest cycles, 68 MXU1 compute cycles, 4,096 DMA read bytes, and 2,048 DMA write bytes. [DDR probe and K64 receipt](../out/experiments/atlas/tl100/f2-ddr-k64/)
