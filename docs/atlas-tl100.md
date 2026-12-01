# Atlas on Penguin26 TL100

The shared FireSim image emulates the tapeout configuration and the bring-up FPGA together. The 500 MHz guest has no direct DRAM port. Guest traffic traverses 32-bit serial TileLink to the 100 MHz bring-up side and its FASED DDR3 model. The routed F2 bitstream runs at 30 MHz. The chip's UART and UART-TSI completion use the CHIP platform and its `tohost` convention. [Image, driver, and smoke instructions](../examples/designs/atlas/sims/README.md)

## From export to a checked ELF

| Step | Code owner | Artifacts to inspect |
| --- | --- | --- |
| Export | Atlas TorchAO applies the admitted FP8 pack and exponent policy to a fixed-shape PyTorch program. It records operand roles, axis reductions, and state in the saved export. | Model archive, policy, PT2, source verification |
| Capture | model2MLIR opens the saved program, applies the source decompositions, and emits a typed tensor program with the Atlas source ops and lifted argument identities. | `capture/bundle/bundle.json`, per-program `model.mlir` |
| Partition | Merlin admits the typed program and selects legal interface forms. Atlas binds source intrinsics. Merlin assembles ordered host/device regions from SSA edges, computes their ABI, and emits the static driver with reusable workspace. | `compiled/mixed/program.json`, `compiled/oot/tile-*/lowered/tile/placement.json` |
| Lower host | Merlin outlines each region. Atlas's static host profile bufferizes it, expands BF16 arithmetic through FP32, and places fixed temporaries in static storage. Merlin lowers the resulting operations through loops and control flow to LLVM dialect and assembles RV64 objects. | `compiled/host-*/source.mlir`, `host.buffers.mlir`, `host.llvm.mlir`, `compile.json` |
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

The local host compilation emitted 221 RV64 host objects for each phase. The functional NPU replay verified all logits and cache values. The weight payload is 1.23 GB before code, liveness workspace, and cache, while the existing board layout declares 1 GiB. The TL100 smoke run must establish the usable guest DDR and DMA range before accepting a larger static image. Full TinyLlama ELF assembly and replay require a validated cross-phase cache binding and a legal parameter layout.

## Review evidence

The K32 TL100 package passed the independent exactness and mutation checks and the Spike plus NPU-model replay. Its simulation ELF has PMU reads disabled. Run the CHIP ELF on the verified TL100 platform for PMU and guest-cycle evidence. Collect the same counters on baseline and tuned two-block decoder sections with identical live inputs. Report MXU1 compute cycles, guest cycles, DMA bytes and stalls, launches, and simulator wall time independently. Attribute changes to the selected pass and dispatches using the compiled IR and issued images. [Local TL100 artifacts](../out/experiments/atlas/tl100/)
