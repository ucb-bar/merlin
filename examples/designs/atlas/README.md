# Atlas design description

The four files in `spec/` use the same [public format](../../../docs/design-format.md) as Gemmini: software resources, numerical policy, instructions and application requirements. No private specIR import is required. The instruction catalog contains all 99 selected encodings, and the matrix mapping records the MXU0 path and its controls.

`merlin design inspect examples/designs/atlas/spec` validates and summarizes the description. The FP8/BF16 matrix reference is not implemented by Merlin's public integer evaluator, so test generation refuses it explicitly. MXU1 arithmetic, MREG allocation, software dependency rules and platform memory visibility remain separate obligations. An instruction encoding round-trip does not qualify a schedule or a hardware implementation.

`provenance/sources.json` records the source identities and current description hashes. The earlier reference copies remain in Git history. Applicable source and dependency notices remain under `provenance/`.

## RTL facts

`merlin circt extract` lowers the elaborated FIRRTL with CIRCT, keeping the Chisel source locations. It then extracts the instruction decode, operand fields, memories and compute arrays. Each fact cites the CIRCT operation and Scala line it comes from. The values below come from a fresh elaboration of atlas-npu `0079c054` (Chisel 6.7.0), lowered with firtool 1.75.0. This is not the revision pinned by the specification.

```sh
export MERLIN_FIRTOOL=... MERLIN_CIRCT_OPT=...   # firtool and circt-opt of one CIRCT build
merlin circt extract --fir path/to/AtlasCore.fir --top AtlasCore --source-root / \
  --command 'AtlasCore/scalar/decoder:io_instr' --name atlas --out out/tools/circt/atlas
merlin circt show out/tools/circt/atlas command.io_instr
```

The locators in this elaboration are absolute paths without the leading `/`, hence `--source-root /`. The instruction catalog names every `ListLookup` pattern from the `BitPat` definitions in `Instructions.scala`. These cover RV32I, the VPU, the MXU push/pop/matmul operations of both MXUs, and the DMA operations. VMEM is 6 × 8192 × 256 bits (1.5 MiB). MXU0 and MXU1 are each 32 × 32 E4M3 multipliers, and the VPU has 16 lanes.

## Lifting commands from programs (CCA)

Atlas programs are hand-assembled with the atlas-npu assembler. `merlin cca lift --words` takes the words, and `--source` takes the assembly to show each instruction's source line. The scalar emulator runs Atlas's RV32I subset with its word-addressed program counter and one branch delay slot, as `spec/isa.py` defines them. The test programs `branch_delay`, `jalr_word_target` and `branch_two_positions_loop` in atlas-mlir end in the register values their comments require. Every other word is classified against the `ScalarDecoder` patterns in the RTL facts. Its scalar register operands (for `DMA.LOAD`, the local address, host address and size registers) and its other operand fields come from `spec/isa.py`, whose instruction names and encodings match the RTL's. `cca.json` adds the roles and the CSRs that act as storage.

```sh
python3 $ATLAS_NPU/baremetal/assembler.py $ATLAS_MLIR/test/examples/mxu0_k2.S --out-hex mxu0_k2.hex
merlin cca lift --words mxu0_k2.hex --source $ATLAS_MLIR/test/examples/mxu0_k2.S \
  --target examples/designs/atlas/cca.json --facts out/tools/circt/atlas --out out/tools/cca/atlas/mxu0_k2
merlin cca show out/tools/cca/atlas/mxu0_k2 --event 1
merlin cca compare out/tools/cca/atlas/mxu0_k2 out/tools/cca/atlas/mxu1_k2
```

Programs run from reset: scalar registers start at zero. The debug CSRs (0xC10–0xC11) and the scale CSRs (0x860–0x87F) are storage; the cycle counter and status read as unknown. All 155 Atlas programs here (atlas-npu `baremetal/assembly` and atlas-mlir `test/examples`) lift to their halt, or to a branch on data the emulator cannot know. That data is either from memory the program did not write (filled by DMA or an engine) or from the cycle counter.

Compiled kernels lift the same way. atlas-mlir lowers a virtual-SSA kernel to machine IR, and `atlas-emit` prints its words:

```sh
atlas-opt --lower-atlas-virtual-to-machine $ATLAS_MLIR/test/examples/virtual_fp8_two_layer_mlp_bias.mlir -o mlp.mlir
atlas-emit mlp.mlir > mlp.hex
merlin cca lift --words mlp.hex --target examples/designs/atlas/cca.json --facts out/tools/circt/atlas --out out/tools/cca/atlas/mlp
```

All 56 atlas-mlir kernels that compile to words also lift to their halt, or to a branch on DMA-filled memory. Those kernels are `test/examples/*.mlir` and the handoff MLP and attention tiles; the virtual ones are lowered first. Kernels without a halt run past their last instruction. That set covers the 32×32 MLP and attention tiles and the FP8 two-layer MLP with bias.

Each register operand of a command (for example the local address, host address and size of `DMA_LOAD_ANY`) is linked to the RTL slices reading its register index, such as `io_instr[19:15]`.
