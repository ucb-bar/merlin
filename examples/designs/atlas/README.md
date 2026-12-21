# Atlas design description

The authored [Atlas ISA](spec/isa.py) uses [its encoding declarations](spec/isa_encoding.py) to build the instruction catalog. The [standalone spec](spec/__init__.py) assembles all 99 encodings, both matrix mappings and the BF16 vector bindings. Edit the files under `spec/` and use [design export](../../../docs/design-format.md#export-a-portable-snapshot) to capture a portable snapshot.

`merlin design inspect examples/designs/atlas/spec` validates and summarizes the description. The tile dialect generator derives the FP8/BF16 MXU0 and MXU1 operations. MXU0 rounds every multiply-accumulate. MXU1 reduces 32 terms in a tree and can take a BF16 partial from the preceding tile.

Follow the [generated TorchAO hook](../../../docs/fusion-dispatch-quantization.md#generate-a-torchao-hook-before-capture) to check FP8 encoding, ordered BF16 output and virtual dispatch replay before implementing a compiler.

Use the [synthetic performance checks](experiments/compiler/README.md#synthetic-performance-checks) for selected `merlin_iface` programs, independent goldens, strict Penguin and optional AtlasCore replay. The [single MXU0 product](experiments/compiler/README.md#one-atlas-mxu0-product) covers the original pilot. [SmolVLA](experiments/compiler/README.md#smolvla-evaluation) can be evaluated on the frozen compiler.

`provenance/sources.json` records the hardware and migration sources. Merlin computes current file hashes when it loads the spec. The earlier reference copies remain in Git history. Applicable source and dependency notices remain under `provenance/`.

## Generate and run the two dialect levels

```sh
oot="$TMPDIR/atlas-oot"
merlin oot new "$oot" --target atlas --flavor xdsl --levels tile,isa --design examples/designs/atlas/spec
cd "$oot"
cmake -G Ninja -S dialect/isa -B build -DMLIR_DIR="$MLIR_DIR"
cmake --build build
build/machine-opt --encode tests/machine/stream.mlir
build/machine-opt --encode-words tests/machine/all.mlir
build/tile-opt tests/tile/mxu0_matmul.mlir
build/tile-opt tests/tile/mxu1_matmul.mlir
MACHINE_OPT="$PWD/build/machine-opt" python -m pytest tests/machine tests/tile
```

The machine level takes the instruction fields, decoder priority, register spans and operand units from `isa.py`. One stream declaration adds the delay-slot count, the control-transfer offset unit, the aligned register file and the scalar CSR access domains. The generated native and xDSL stream verifiers require one leading state and a linear sequence of instructions. Word-only encoding is available for probing individual fields.

The functional level takes activation and weight as SSA values. The mapping in `sw.py` selects the unit, shape and weight orientation. The policy in `nums.py` selects the operand domain and accumulation semantics. For MXU0 the result is a 32-by-32 BF16 tile. Each output is the sequential dot product of an activation row and a weight row, rounded to BF16 after each MAC. Exponent-zero FP8 inputs flush to zero and exponent 15 is outside the selected domain. Run a tile with two row-major 1,024-byte input files:

```sh
python tools/run_tile.py tests/tile/mxu0_matmul.mlir mxu0_matmul activation.bin weight.bin result.bf16le.bin
```

Handwritten Atlas at `4ecd6947` uses opaque virtual FP8 and BF16 tile types and a unit attribute. The generated MXU0 specialization uses ranked MLIR tensors and an implicit unit. The experiment compared type acceptance, ordinary physical stream acceptance and emitted words against the handwritten tools. For numerical execution it compared the generated xDSL result with a separate exact-rational oracle and the donor program running on a CIRCT model of AtlasCore. The generated OOT leaves virtual-to-machine lowering, allocation and schedule timing to the backend. LLVM block target proofs and MXU1 virtual semantics are outside this comparison.

## RTL facts

`merlin circt extract` lowers the elaborated FIRRTL with CIRCT, keeping the Chisel source locations. It then extracts the instruction decode, operand fields, memories and compute arrays. Each fact cites the CIRCT operation and Scala line it comes from. The values below come from a fresh elaboration of atlas-npu `0079c054` (Chisel 6.7.0), lowered with firtool 1.75.0. This revision matches [the selected configuration](spec/config.py).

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
for name in mxu0_k2 mxu1_k2; do
  atlas-emit "$ATLAS_MLIR/test/examples/$name.mlir" > "$TMPDIR/$name.hex"
  merlin cca lift --words "$TMPDIR/$name.hex" --source "$ATLAS_MLIR/test/examples/$name.S" \
    --target examples/designs/atlas/cca.json --facts out/tools/circt/atlas --out "out/tools/cca/atlas/$name"
done
merlin cca show out/tools/cca/atlas/mxu0_k2 --event 1
merlin cca compare out/tools/cca/atlas/mxu0_k2 out/tools/cca/atlas/mxu1_k2
```

Scalar `LW` and `SW` address VMEM bytes (`spec/isa.py`), so a command that writes VMEM changes what later scalar loads read. `memory_writes` in `cca.json` declares the two that do, with footprints written over spec fields and the `sw.py` configuration. `DMA_LOAD_ANY` writes whole 32-byte lines starting at bits 18:3 of its local word address; the length is the low 13 bits of its size register, rounded up to whole lines. `VSTORE` writes 32 lines from bits 18:3 of `rs1` plus 32 words per unit of its signed immediate. The written bytes become unknown, with a write-log entry such as `accelerator wrote memory [0x0, 0x400) (DMA_LOAD_ANY)`. `DMA_STORE_ANY` writes host memory, which the scalar machine cannot address, so it changes nothing the lift reads. The lift does not model the order in which a DMA completes: the bytes become unknown when the command issues.

Programs run from reset: scalar registers start at zero. The debug CSRs (0xC10–0xC11) and the scale CSRs (0x860–0x87F) are storage; the cycle counter and status read as unknown. Of the 155 Atlas programs here (atlas-npu `baremetal/assembly` and atlas-mlir `test/examples`), 145 lift to their halt. The other 10 stop at a branch on data the emulator cannot know. The stop names where that data came from. In 6 programs, a `VSTORE` or `DMA_LOAD_ANY` wrote it. In 2, it is memory the program did not write. One reads the cycle counter. In one, `scalar_isa`, the value's recorded history was cut after 48 writes.

Compiled kernels lift the same way. Run atlas-mlir's full pipeline to assign registers and schedule the virtual kernel before emitting words.

```sh
atlas-opt --atlas-compile "$ATLAS_MLIR/test/examples/virtual_fp8_two_layer_mlp_bias.mlir" -o "$TMPDIR/mlp.mlir"
atlas-emit "$TMPDIR/mlp.mlir" > "$TMPDIR/mlp.hex"
merlin cca lift --words "$TMPDIR/mlp.hex" --target examples/designs/atlas/cca.json --facts out/tools/circt/atlas --out out/tools/cca/atlas/mlp
```

The 56 atlas-mlir kernels that compile to words are `test/examples/*.mlir` and the handoff MLP and attention tiles; the virtual ones are lowered first. 54 lift to their halt. One has no halt and runs past its last instruction. One stops at a branch on memory a `VSTORE` wrote. The set covers the 32×32 MLP and attention tiles and the FP8 two-layer MLP with bias.

Each register operand of a command (for example the local address, host address and size of `DMA_LOAD_ANY`) is linked to the RTL slices reading its register index, such as `io_instr[19:15]`.
