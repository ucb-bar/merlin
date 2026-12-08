# Atlas design description

The authored [Atlas ISA](spec/isa.py) uses [its encoding declarations](spec/isa_encoding.py) to build the instruction catalog. `spec/public/` contains the [compiler views](../../../docs/design-format.md), including all 99 selected encodings and the MXU0 and MXU1 matrix mappings.

`merlin design inspect examples/designs/atlas/spec` validates and summarizes the description. The integer capsule generator accepts integer reductions. The tile dialect generator implements the selected FP8/BF16 MXU0 contract.

`provenance/sources.json` records the source identities and current description hashes. The earlier reference copies remain in Git history. Applicable source and dependency notices remain under `provenance/`.

## First case: generated MXU0 instructions in Penguin

[experiments/mxu0.py](experiments/mxu0.py) runs one 32×32×32 FP8-to-BF16
matrix product through the registered `penguin` engine. It uses the generated
ISA operations and encoder, with an explicit single-tile instruction sequence
and conservative `DELAY`s. It does not implement general virtual-to-machine
lowering. The Rust model runs without interlocks, so missing waits are errors.

The independent oracle uses NumPy and `ml_dtypes`, rounding to BF16 after each
MAC. Neither the generated tile interpreter nor Penguin computes the expected
file. Both are checked against it. Inputs have nonuniform signed values and an
order-sensitive `256 + 1 - 256` dot. All 1,024 output words and 64 guard bytes
are checked, including the split-column layout of the BF16 register pair.

Use an activated Merlin environment with the `test,float-reference` extras,
and PyTorch 2.15 for the pinned Rust model's `tch` dependency. Build the clean
[Penguin checkout](https://github.com/ucb-ee194-tapeout/penguin-perfmodel) at
`bb2d5cdfb085a46ea533e5635ebd7a55ce44b532`:

```sh
export MERLIN_EXT_PENGUIN=/path/to/penguin-perfmodel
export CARGO_TARGET_DIR="$TMPDIR/penguin-build"
LIBTORCH_USE_PYTORCH=1 cargo build --manifest-path "$MERLIN_EXT_PENGUIN/Cargo.toml" \
  --release --locked --features rtl-numerics -j4
export MERLIN_PENGUIN_MODEL="$CARGO_TARGET_DIR/release/npu-model-rs"
# Review the reported source and binary pins when recording a local rebuild.
merlin oot sims --repin penguin-functional --design examples/designs/atlas
merlin oot new "$TMPDIR/atlas-oot" --target atlas --flavor xdsl --levels tile,isa \
  --design examples/designs/atlas/spec
merlin oot check "$TMPDIR/atlas-oot" --design examples/designs/atlas/spec
python examples/designs/atlas/experiments/mxu0.py "$TMPDIR/atlas-oot" "$TMPDIR/mxu0"
MERLIN_TEST_ATLAS_OOT="$TMPDIR/atlas-oot" python -m pytest \
  examples/designs/atlas/experiments/test_mxu0.py tests/unit/oot/test_oot_penguin.py
```

Use fresh output directories. `mxu0/result.json` records source/binary pins,
the instruction image hash, simulator report and numerical verdict. The first
run on the incremental-migration base passed with 14 retired instructions
(plus the terminating `EBREAK`) and 911 model cycles. These deliberately padded
functional runs are not performance measurements or RTL validation. Removing
the delays, changing one expected byte, exhausting the cycle limit, and issuing
an illegal instruction were each checked to fail.

## Small test set and discovery boundary

The tutorials' sequence applies: inspect the spec and RTL facts, generate the
OOT dialects, derive candidates, publish applicable tests, then execute them
against independent outputs. The existing `merlin design generate` integer
oracle does not implement Atlas's floating-point reductions. Use
`merlin.testgen.quantization.floating.capture` for a frontend FP8/BF16 capsule;
it requires the capsule frontend revision in `sources.lock.json` and TorchAO.
The first physical case above deliberately starts at the generated tile level.

Keep the first study to six cases, rather than a full workload suite:

| Case | Obligation and current status |
| --- | --- |
| MXU0 basic tile | Generated tile and Rust execution match an independent BF16 oracle; implemented here. |
| MXU1 basic tile | Needs its own anchored accumulation oracle and virtual semantics; MXU0's rounding rule cannot be reused. |
| Tail tile | Zero-pad an M=7, N=11, K=17 product; check valid elements and padded output. Follow-up. |
| Numerical boundary | Preserve per-MAC BF16 rounding and K order; flush exponent-zero inputs and reject exponent 15. First order-sensitive dot executes here; broader boundary coverage is follow-up. |
| Accepted fusion | Existing `experiments/row_packing.py` derives two half-row tiles with shared weights → one packed tile and checks 1,024 output words in the generated interpreter. |
| Rejected fusion | Existing row-packing guards reject different weights or invalid slices; reassociating K changes the BF16 result and is not a legal row-packing rule. |

`compiler/discovery` reports the row-packing alternative as a rewrite candidate.
An ordered source FP8/BF16 recurrence can produce an `ordered-finite-dot`
**conditional** candidate: finite operands and agreement of the rounding step
remain obligations. These are distinct from directly dispatchable regions in
the integer partition enumerator. The row-packing example has one rewrite and
no directly dispatchable regions. Do not interpret that as enumeration of all
legal Atlas placements. Proof emission also does not mean Lean has checked it.

The existing spec generates 99 ISA encodings and one executable virtual mapping,
MXU0; the OOT lowering hooks remain placeholders. RTL extraction uses the
separate flow below and requires actual elaborated FIRRTL. No fresh Atlas RTL
elaboration was available for this Rust smoke run, so its success does not
qualify the historical RTL facts against the selected simulator or spec.

This scoped migration uses incremental-migration `33f223214` as its base. No
compiler components were copied from the mlsys submission branch. The prior
generalized-pass implementation remains on
`backup/atlas-target-before-incremental-20261208`; it was not bulk-imported
into the refactored layout. The small row-packing test correction explicitly
selects MXU0 now that the design declares two mappings.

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
MACHINE_OPT="$PWD/build/machine-opt" python -m pytest tests/machine tests/tile
```

The machine level takes the instruction fields, decoder priority, register spans and operand units from `isa.py`. One stream declaration adds the delay-slot count, the control-transfer offset unit, the aligned register file and the scalar CSR access domains. The generated native and xDSL stream verifiers require one leading state and a linear sequence of instructions. Word-only encoding is available for probing individual fields.

The functional level takes activation and weight as SSA values. The mapping in `sw.py` selects the unit, shape and weight orientation. The policy in `nums.py` selects the operand domain and accumulation semantics. For MXU0 the result is a 32-by-32 BF16 tile. Each output is the sequential dot product of an activation row and a weight row, rounded to BF16 after each MAC. Exponent-zero FP8 inputs flush to zero and exponent 15 is outside the selected domain. Run a tile with two row-major 1,024-byte input files:

```sh
python tools/run_tile.py tests/tile/mxu0_matmul.mlir mxu0_matmul activation.bin weight.bin result.bf16le.bin
```

Handwritten Atlas at `4ecd6947` uses opaque virtual FP8 and BF16 tile types and a unit attribute. The generated MXU0 specialization uses ranked MLIR tensors and an implicit unit. The experiment compared type acceptance, ordinary physical stream acceptance and emitted words against the handwritten tools. For numerical execution it compared the generated xDSL result with a separate exact-rational oracle and the donor program running on a CIRCT model of AtlasCore. The generated OOT leaves virtual-to-machine lowering, allocation and schedule timing to the backend. LLVM block target proofs and MXU1 virtual semantics are outside this comparison.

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

Atlas programs are hand-assembled with the atlas-npu assembler. `merlin cca lift --words` takes the words, and `--source` takes the assembly to show each instruction's source line. The scalar emulator runs Atlas's RV32I subset with its word-addressed program counter and one branch delay slot, as `spec/public/isa.py` defines them. The test programs `branch_delay`, `jalr_word_target` and `branch_two_positions_loop` in atlas-mlir end in the register values their comments require. Every other word is classified against the `ScalarDecoder` patterns in the RTL facts. Its scalar register operands (for `DMA.LOAD`, the local address, host address and size registers) and its other operand fields come from `spec/public/isa.py`, whose instruction names and encodings match the RTL's. `cca.json` adds the roles and the CSRs that act as storage.

```sh
python3 $ATLAS_NPU/baremetal/assembler.py $ATLAS_MLIR/test/examples/mxu0_k2.S --out-hex mxu0_k2.hex
merlin cca lift --words mxu0_k2.hex --source $ATLAS_MLIR/test/examples/mxu0_k2.S \
  --target examples/designs/atlas/cca.json --facts out/tools/circt/atlas --out out/tools/cca/atlas/mxu0_k2
merlin cca show out/tools/cca/atlas/mxu0_k2 --event 1
merlin cca compare out/tools/cca/atlas/mxu0_k2 out/tools/cca/atlas/mxu1_k2
```

Scalar `LW` and `SW` address VMEM bytes (`spec/public/isa.py`), so a command that writes VMEM changes what later scalar loads read. `memory_writes` in `cca.json` declares the two that do, with footprints written over spec fields and the `sw.py` configuration. `DMA_LOAD_ANY` writes whole 32-byte lines starting at bits 18:3 of its local word address; the length is the low 13 bits of its size register, rounded up to whole lines. `VSTORE` writes 32 lines from bits 18:3 of `rs1` plus 32 words per unit of its signed immediate. The written bytes become unknown, with a write-log entry such as `accelerator wrote memory [0x0, 0x400) (DMA_LOAD_ANY)`. `DMA_STORE_ANY` writes host memory, which the scalar machine cannot address, so it changes nothing the lift reads. The lift does not model the order in which a DMA completes: the bytes become unknown when the command issues.

Programs run from reset: scalar registers start at zero. The debug CSRs (0xC10–0xC11) and the scale CSRs (0x860–0x87F) are storage; the cycle counter and status read as unknown. Of the 155 Atlas programs here (atlas-npu `baremetal/assembly` and atlas-mlir `test/examples`), 145 lift to their halt. The other 10 stop at a branch on data the emulator cannot know. The stop names where that data came from. In 6 programs, a `VSTORE` or `DMA_LOAD_ANY` wrote it. In 2, it is memory the program did not write. One reads the cycle counter. In one, `scalar_isa`, the value's recorded history was cut after 48 writes.

Compiled kernels lift the same way. atlas-mlir lowers a virtual-SSA kernel to machine IR, and `atlas-emit` prints its words:

```sh
atlas-opt --lower-atlas-virtual-to-machine $ATLAS_MLIR/test/examples/virtual_fp8_two_layer_mlp_bias.mlir -o mlp.mlir
atlas-emit mlp.mlir > mlp.hex
merlin cca lift --words mlp.hex --target examples/designs/atlas/cca.json --facts out/tools/circt/atlas --out out/tools/cca/atlas/mlp
```

The 56 atlas-mlir kernels that compile to words are `test/examples/*.mlir` and the handoff MLP and attention tiles; the virtual ones are lowered first. 54 lift to their halt. One has no halt and runs past its last instruction. One stops at a branch on memory a `VSTORE` wrote. The set covers the 32×32 MLP and attention tiles and the FP8 two-layer MLP with bias.

Each register operand of a command (for example the local address, host address and size of `DMA_LOAD_ANY`) is linked to the RTL slices reading its register index, such as `io_instr[19:15]`.
