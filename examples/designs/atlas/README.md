# Atlas design description

The authored [Atlas ISA](spec/isa.py) uses [its encoding declarations](spec/isa_encoding.py) to build the instruction catalog. `spec/public/` contains the [compiler views](../../../docs/design-format.md), including all 99 selected encodings and the MXU0 and MXU1 matrix mappings.

`merlin design inspect examples/designs/atlas/spec` validates and summarizes the description. The integer capsule generator accepts integer reductions. The tile dialect generator implements the selected FP8/BF16 MXU0 contract.

`provenance/sources.json` records the source identities and current description hashes. The earlier reference copies remain in Git history. Applicable source and dependency notices remain under `provenance/`.

## Study one MXU0 workload family

Start here to exercise fusion and dispatch on an exported PyTorch workload. The functional tier follows the Gemmini experiment's pattern of grading a frozen compiler on public inputs and checking a second seed after the round. The generator needs PyTorch, TorchAO, model2MLIR, NumPy and `ml_dtypes`. Machine execution also needs the Penguin bindings described below. [Experiment preparation notebook](../../tutorials/02-experiment-prep.ipynb) · [Fusion and dispatch notebook](../../tutorials/04-fusion-and-dispatches.ipynb) · [Gemmini grader](../gemmini/experiments/compiler/grader/README.md)

| Generated case | What the grader checks | Reference MXU0 launches |
| --- | --- | --- |
| Basic product | Both public FP8 operands and all 1,024 BF16 result words | 1 |
| Logical tail | The generator shortens M and K by one and halves N. The grader checks the padded device tile and the entire unpadded crop. The regression suite also exercises a 7×11 crop at K=17. | 1 |
| Rounding boundary | Products in the orders `256, 1, -256` and `256, -256, 1` produce BF16 zero and one. | 1 |
| Two products with a shared weight | The source selects rows from each product. Packing those activation rows preserves the output and order of accumulation. | 2 in source order, 1 by default |
| Two products with distinct weights | The source has two different weight values in SSA. Reusing the first weight changes the independently computed result. | 2 by default |

### Regenerate from a design or a supplied workload

Follow tutorial 02 to export the compiler views, generate the OOT and build its numerical capsules. Tutorial 04 uses the original SSA to discover dispatch choices. Pass another captured MLIR program with `--program` to include its applicable cases in the same run. The commands below use a fresh directory under `TMPDIR`.

```sh
trial=$(mktemp -d "$TMPDIR/atlas-capsules.XXXXXX")
merlin design export examples/designs/atlas/spec --out "$trial/spec"
merlin design generate "$trial/spec" --case declared_workload --out "$trial/reference"
merlin oot new "$trial/oot" --target atlas --flavor xdsl --levels tile,isa --design "$trial/spec"
merlin oot check "$trial/oot" --design "$trial/spec"
merlin design capsules "$trial/spec" --oot "$trial/oot"
python -m pytest -q "$trial/oot/tests/capsules" \
  -k 'declared_floating_matmul or quantized_tile or frontend_roundtrip or ordered_rounding_boundary or logical_floating_tail or captured_row'
```

On the stock spec, `declared_workload` multiplies a 64×128 FP8 matrix by a 128×64 FP8 matrix. The generator compares all 4,096 FP32 output words from the PyTorch export and the imported MLIR with an independent reference that rounds to BF16 after each MAC and widens the final result. The capsule records this as a source-level check. The seeded sampler shuffles the signed normal FP8 encodings from the declared exponent range. The original MLSys wide-exponent and BF16 halfway vectors remain regression fixtures. [Pinned numerical probe](https://github.com/ucb-bar/merlin/blob/e7df771e8d21a51d4a21a6eeaa50c1baa17a0006/examples/atlas/target/probe_native_numerics.py)

When the reduction crosses a tile boundary, `test.json` records how many output words detect a reset accumulator and how many detect adding independently rounded panel results. A zero count means that particular input cannot distinguish the schedules. The MLSys two-panel case exercises the same continuation requirement. [AT3 K accumulation](https://github.com/ucb-bar/merlin/tree/e7df771e8d21a51d4a21a6eeaa50c1baa17a0006/merlin/contract/capsules/atlas/isa/AT3_k_accumulation)

For a single returned projection with an exact tile width and reduction depth, discovery matches the ordered recurrence before dividing its independent rows into device tiles. A partial final window computes a full tile and returns only the live rows. The numerical case compares the captured source, host FP8 operands and concatenated tile output with an independent, unblocked golden. `index.json` lists each applicable row case and its directory. With the stock design the generated example has 33 output rows. A matching declared workload supplies its own height and seed.

### Grade the generated cases in Penguin

The following commands prepare the inputs and an OOT starter, then grade the saved author kernel. They can also grade another generated compiler by substituting its repository for `"$trial/starter"`. Use fresh output directories.

```sh
atlas=examples/designs/atlas
public="$TMPDIR/atlas-public"
held="$TMPDIR/atlas-held"
trial="$TMPDIR/atlas-functional"
python "$atlas/experiments/mxu0_suite.py" "$public" --seed 73 --split 7
python "$atlas/experiments/mxu0_suite.py" "$held" --seed 173 --split 1
python "$atlas/experiments/mxu0_loop.py" "$public" "$trial" --held-out "$held"
cp "$atlas/experiments/mxu0_standalone.py" "$trial/starter/tools/mapping.py"
merlin oot atlas-capsule "$trial/starter" --capsule "$public" --out "$trial/public" --verdict
merlin oot atlas-capsule "$trial/starter" --capsule "$held" --out "$trial/held" --verdict
```

General grading accepts any supported row plan that preserves the source bindings, numerical results and device contract. Add `--check-policy` to the grading command to test the reference launch counts, including one packed launch for shared weights. Receipts report the observed launches, tile input and output bytes, instructions, model cycles and unit utilization. The byte counts describe the tile interface. They do not measure internal DMA traffic.

To inspect a compilation on its own, run the standard compiler command. Its stage record points to the selected tile graph, verified ISA stream, and encoded instruction image. The Atlas grader independently re-encodes the ISA from the spec and compares the bytes before starting Penguin.

```sh
MERLIN_OOT_DESIGN="$PWD/$atlas/spec" merlin oot compile "$trial/starter" \
  "$public/shared/program.mlir" --out "$trial/shared-compile"
```

Open `shared/program.mlir` to see the captured graph, `shared/candidates.json` for the two ordered-dot witnesses and their conditions, and `shared/choices/` for the e-graph, both extracted plans and the Lean certificate. The compiled `operands.mlir` runs on the original float32 inputs. The host executes slices and concatenation, and each device call runs the candidate's instruction image in Penguin. The receipts count completed calls and record the FP8 bytes, BF16 words and guard regions checked.

To regenerate proof-linked tests in the OOT, run the commands below. Supplying `--lean-project` checks certificates with the pinned Lean kernel. Supplying `--z3` checks the finite ordered-MAC step. Each certificate in `index.json` records its verification status. The hypotheses and operand witnesses bound the derivation to the selected MXU0 numerical contract.

```sh
merlin design capsules "$atlas/spec" --oot "$trial/starter"
MERLIN_DESIGN_SPEC="$PWD/$atlas/spec" python -m pytest -q "$trial/starter/tests/capsules"
```

To grade the standard suite directly, point `--capsule` at the directory containing `index.json`. The verdict lists each device-ready program by its relative directory, including row projections discovered in supplied IR. Entries outside this device tier appear in `metrics.excluded` with their reasons. A suite with no executable MXU0 cases fails.

```sh
merlin oot atlas-capsule "$trial/starter" --capsule "$trial/starter/tests/capsules" --out "$trial/indexed" --verdict
```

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

## Captured MXU0 capsules in Penguin

Use the pinned `model2mlir-capsules` frontend from `sources.lock.json` and
its quantization dependencies in a Merlin environment with the
`float-reference` extra. The run below used Python 3.12, CPU PyTorch 2.10.0,
TorchAO 0.17.0 and atlas-mlir `794b8706`. The Rust binary uses the separate
libtorch build described above.

```sh
python examples/designs/atlas/experiments/penguin_capsules.py \
  --atlas-bin /path/to/atlas-mlir/build/bin "$TMPDIR/atlas-capsules"
```

For each capture, Merlin checks the exported PyTorch function, model2MLIR
program and generated tile on the same operands. Discovery must find one MXU0
candidate whose operands and result are the three returned SSA values. The
existing Atlas adapter binds that tile to the physical ABI. Atlas-mlir compiles
it with `--atlas-compile` and emits instructions for Penguin. The run checks
the full BF16 readback against both the captured framework result and an
independent NumPy oracle, and verifies both output guards.

| Case | Observation |
| --- | --- |
| Basic | All 1,024 BF16 words match for a finite FP8 input tile. |
| Tail | A 7×17 by 17×11 product matches its unpadded reference in all 77 live cells. Every padded result word is zero. The host pads the inputs before capture. |
| Rounding | Two output columns accumulate the same three products in different orders. The machine returns BF16 zero for `256 + 1 − 256` and one for `256 − 256 + 1`. |
| Shared weights | Merlin generates two equivalent IR programs. One dispatches two matmuls, the other dispatches one. Both produce the same 1,024 expected BF16 words. The interpreter executes the row slices and concatenation on the host. |
| Distinct weights | The same row-packing rule refuses to fuse the two products when their weight SSA values differ. |
| MXU1 | Its anchored accumulation requires a separate virtual mapping and oracle. |

Each case saves its capture, conditional candidate, virtual and physical MLIR,
encoded program, Penguin report and readback. The fusion directory also saves
the e-graph and both alternatives. `results.json` records the compiler hashes,
engine pins and executed image hashes. The finite-dot candidate remains
conditional outside the checked inputs.

The scheduled basic image retires 41 instructions and reaches ECALL in 3,183
Penguin model cycles. With the same compiler revision, the source-order
`--atlas-compile-unscheduled` image hits a VMEM bank conflict on the second
DMA load. Use the simulator report to distinguish these outcomes.

This scoped migration uses incremental-migration `33f223214` as its base. No
compiler components were copied from the mlsys submission branch. The prior
generalized-pass implementation remains on
`backup/atlas-target-before-incremental-20261208`; it was not bulk-imported
into the refactored layout. The small row-packing test correction explicitly
selects MXU0 now that the design declares two mappings.

## Grade the basic tile in an OOT author round

Use the basic capsule produced above. The candidate receives the captured MLIR
and Merlin's discovery JSON. Its manifest compiler must write a little-endian
device image and a `compile.json` with schema `merlin.oot.compile`, ABI
`atlas.mxu0.dram` and an `artifact` path. The grader loads the saved FP8
operands into Penguin and compares the result with the captured BF16 golden.
Passing requires MXU0 activity and intact guards.

```sh
capsule="$TMPDIR/atlas-capsules/basic/capsule"
merlin oot atlas-capsule /path/to/candidate --capsule "$capsule" --out "$TMPDIR/grade" --sandbox --verdict
```

The standalone starter supplies the spec-generated ISA dialect, encoder, and
capsule ABI. The author implements `lower(context, emit)`, including candidate
selection, DMA, register allocation, instruction ordering, waits and halt.
The final command runs one subscription-backed author turn. Use an environment
without the handwritten atlas-mlir checkout or tools to reproduce the independence test.

```sh
trial="$TMPDIR/mxu0-trial"
python examples/designs/atlas/experiments/mxu0_loop.py "$capsule" "$trial"
env -u OPENAI_API_KEY -u CODEX_API_KEY -u MERLIN_ATLAS_BIN merlin agent run "$trial/config.json" --run-dir "$trial/run"
```

On 2026-12-09 a fresh author passed in one round in a filesystem namespace
that excluded the atlas-mlir checkouts, both native tools and earlier compiler
outputs. The device image contained 30 words, including the terminating
`EBREAK`. Penguin retired 29 instructions and reported 5,072 model cycles.
All 1,024 BF16 words and both guards matched. Recompiling the graded snapshot
reproduced SHA-256 `d973b37e23d6103ea075a6f395b68f6fb50d79d060f639595dd7b79f0b5416d8`.
The same compiler passed the host-padded 7×17 by 17×11 tail, and a one-bit
change to the basic golden failed the grade. These counts describe the
conservative schedule for this fixed tile and DRAM layout.

To replay the saved [author lowering](experiments/mxu0_standalone.py) locally
without an author turn, prepare a fresh starter with the first two lines above
and run:

```sh
cp examples/designs/atlas/experiments/mxu0_standalone.py "$trial/starter/tools/mapping.py"
merlin oot atlas-capsule "$trial/starter" --capsule "$capsule" --out "$trial/replay" --sandbox --verdict
```

The earlier selection-only experiment at `4e52aa2c7` delegated scheduling and
encoding to atlas-mlir. That different image retired 41 instructions in
3,183 Penguin model cycles on the same basic capsule.

A single regression compiles a typed two-matmul row graph through the
standalone OOT manifest driver. It requests the last 16 rows of the first
product and the first 16 of the second. The driver emits a host row plan and
one reusable MXU0 device image. With shared weights, source order launches the
image twice; enabling Merlin's row-packing pass reduces that to one. With
distinct weight operands, the same pass keeps two launches. The host
interpreter executes the slices and concatenation. The test counts completed
Penguin launches and checks all 1,024 output words against an independent
ordered BF16 reference in each case. It uses the saved author kernel and runs
without an author turn.

```sh
python -m pytest -q examples/designs/atlas/experiments/test_mxu0.py::test_row_pair_dispatches
```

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

`merlin circt extract` lowers the elaborated FIRRTL with CIRCT, keeping the Chisel source locations. It then extracts the instruction decode, operand fields, memories and compute arrays. Each fact cites the CIRCT operation and Scala line it comes from. The values below come from a fresh elaboration of atlas-npu `0079c054` (Chisel 6.7.0), lowered with firtool 1.75.0. This revision matches `REVISION` in `spec/public/config.py`. The capsule study
elaborated `AtlasCore(AtlasParams(), host, host, data, data)` from bringup-chipyard
`426a862f` with its pinned fpEX and sp26-fp-units dependencies. The host ports
use 32-bit data and one source bit, and the data ports use 256-bit data and
six source bits. Both use 64-bit addresses.

```sh
export MERLIN_FIRTOOL=... MERLIN_CIRCT_OPT=...   # firtool and circt-opt of one CIRCT build
merlin circt extract --fir path/to/AtlasCore.fir --top AtlasCore --source-root / \
  --command 'AtlasCore/scalar/decoder:io_instr' --name atlas --out out/tools/circt/atlas
merlin circt show out/tools/circt/atlas command.io_instr
merlin design inspect examples/designs/atlas/spec --facts out/tools/circt/atlas
```

The fact-backed design inspection matched all 99 declared encodings against the elaborated decoder. It also checked VMEM geometry and the 32×32 array edge. The locators in this elaboration are absolute paths without the leading `/`, hence `--source-root /`. The instruction catalog names every `ListLookup` pattern from the `BitPat` definitions in `Instructions.scala`. These cover RV32I, the VPU, the MXU push/pop/matmul operations of both MXUs, and the DMA operations. VMEM is 6 × 8192 × 256 bits (1.5 MiB). MXU0 and MXU1 are each 32 × 32 E4M3 multipliers, and the VPU has 16 lanes.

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
