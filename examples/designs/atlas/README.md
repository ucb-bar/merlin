# Atlas

The [design](spec/) describes the scalar, DMA, vector and matrix instruction words of Atlas. Merlin reads the six files in `spec/` directly.

Atlas has two matrix arrays. MXU0 multiplies FP8 operands and adds the products in order, rounding to BF16 after each addition. MXU1 reduces around an anchor. Both accept a third operand that holds the BF16 result of the previous K32 tile, so a long reduction runs as a chain of tiles. The numerical declarations in [nums.py](spec/nums.py) say where rounding happens and when a continuation consumes a BF16 partial.

On MXU0 a zero product preserves the partial, negative zero included, and exact cancellation gives positive zero. This follows `sa_prod_add_bf16` in `src/mxu/accum_torch.py` of [atlas-torchao](https://github.com/ucb-ee290c/atlas-torchao), the PyTorch reference of the Atlas arithmetic. Check it with a seeded example and with a chain of tiles recorded from the RTL:

```sh
python -m pytest tests/unit/contracts/test_atlas_stages.py
```

[`AtlasSoftware`](spec/sw.py) binds both arrays to their shared register interface. Its `.feeds()` declaration lets either array feed the vector unit. The compiler chooses which operations to group. Merlin checks the engine selectors and slot accesses against the ISA and derives the register and DMA effects.

## Generate and verify the dialects

From the repository root:

```sh
SPEC=examples/designs/atlas/spec
OOT=out/scratch/atlas-compiler

merlin design inspect "$SPEC"
merlin oot new "$OOT" --target atlas --flavor xdsl --levels auto \
  --design "$SPEC" --input merlin.placed
python -m pytest "$OOT/tests/machine" "$OOT/tests/tile"
```

`oot new` writes two dialects. The virtual tile dialect models the two matrix mappings. The machine dialect describes encoded instructions and the constraints on their operands. A compiler author supplies tile allocation, scheduling and code generation.

With LLVM/MLIR installed, build the native verifiers from the generated ISA CMake project. `machine-opt --encode` checks an ordered stream and `--encode-words` encodes independent instructions. The [dispatch and native validation notebook](../../tutorials/02b-dispatch-and-native-validation.ipynb) checks a complete K64 reduction on MXU1 for a ResNet-50 tile and compares reloading the rounded partial with retaining it.

## Fields for the compiler author

Merlin keeps three fields of `SOFTWARE.programming` for the compiler and reads none of them itself.

| Field | Says |
|---|---|
| `image_capacity` | The bytes of an argument slot, the instruction memory, the stack frame and its guard. From these a compiler decides which calls fit in one program |
| `separate_port_types` | The element types whose lanes need a program of their own |
| `scaled_pack_headroom` | The exponent of the largest E4M3 binade. The record of `peak_exponent` subtracts it for a pack with a run-time scale |

## Simulators

The [BF16 tables](provenance/tables/) record one result for each possible
input word. To check a program on the whole SoC, use `verilator-atlas`.
In [bringup-chipyard](https://github.com/ucb-ee194-tapeout/bringup-chipyard)
with [the pinned sources](provenance/sources.json) and the Chipyard 1.14.0
environment, run `make -C sims/verilator CONFIG=EE290SimConfig`.

Set [the host paths](.env.example) and run `merlin oot sims --target atlas --check`.
The [simulator declarations](sims/) also list Penguin for results and timing.
FireSim requires access to a matching image.

For a native image, `merlin oot grade-images` runs `program.bin` on Penguin
using the panel inputs. It checks the guarded memory frame and the halt
before crediting device cycles. Pin the RTL facts when preparing the panel.
Interlocked issue needs its own baseline. See the
[compiler pilot](../../experiments/pilots/compiler-smoke.yaml).

## AtlasCore register and numerical checks

For the selected `atlas-npu` revision `0079c054`, build the standalone bench from
the same AtlasCore FIRRTL used for extraction. The source digest below is for
the reviewed elaboration. The test requires Verilator assertions. The example
used firtool 1.75.0 and Verilator 5.022.

```sh
echo "bbb97b390962601169460912b4f7ad70dc8fca8442c5624230a36e3fd2b43473  $ATLAS_FIR" | sha256sum -c -
bench="$PWD/examples/designs/atlas/sims/atlas_core.cc"
build=$(mktemp -d)
firtool "$ATLAS_FIR" --disable-annotation-unknown --split-verilog -o "$build"
(cd "$build" && verilator --cc --exe --build --assert -Wno-fatal --top-module AtlasCore \
    -j 3 -f filelist.f "$bench" -o "$build/atlas-core")
export MERLIN_ATLAS_CORE="$build/atlas-core"
export MERLIN_ATLAS_CORE_SHA256=$(sha256sum "$MERLIN_ATLAS_CORE" | cut -d' ' -f1)
# Optional for the standalone bench. Replay the same images with the grader's issue checks.
export MERLIN_ATLAS_FACTS="$MERLIN_RTL_FACTS"
(ulimit -c 0 && python -m pytest -q tests/integration/designs/atlas/test_rtl_issue.py)
```

The bench checks the complete guarded frame, including the signed BF16
matrix readout and the vector output. It times device execution from
start through halt and DMA drain. Its TileLink responder accepts requests
four cycles out of seven and replies in order after at least three to six
cycles. This is one memory scenario. Instruction upload and the host CPU
are outside that timer.

### Software issue rules

A BF16 matrix readout writes a pair of matrix registers. A vector operation
can read that pair and write a new pair, which either matrix engine can
read as its BF16 accumulator seed. For example, the sequence
`VMATPOP_BF16 → VRELU → VMATPUSH_ABF16 → VMATMUL_ACC` uses both directions
of the declared route. A handoff requires a reaching write to the actual
registers. Issue distances and resource conflicts still apply.

`ScalarCore.scala:13–27,223–248,282–317` requires software to avoid hazards.
A distance counts **issue to issue**. A scalar instruction occupies one
cycle, `DELAY n` adds n more, and a channel wait can take additional cycles
depending on outstanding DMA. A DMA wait on one channel establishes no
completion on another. Scalar halt alone promises no DMA drain.

| Producer and consumer on the selected 32-row build | Minimum issue distance | RTL basis |
|---|---:|---|
| Weight push to product on the same slot | 1 on MXU0, 32 on MXU1 | SystolicArraySequencer streams rows. InnerProductTreesSequencer excludes an active fill. |
| Product to BF16 pop of the same accumulator | 64 on MXU0, 4 on MXU1 | The sequencers check the first row of writeback. Later rows stream behind it. |
| BF16 pop to a reader of either output register | 33 | Each sequencer writes a pair for 32 rows. AtlasCore.scala:238–261 joins the busy masks. |
| Full or row vector fill to a reader of either register | 65 | VectorFSM.scala:195–207,473–481 reserves both registers through all 64 beats. |
| ReLU, add, subtract or multiply to store of either output register | 66 | VectorFSM.scala:200–218,442–481 retains the pair through the final write of 64 beats. |
| VLOAD to a reader or another VLOAD, VSTORE to another VSTORE | 35 | LSU.scala:193–203,322–325 includes the response stages. |
| SELD to a pack reading the same scale | 4 | ScalarCore.scala:456–474 and ScalingFactorRegFile.scala. An early pack can silently use the old scale. |

The MXU pairs can wrap from bank 63 to 0. VPU pairs must be even-aligned.
`SELI` and `SELD` write the 32 scale slots. The names at 0x860–0x87f in
`ScalarISA.scala` have no corresponding scale decode in `CSRFile.scala`.

The distances are necessary for these dependencies, and other resources
can delay issue further. A measured elapsed time from Penguin or Verilator
is specific to the implementation and memory model. In particular, Penguin
6184baa9 accepted several one-cycle-early MREG reads that failed RTL
assertions. Use the RTL controls when qualifying a schedule.

For panels prepared with `merlin design study-panel --image-runner`, set
`MERLIN_RTL_FACTS` to the directory containing the same `facts.json`.
The image grader lifts the executed path up to 100,000 instructions and checks
the declared register holds and setting dependencies before timing. It credits
explicit delays and scalar instructions, and assumes no extra memory stalls.
It requires completion before conflicting VMEM accesses, reuse of a channel or
cyclic command slot, and halt. Waiting on an idle channel is legal. These
checks cover the declared operands. Resource contention, unlisted operations
and the duration of transfers still need a simulator.
