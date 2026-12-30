# Atlas

The [design](spec/) describes the scalar, DMA, vector and matrix **instruction words** of Atlas. Merlin reads the six files in `spec/` directly.

Atlas has two matrix arrays. MXU0 multiplies FP8 operands and adds the products in order, rounding to BF16 after each addition. MXU1 reduces around an anchor. Both accept a third operand that holds the BF16 result of the previous K32 tile, so a long reduction runs as a chain of tiles. The numerical declarations in [nums.py](spec/nums.py) say where rounding happens and when a continuation consumes a BF16 partial.

On MXU0 a zero product preserves the partial, negative zero included, and exact cancellation gives positive zero. This follows `sa_prod_add_bf16` in `src/mxu/accum_torch.py` of [atlas-torchao](https://github.com/ucb-ee290c/atlas-torchao), the PyTorch reference of the Atlas arithmetic. Check it with a seeded example and with a chain of tiles recorded from the RTL:

```sh
python -m pytest tests/unit/contracts/test_atlas_stages.py
```

[`AtlasSoftware`](spec/sw.py) binds both arrays to their shared register interface. Matrix transfers can start at odd register indices. The VPU aligns BF16 pairs. Only `SELI` and `SELD` write the scale file. Its `.feeds()` declaration lets either array feed the vector unit. The compiler chooses which operations to group. Merlin checks the engine selectors and slot accesses against the ISA and derives the register and DMA effects.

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
Both options lack drivers. FireSim requires access to a matching image.
