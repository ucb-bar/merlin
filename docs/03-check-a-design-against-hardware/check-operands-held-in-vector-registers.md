# Check operands held in vector registers

After this page you can tell when a later write can change an operand a **multiply** still needs, and run the two tests that compare this with a simulator and with RTL.

Some matrix units take their operands from vector registers instead of a memory of their own. One multiply then reads each register group over several accepted issues, and the hardware protects a group against writes only while it advertises a pending read. If it stops advertising too early, a younger load can replace the value.

## Declare the read order

The bundled Kodiak system states the traversal and the release point. From its [`sys.py`](../../examples/designs/kodiak/spec/sys.py):

```python
    panel_reads=PanelReads(inner="rhs", lhs_release="first", rhs_release="last"),
```

`inner` names the operand whose group changes fastest. `lhs_release="first"` says the left operand gives up its protection after its first read, not its last.

## Read the windows

From the declaration Merlin derives, for each register group, the issues that really read it and the last issue that protects it:

```python
from pathlib import Path
from merlin.contracts.authored import load_systems

tile = load_systems(Path("examples/designs/kodiak/spec"))[0][0].component("matrix").tile
for g in tile.read_windows(5, 4):                    # v5 times v4
    print(g.register, g.group, g.first, g.last, g.protected_through, list(g.exposed))
```

```text
5 0 0 1 0 [1]
5 1 2 3 2 [3]
4 0 0 2 2 []
4 1 1 3 3 []
```

Each group of the left register `v5` is read at two issues and protected only through the first. At issues 1 and 3 it is exposed: a stalled issue can read a value written after the multiply began. The right register has no exposed issue. When both operands are the same register, the right port still protects it. [`test_outer_tiles.py`](../../tests/unit/contracts/test_outer_tiles.py) checks these cases without hardware.

## Compare with RTL

The [RTL test](../../tests/integration/contracts/test_panel_reads.py) elaborates the read sequencer, the load hazard gate and the register bank on their own, stalls an issue and lets a younger load through. It compares the protection mask and the value read with the windows above. It needs the Chisel and Verilator environment of the [receiver test](check-commands-against-a-system.md#row-guards-on-isolated-rtl).

```sh
export MERLIN_TEST_TILE_BACKEND="$MERLIN_TEST_KODIAK_DECODER/src/main/scala/backend"
merlin design system examples/designs/kodiak/spec --qualify
python -m pytest -q -rs tests/integration/contracts/test_panel_reads.py
```

The test injects decoded operations and load responses into isolated logic. Whether an integrated core can produce this overlap stays open.

## Replay a compiled kernel

The [kernel replay](../../tests/integration/contracts/test_matrix_kernel.py) runs a compiled matrix kernel on Spike and replays its commit log through the design: each custom word, the live vector length, the vector inputs and the scalar row selection.

```sh
export MERLIN_TEST_KODIAK_SRC="$repos/kodiak-mlir"
export MERLIN_TEST_KODIAK_DECODER="$repos/saturn-vectors"
export MERLIN_TEST_TILE_SPIKE_SOURCE="$repos/spike-timing"
export MERLIN_TEST_TILE_SPIKE_BUILD="$build/spike"
export MERLIN_RISCV_GCC=riscv64-unknown-elf-gcc
python -m pytest -q -rs tests/integration/contracts/test_matrix_kernel.py
```

You need a Spike build with commit logging and an RV64GCV toolchain. The pinned revisions are in the design's [source list](../../examples/designs/kodiak/provenance/sources.json). The test rebuilds the ABI from those sources, so it does not reproduce the deployed header, **RTL** or cycle counts. Spike has no overlapping writers, so it cannot show the exposure above.

Next: [Derive tests and proofs](../04-derive-tests-and-proofs/README.md)
