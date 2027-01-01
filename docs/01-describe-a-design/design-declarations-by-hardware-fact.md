# Design declarations by hardware fact

Suppose the **RTL** calls a load `LOAD_CMD` and the programmer calls it `MVIN`. Where do both names belong? In Gemmini’s [encoding](../../examples/designs/gemmini/spec/isa_encoding.py), one line ties the two together.

```python
MVIN = Command(2, base.move_in, rtl="LOAD_CMD")
```

The [instruction](../../examples/designs/gemmini/spec/isa.py) can now use `MVIN` to select a load configuration. The [matrix loop](../../examples/designs/gemmini/spec/sw.py) uses the same name to find the row pitch.

## Find a declaration

| Hardware fact | Where to look |
| --- | --- |
| Sizes, memories, bus signals and host interface | [Configuration](declare-sizes-memories-and-ports.md) |
| Bits, register fields and RTL aliases | [Instruction encodings](declare-instruction-encodings.md) |
| What a command reads, changes or forbids | [Instructions](declare-instructions.md) |
| Commands issued by a hardware loop | [Sequencers](declare-a-sequencer.md) |
| Formats, packing, rounding and lookup tables | [Arithmetic](declare-arithmetic.md) |
| Sums, pooling and row operations | [Elementwise mappings](declare-elementwise-mappings.md) <a id="elementwise-mappings-row-programs-and-move-groups"></a> |
| The tensor one instruction produces | [Indexed equations](../02-indexed-equations/README.md) |
| Memory layout, transfer sizes and completion | [Storage, transfers and timing](declare-storage-transfers-and-timing.md) |
| Which engine can consume a result | [Engines and paths](declare-engines-and-paths.md) |
| Active threads and vector length | [Vector lanes and thread groups](declare-vector-lanes-and-thread-groups.md) |
| Workloads, observed outputs and tolerances | [Applications](declare-applications.md) |
| Cores, shared components and compiler roles | [Systems](describe-a-system.md) |

## Names Merlin looks for

The four class names share a prefix. For example, [Gemmini](../../examples/designs/gemmini/spec/) uses `GemminiConfig`, `GemminiEncoding`, `GemminiISA` and `GemminiSoftware`.

| File | Declarations in source order |
| --- | --- |
| `config.py` | Frozen configuration class, `CONFIG`, `configuration(cfg)` |
| `isa_encoding.py` | Encoding class with the instruction layouts |
| `isa.py` | Instruction class with register banks and effects, then `UNRESOLVED` |
| `nums.py` | Formats and equations, then `numerics()` |
| `sw.py` | Software class with `name` and `unresolved` before its [methods](declare-storage-transfers-and-timing.md) |
| `app.py` | Workloads and acceptance criteria, then `application()` |

Merlin builds the ISA once and exports instructions in decode order.
Declare persistent state next to the instructions that use it. Gemmini
names one register that holds a tile.

```python
mesh = operands.Registers(1, cfg.mesh_dim, cfg.mesh_dim, "operand")
```

When a register bank already has a name and shape in the encoding,
reuse it. Atlas binds the same three banks for every instruction.

```python
mreg, weights, accumulators = MReg.bank, MXU.weights, MXU.accumulators
```

Merlin calls `numerics()` and `application()` without arguments. [Lint](lint-and-inspect-a-design.md) checks the file layout and type annotations, including functions nested inside instruction families.

## Where the supporting files live

Beside `spec/`, `sims/` holds simulator launchers and `kernels/` holds kernel collections and their manifests. `provenance/` records upstream revisions and licenses. For an example of measured numerical data, see [Atlas’s result tables](../../examples/designs/atlas/provenance/tables/).

Next → [Declare sizes, memories and ports](declare-sizes-memories-and-ports.md)
