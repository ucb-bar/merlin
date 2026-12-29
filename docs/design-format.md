# Shared design descriptions

A design declares which results the hardware can produce, how instructions act on memory and which outputs matter. The compiler chooses tiling, fusion, placement, issue order and reuse within those constraints.

For static tensor instructions, see [indexed equations, generated witnesses and handoffs](indexed-compute.md).

```text
nums.py ──► config.py ──► isa_encoding.py ──► isa.py
   │                                            │
   └──────────────────► sw.py ◄─────────────────┘
                          │
app.py ───────────► validated design
                          │
             ┌────────────┼────────────┐
             ▼            ▼            ▼
          dialect       tests      scheduling
```

## Authoring

Start with the [six-file walkthrough](design-walkthrough.md) or trace a complete matrix engine in the [Gemmini package](../examples/designs/gemmini/spec/). Run the structural check before importing any new declarations.

```sh
python -m pip install -e '.[spec]'
SPEC=examples/designs/gemmini/spec
OUT=out/scratch/authored-gemmini
merlin design lint "$SPEC"
merlin design lint "$SPEC" --python
merlin design lint "$SPEC" --effects
merlin design inspect "$SPEC"
merlin design editor "$SPEC" "$OUT/editor"
```

[Structural lint](../src/merlin/contracts/structure.py) reads syntax without executing the package. It checks the files, class names, entry points, annotations and placement of recognized declarations. The optional [Python checks](../src/merlin/contracts/lint.py) add Ruff and strict mypy, including nested declarations. They catch mistakes such as reading a nonexistent configuration attribute. They cannot check every symbolic field or dictionary key. `--effects` executes trusted bundled views and resolves controller equations and host DMA footprints against ISA fields, configuration constants and prior equations. Loading a trusted design checks cross-references, fields, geometry, numerical signatures and mappings. A separate RTL comparison checks the selected hardware build.

### Package layout

| File under `spec/` | Declaration | Example question |
| --- | --- | --- |
| `config.py` | `<Name>Config`, `CONFIG`, `configuration(cfg)` | How many rows, banks, ports and queue entries exist? |
| `isa_encoding.py` | `<Name>Encoding` | Which bits encode a destination? |
| `isa.py` | `<Name>ISA(InstructionCatalog)`, `CATALOG`, `ISA`, `UNRESOLVED` | What does the command read, write or forbid? |
| `nums.py` | `numerics` | At which step do we round or wrap? |
| `sw.py` | `NameSoftware(Architecture[NameConfig, NameISA])` | Which mappings, storage and completion rules can software use? |
| `app.py` | `application` | Which inputs, outputs and tolerances define success? |

[Merlin](../src/merlin/contracts/assembly.py) combines exactly six files into five validated views in memory. Remove the former `spec/__init__.py`. Use `load_design(path)` and `load_target(path)` for the assembled contract and live programming model. The loader calls `numerics()` and `application()` with their default selections. A software class may implement `configuration_inputs(self)` and `apply_profile(self, record, profile)`. Declare controllers in the ISA catalog. Encodings belong to the ISA view. Keep simulator settings in `sims/`, expert manifests in `kernels/` and pins and licenses in `provenance/`, beside `spec/`. [Experiment recipes](../examples/experiments/) live separately.

Use the [return types](../src/merlin/contracts/views.py) `Configuration`, `Numerics` and `Application` for the three corresponding factories. Use the same design prefix for the software class, configuration, ISA and encoding. Express hardware facts once at the point where they become known.

- Put selectable geometry in `config.py`. Use a [Profile](../src/merlin/contracts/hardware/profile.py) to check the identity and source pins of a build that enables an optional capability.
- In `isa_encoding.py`, use class attributes for fixed fields and [ConfiguredEncoding](../src/merlin/contracts/isa/rocc.py) for command layouts that depend on parameters. The attribute supplies the command name.
- In `isa.py`, use `Annotated[Host, last.store]` to bind an address to the last store configuration. Reuse [RV32Arithmetic](../src/merlin/contracts/isa/rv32.py) when the design implements that integer subset.
- Declare arithmetic and rounding in `nums.py`. Bind it to instruction fields and physical storage in `sw.py`. For example, [ImmediateRows](../src/merlin/contracts/programming.py) checks the opcode selector, immediate width and live buffer capacity against the selected design. [LaneOps](../src/merlin/contracts/numerics/lanes.py) binds the vector operations that `isa.py` describes, for a unit with one opcode per operation or with one opcode and a selector.
- Placement gives a plain operation or a matrix product of short floats to a mapping by its name and its formats, at any size. It does not read the formulas in `nums.py`. The [module tests](../src/merlin/testgen/README.md#run-a-small-test) do, and `device_errors` in `app.py` declares how far a mapping may be from the program there. A mapping without a limit has to give equal numbers.
- Use [Controller.expand](../src/merlin/contracts/isa/equations.py) for a controller's fixed expansion. The declaration records slots, dimensions, guards and issue counts. It does not prescribe software loop ordering or prove physical overlap.

A parameter domain can list several builds. Only the selected build determines the current encodings. Changing geometry requires regenerating and qualifying the layouts. The configuration digest binds the selected parameters, constants and domains.

### Geometry and hardware pins

In `config.py`, use `Geometry.rows` for row-addressed stores and `Geometry.lines` for
line-addressed stores. The latter derives bank counts, widths, address masks and
line counts from one `BankedMemory`. Use `Geometry.registers` for a banked register
file and `Geometry.tagged_link` for an interface with outstanding transactions.
`ProductWindows` describes alternating local windows and grouped scales. Keep
physical capacity separate from a simulator's `ModelLimit` and its source pins.

Keep all `CIRCT = RTL(...)` arguments literal. The offline extractor reads the
assignment without importing or evaluating any other Python. Check register
selectors against `PhysicalStorage.selectors` and command pins against the declared
host interface. For RV32 encodings, `RV32Core` supplies standard integer, CSR,
trap and fence forms. Use `Commands.by` for a single selector and `Commands.cases`
with `Match` for words with different selector fields.

### Arithmetic declarations

Choose rounding boundaries explicitly. The [two matrix engines](../examples/designs/atlas/spec/nums.py)
share a `NarrowDot` but use different rules. `rounded_mac` rounds every step.
`anchored_sum` aligns products, wraps the integer sum and rounds at the end
of the instruction. A `Vertical` lane mapping declares which port changes direction.

In the [block-scaled example](../examples/designs/mx_gemmini/spec/nums.py),
`ScaledDot` shares one scale, accumulator and set of lane schedules across
`BlockProduct` declarations. Each schedule lists its mesh widths and the groups
of lanes that precede the accumulator-precision tail. For example,
`LaneSchedule((6,), groups=((2, 4, 3),))` assigns the first two lanes four
exponent bits and three fraction bits. Four lanes use accumulator precision.
A missing or repeated mesh, or a prefix leaving no final accumulator lane, is an error.
The typed product limit supplies both the description and the identifier used by
the virtual dialect. Keep the decoder's expert and cache choices in the
[application study](../examples/designs/mx_gemmini/spec/app.py).

Pass `BinaryFloat` values directly to `numerical_contract`. The exporter writes
their storage records. For scaled arithmetic, `dot.contract(..., lane_bits=16,
zero_seed=(dot.direct,), extra_formats=...)` derives operand, accumulator and
lane-storage entries from the same products as the reductions. Declare only
the additional formats and initial states guaranteed by the hardware.
Merlin rejects a seed for an undeclared product, a name collision and a
container narrower than an arithmetic lane.

### Working in an editor

Open `$OUT/editor/design.code-workspace` in VS Code. The build task runs strict source checks and effect validation. Open `declarations.md` for links to the top-level classes and functions in each source file. The generated `design_fields.pyi` exposes instruction and payload fields for completion in editor scratch files. For example, use `from design_fields import CONFIG` in a type-checking context to browse `CONFIG.load`. Keep these static declarations out of runtime imports. Regenerate after changing a layout.

### Trace one command and one calculation

Three Gemmini moves share a [register layout](../examples/designs/gemmini/spec/isa_encoding.py). Their function codes select different load settings. The [ISA](../examples/designs/gemmini/spec/isa.py) binds the context explicitly.

```python
@command.variants(
    (tiles.MVIN2, last.load[1]),
    (tiles.MVIN, last.load[0]),
    (tiles.MVIN3, last.load[2]),
)
def move_in(host: Host, destination: Local) -> None:
    context = destination.setting
    # The remaining body checks the source and applies the selected conversion.
    ...
```

Decode position alone would give the first command the wrong bank. The [RoCC catalog](../src/merlin/contracts/isa/rocc.py) uses a 32-bit instruction word, a seven-bit function code and source-register payloads. [RV32](../src/merlin/contracts/isa/rv32.py) describes direct register operands. Both use [shared fields](../src/merlin/contracts/isa/fields.py) and the [codec](../src/merlin/contracts/isa/encoding.py).

In [Gemmini numerics](../examples/designs/gemmini/spec/nums.py), the port annotations give signed widths.

```python
from typing import Annotated
from merlin.contracts.numerics.integer import equation

Element = Annotated[int, 8]
Partial = Annotated[int, 20]

@equation
def mac(a: Element, b: Element, previous: Partial) -> Partial:
    return previous + a * b

assert mac(1, 1, 524287) == -524288
```

For i8 inputs and a 20-bit partial sum, `524287 + 1` wraps to `-524288`. The accumulator adds partial sums in 32 bits. A narrow exit optionally applies ReLU, multiplies by a positive finite binary32 scale, rounds ties to even and clips to i8. [Notebook 01a](../examples/tutorials/01a-nums-to-torchao.ipynb) follows the separate input quantizer into TorchAO.

### Reading sw.py

Subclass [Architecture](../src/merlin/contracts/architecture.py) with the same configuration
and ISA types that the loader selects. Each section has a checked signature.

| Section | Return type | Hardware facts |
|---|---|---|
| `storage()` | `Storage` | Physical views, address units and managed banks |
| `compute()` | `Compute` | Matrix engines, vector rules and readout |
| `transfers()` | `Transfers` | Movers, limits, occupancy and explicit moves |
| `execution()` | `Execution` | Issue, completion and shared resources |
| `interface()` | `Interface` | Instruction transport and hardware-imposed traversal |
| `dataflow()` (optional) | `Dataflow` | Permitted handoffs and issue constraints |
| `profile(profile)` (optional) | `Option` | The profile of a verified build |

For a scalar port, declare its numerical operations once on the port. Use
`port.mapping(memory, semantics=..., tile_rows=...)` in `compute()`. Merlin derives the
lane count from the address unit and element width and checks live storage. A profile
does not add operations. Its digest is recorded with the design.

Merlin provides `self.cfg` and `self.isa`. Within sections, use `self.memory`, `self.engines`,
`self.links` and `self.issue` to refer to the other declarations. The base class evaluates
them once per instance. It generates `target()` and `traffic()` from those objects. The
linter rejects overrides of these generated views. Older module factories and older
`Software` subclasses remain readable. Use the [small independent design](design-walkthrough.md)
for a complete example with a single transfer.

```sh
merlin design inspect examples/designs/mx_gemmini/spec --architecture --control
```

The report joins ISA operand equations to the same checked transfers and hardware loops
used for CCA. `state_consumers` lists possible consumers of configuration fields. A bank
selector qualifies a field, and the controller section gives the reset values and
conditional invalidations. The paths describe source and destination pairs for each
individual output. Availability, guards, aliasing and arbitration still constrain a
particular execution. The effect scope distinguishes unknown local access from an
explicit declaration of no local access. A footprint entry can itself be conditional.

`Compute.regions` names the linear work a unit accepts beyond its own reduction. Each
[LinearRegion](../src/merlin/contracts/programming.py) gives the input formats, weight range,
number of terms and command stages. Placement offers a row to a compiler that declares support for it.

The software view may also state `host_work_limits`, which replace the defaults of
`merlin oot qualify --limit-host-work`: `arithmetic_per_element` (1.0), `float_per_element` (0.25)
and `data_bytes_per_output_byte` (0.5). A limit that it leaves out keeps its default.

### State and transfers

For a tagged DMA pair, use `TaggedChannel.from_wait(isa, beat_bytes=beat, address_bits=bits)`.
The wait controller identifies its two operations. Their read and write operands
determine the direction. The upper host address must come from a separate
unconditional configuration. Supply `wait=` when several wait controllers exist.
See the [independent channel example](../tests/unit/contracts/test_tagged_channel.py)
where the store appears first.

For a block stream, pass a `HostInterface` to `BlockStream`. Declare the retained
configuration, control instructions, loads and stores. Each projection binds
the declaration to the selected ISA and builds a fresh command view.

| Declaration | What the architect specifies | What Merlin resolves |
|---|---|---|
| `Retained.writes` | Output selector and supported direct modes | Full update guard and fields fixed by the encoding |
| `TileLoad` | Width, element size, copied fields and additional guards | Shape, source address, pitch and bank from host reads |
| `PlaneLoad` | Command and direct operands | Two plane selectors and the unmanaged path from the acquisition rule |
| `TableLoad` | Packed table geometry and transfer command | Base, count and entry width shared by the consumers, guarded by the configuration case |
| `RowStore` | Local source selection, row layout and auxiliary writes | Host transfer geometry and any shared local write |

A sequencer can sample the same state as a direct load. For example, inside
a sequencer with `grid` and `codes` declarations, the left operand path is

```python
a = self.load_port("MVIN")
panels = PanelLoads(self.grid, {
    a.command: self.codes.load("lhs", v.A, a.pitch, transpose=v.transpose_a),
})
```

The author chooses the operand and transpose rule. The pitch follows the
host read in every active case. Cases that read different pitch banks require
a more specific model. Merlin rejects an ambiguous binding. A second retained
operand such as a gain can read a different bank without changing the pitch.

When store-visible state changes, distinguish program order from dispatch time.
`Execution.fenced` takes a source and `StoreUpdates` for each category. A
`Retained` declaration also supplies `full_update(isa)` for a guarded writer.
The architecture report exposes the selected writers, forms, predicates and
citation in `store_updates`. These facts describe a store's view of state.
They do not establish a host completion event or authorize a reordering.
See the [execution example](../tests/unit/contracts/test_execution_updates.py)
and the [host interface tests](../tests/unit/contracts/test_host_interface.py).

For a reservation station, `Execution.reserved` distinguishes local row writes
from store dispatch. A tagged execution binds its wait to the ISA that owns the
channel. For independent arbitration, `IssueSelectors` assigns each queue a
resource with capacity one. A scheduler can reserve these resources and check
a dependency separately. Two different queues may still contend for an
execution unit, a bank or another port. The declaration gives an upper bound
on grants and says nothing about achieved overlap. See the
[selector and completion checks](../tests/unit/contracts/test_issue_selectors.py).

### Matrix operands and reduction groups

Use `Matmul` from `merlin.contracts.controllers` for a sequencer whose bounds
count square tiles. The three axes are output rows, output columns and
reduction depth, in that order. The domain projects them onto each panel.
`Matmul` from `merlin.contracts.applications` describes an application shape.

```python
domain = Matmul(v.y, v.x, v.depth, tile=lanes, offset_limit=limit)
groups = domain.grouped_along(v.depth, elements=block_size, step=v.tiles)
constants = Equations(groups.constants)
result = domain.paired(rows=v.pair_y, columns=v.pair_x,
                       columns_per_unit=2, address_limit=address_limit)
```

In a sequencer method, bind panels to the commands that fetch them.

```python
left = self.load_port("FETCH")
right = self.load_port("FILL")
reads = self.domain.loads(
    lhs=PanelRead(v.input, via=left, format=self.codes),
    rhs=PanelRead(v.weights, via=right, format=self.codes, trim=False),
)
```

The panel base also names its outer stride and skip flag. For example,
`v.input` uses `v.input_stride` and `v.skip_input`. A zero base suppresses
the load. Set `trim=False` only for a port that fetches the full tail.
For `domain.stationary("rhs", stages, enabled=...)` the array uses
`x * depth` distinct right panels and visits each one `y` times.
The declaration describes a physical reuse rule. Choosing loop bounds,
software tile shapes and placement remains the compiler's job.

`grouped_along` implements complete reduction groups. For four lanes and
sixteen elements per group, three depth tiles make zero complete groups,
four make one and eight make two. A pitched scale transfer can still
request one physical row when the group count is zero. Codebook repetition
uses the original group count. `ScalePlane` names the base, the shift in
bytes per lane and the command enable. The port supplies address, pitch
and row counter widths. Only enabled requests must satisfy the guards.
`PackedTable.buffer` checks the rounded transfer against a physical
window sized in native entries.

For an accumulator that folds several column groups into one physical row,
pass `fold=` to `paired`. Partial physical groups make the active command
count unknown. When the factor exceeds one, the normal column pitch is
insufficient to reconstruct the host byte ranges. Merlin leaves those
ranges unbounded until the design supplies a matching physical layout.

For a convolution whose loader reads a full stride per output, use
`sweep.window(stride=..., dilation=..., vertical=..., horizontal=...)`.
Pass the returned equations into the stage and its shape into the image
read. Clipping accounts for both sides of each spatial axis.

Run the [independent matrix example](../tests/unit/contracts/test_matrix_domains.py)
and the [named register example](../tests/unit/contracts/test_named_ports.py)
with the following command.

```sh
python -m pytest -q tests/unit/contracts/test_{matrix_domains,named_ports,issue_selectors,raster_product}.py
```

### Hardware-controlled work

First describe the setup commands, launch, slots and reset rules in `isa.py`. If the
physical decoder uses a different name for an instruction, attach that name to its
encoding, for example `FETCH = Command(2, layout, rtl="READ_PORT")`. A second alias
table in `sw.py` would duplicate the decoder. Merlin checks the names before
hardware facts are available. The physical binding still checks mask and match.

Import hardware declarations from `merlin.contracts.controllers`. Choose the
smallest declaration that describes the mechanism.

| Hardware fact | Declaration | Merlin derives |
|---|---|---|
| One operand comes from a register loaded by setup | `PreloadedRows` | Required sentinel bits, holding register, accumulation and stride fields from the product case |
| A matrix port has a base, outer stride, burst pitch and skip bit | `Panel` | Null and skip handling, enabled tile transfers |
| A retained operand is shared across tiles | `TiledProduct.stationary` | Product counts and independent host read and write bounds |
| Several ports read contiguous tile groups | `PanelLoads` | Enables, burst counts, addresses and address-width guards |
| A weight tile slides over byte images | `Stencil`, `Sampling`, `Pooling` | Filter reuse, input halo, pre-pool extents and output writes |
| A controller pairs tiles or splits output beats | `PairAxis`, `TileWrite`, `Raster` | Iteration counts, odd tails and final beat conditions |
| A store selects raw or scaled output | `ScaledRows` | Banked load pitches and the scale, activation and pitch used by the store |
| A transfer format selects both width and burst size | `PanelFormat.select` | The paired byte and burst limits under the same condition |
| Two axes can pair independently | `PairedTiles` | Loop counts, odd tails, partial beats and output bounds |
| A filter group remains resident across the output raster | `RasterProduct` | Issue counts, clipped input geometry and dense or depthwise weight transfers |
| One store emits raw or converted rows and auxiliary bytes | `DualReadout`, `InterleavedRows`, `Sideband` | Source guards, split rows, whole beats and auxiliary traffic |
| Several effects share a logical row view | `RowBuffer` | Backing storage, row count and byte width for DMA, conversion and vector commands |
| A launch has a custom state machine | `Sequencer` with `Stage` groups, or a single `Sequence` | Checked setup fields, ordered equations, command totals and conditional invalidations |

Use the [matrix and convolution declarations](../examples/designs/gemmini/spec/sw.py)
for stationary products. The [block-scaled example](../examples/designs/mx_gemmini/spec/sw.py)
shares setup roles between the engine and the controller. A role names a particular
command even if another register has identically named fields.

For a family with fields only, name roles in the `sequencer` declaration,
for example `sequencer(Layout, launch=Layout.GO, slots=2, bounds=Layout.RANGE)`.
Read `isa.registers("GO").bounds` in the software view. Roles bind actual
command objects and survive changes in declaration order.

Name each port where the ISA declares the command. For example, these two
commands both have a field named `n`.

```python
group = isa.sequencer(launch=Layout.GO, slots=1)
group(Layout.OFFSET, "Set shift", port="offset")
group.setting(Layout.SIZE, "Set size", port="size")
group(Layout.GO, "Launch")
```

In the corresponding `Sequence`, read `self.registers.size.n` and
`self.registers.offset.n`. The engine can request `group.settings("size")`.
The order of declaration does not change which register each expression reads.
Existing catalogs can use `Setup` on the sequence instead. Defining both is an error.

The [packing example](../examples/designs/mx_gemmini/spec/nums.py) defines the
format selectors once. The hardware description selects which state feeds each
selector. The precision of a lookup entry, the number of codes per tile and
the number of bus beats are distinct quantities. A packing rule alone cannot
establish that a format is enabled on the current hardware.

### One request, several projections

Use `LoopInputs.panels` to pair a panel base with its outer stride. A bare
address has no stride. Each named pair supplies the symbols `src` and
`src_stride` for the corresponding transfer. Keep the pitch **within** a
burst separate. It can come from live command state.

```python
r = self.registers
inputs = LoopInputs.panels({"n": r.size.length}, src=(r.size.base, r.size.step))
```

In the [four-lane example](../tests/unit/contracts/test_staged_sequence.py),
an optional lookup uses a single command even when it reads several bus beats.

```python
table = PackedTable(entries=8, beat_bytes=4, count_bits=3, null_disables=True)
fetch = loads.fetch(
    limit=v.limit,
    INDEX=(
        table.request("left", v.left, v.books, 4),
        table.request("right", v.right, v.books, 4),
    ),
)
```

```text
left and right base addresses
       │
       ├── non-null predicates ──► number of INDEX commands
       └── table size and beat ──► conditional byte ranges and counter bounds
```

With seven tables of eight four-bit entries, each enabled port reads 28 bytes.
Two active ports issue two commands. Eight tables need eight beats, outside a
three-bit counter. The footprint then fails its bound even if the number of
commands is known. An unknown address can leave the count unknown.

Use `PitchedPlane` only when an encoded zero pitch means a contiguous row
and zero rows means one. Supply fields from the actual register layout.
`PairedTiles.store` shares its enable between host request counts and byte
ranges. A local write has its own enable and can split without issuing a
host data write. Declare any auxiliary writes explicitly.

A `Sequencer` returns a tuple of `Stage` declarations. Merlin combines the
equations in dependency order and checks for duplicate definitions. Give the
launch one read footprint and one write footprint, each with its own guards.
Use `footprint()` for a known empty direction. A missing direction is an error.
Stage order does not establish overlap, completion or timing.

`ResidentProduct` selects its controller and names the setup ports used on the
resident path. Merlin checks the ports against that launch, including the two
bounds and unused addresses. `BlockStream` derives the launch and vector
bindings. Direct readout requires a bound, enabled setting.

Run the standalone examples from the repository root.

```sh
python -m pytest -q tests/unit/contracts/test_{host_interface,execution_updates,tagged_channel}.py
python -m pytest -q tests/unit/contracts/test_{sequence,staged_sequence,resident_product,scaled_dot}.py
python -m pytest -q tests/unit/contracts/test_{row_products,packing,paired,raster_product}.py
```

Only declare what the sequencer forces. Leave software choices such as grouping,
fusion and prefetch distance to the compiler author. An issue count and a bounded
host range have separate guards. For example, an orientation change may preserve
the number of products while invalidating a contiguous transfer model. A count
provides no evidence about overlap, arbitration or completion. Keep the analysis
conditional when only some layouts or modes have a verified projection.

Inspect the [complete example](../examples/designs/atlas/spec/sw.py) from the repository root.

```python
from examples.designs.atlas.spec.config import CONFIG
from examples.designs.atlas.spec.isa import CATALOG
from examples.designs.atlas.spec.sw import AtlasSoftware

device = AtlasSoftware(CONFIG, CATALOG)
print([unit.name for unit in device.target().dot])
print(device.traffic()["roles"]["compute"])
```

Use `RegisterProducts` for engines sharing registers and a common instruction interface.
`VectorTransfer` checks aligned transfers against bank boundaries. `WindowAxis` describes
a sampled spatial axis. `Traffic.add` binds a command to its role, local effects and host
transfers together. Omitting a local effect leaves it unknown. Passing an empty effect
explicitly asserts no local access. `BlockOutputs.from_command` checks the encoding before
deriving paired storage from Boolean selector cases. A flow edge indicates a permitted
handoff. It makes no promise about fusion, placement or overlap.

For concurrency, use `parallel(a, b)` only with evidence of independent issue. Use
`exclusive(a, b)` for a capacity-one shared resource. `b.requires(a)` requires prior
completion of a producer. Combine these declarations with `dataflow(...)`. The standalone
`check_issue(flow.record(), active, completed)` checks one proposed issue group against
those declarations. It does not model backpressure or select a schedule.

Choose a [command port](../src/merlin/contracts/isa/ports.py) in `config.py` when the design uses one
of the supported execution models. `HostPort` declares the bus and host ABI. Its logging and exit
symbols are explicit assumptions for lifting a particular runtime. `WordPort` describes a stream
of 32-bit little-endian device words addressed by word index. Merlin emits catalog paths,
selector ranges, source signals and image metadata from those declarations.

For a regular product loop, keep dimensions, issue counts, configuration overwrites, reads and
writes in a single `ProductLoop`. The loop obtains its slot count and setup commands from the ISA.
The issue-count predicate and address bounds can differ. Coverage of one does not establish the other.

For a loop with extra control fields use [Launch](../src/merlin/contracts/isa/traversal.py).
Each launch owns its input ports, ordered equations, issue predicate, counts, overwrites and DMA
footprints. `Launches.bind(isa.controllers, stages, GO=loop)` checks that every launch has a
definition and takes its slot count, setup commands and reset values from the supplied ISA.
A later equation cannot redefine an earlier input. Only include actions that hardware performs.

Define physical geometry once in `config.py`. In `sw.py`, select a logical element width
with `Memory.view`. A physical store can have several valid element widths. If the bank
count is unknown, use `SRAM(..., banks=None)` and leave bank mapping unspecified.

```python
from merlin.contracts.hardware.storage import BankedMemory
from merlin.contracts.programming import Memory

ram = BankedMemory.from_lanes(1024, banks=4, lanes=32, bits=4, rtl="ram")
halves = Memory.view("halves", ram, format="half", bits=16)
assert halves.row_elements == 8
```

For an array transfer pair each count with its byte pitch, outermost first.

```python
from merlin.contracts.formulas import Symbols
from merlin.contracts.isa.equations import Axis, Bytes, walk

v = Symbols()
image = walk(
    "image", v.base,
    Axis(v.batches, Bytes(v.frame_pitch)),
    Axis(v.height, Bytes(v.row_pitch)),
    Axis(v.width, Bytes(4)),
    width=Bytes(4),
)
```

Each position accesses four contiguous bytes. The same axes work for a cropped region,
padded row stride or permuted layout. A missing pitch fails at construction. Use
`within(shape, bounds)` and `positive_counts(bits, *extents)` for hardware limits.
For register operands, `RegisterRows("bank_{engine}", rows)` binds the decoded engine
selector to a storage name. Leave partial writes out of whole-register producer claims.

`PairedRows.blocks` separates a final short block. Use `BeatAxis(..., complete=n)` on an axis
where only the first `n` groups receive the second beat. For block quantization,
`BlockOutputs.paired_rows` compares packing and tiling against each Boolean encoding
combination, including rejected ones. This check accepts up to twelve Boolean selectors
and requires each case to resolve every selector. It checks storage modes only.

`LaneOps.select` uses the mathematical identity and numerical rule attached to each selected
ISA case. It refuses ambiguous rules. Explicitly list the checked mappings in `mappings`.
Use `references` for numerical witnesses. These equations leave scheduling to the compiler.
See the [standalone positive and negative examples](../tests/unit/contracts/test_physical_dsl.py).

### Describe a hardware path

The two Atlas matrix units have different arithmetic. Both write results that the vector
unit can read. Declare this once with typed Python objects. The names in each tuple refer
to existing mappings. Each mapping keeps its own numerical rule and instruction binding.

```python
from merlin.contracts.dataflow import Engine, dataflow, handoffs

systolic = Engine("systolic", ("mxu0_matmul",))
tree = Engine("tree", ("mxu1_matmul",))
vpu = Engine("vpu", ("subtract", "relu"))
path = (systolic | tree).feeds(vpu)

assert handoffs(path.record(), {"mxu1_matmul"}, {"subtract"}) == [["tree", "vpu"]]
assert not handoffs(path.record(), {"relu"}, {"mxu0_matmul"})
```

Return `path` from `dataflow()`. The [Atlas declaration](../examples/designs/atlas/spec/sw.py)
binds the full set of candidate vector mappings. `merlin design inspect examples/designs/atlas/spec`
prints the resolved paths. A path permits a producer and a consumer. A standalone vector
operation needs no matrix predecessor. A matching edge leaves operand formats, rounding,
register hazards, synchronization and the observability of intermediates to be checked.

A longer route such as `reader.feeds(left | right).feeds(writer)` creates four adjacent
edges. It grants no direct path from reader to writer. In `app.py`, a recurrent dependency
has different requirements. For example, `prefill.initializes(decode, cache, label="KV")`
checks the initial transfer and checks that each decode produces the state for its successor.
Use `unqualified_model` to describe a capture whose checkpoint, dataset or acceptance
criteria are still open. Such a capture cannot establish model quality.
The shared `Capture.resnet50()`, `Capture.tiny_llama()` and `Capture.smolvla()`
presets supply the phase names and, for SmolVLA, recurrent dependencies.
Add them to `probes` in `app.py`. A design with pinned datasets and quality
metrics can supply the complete `Model` declarations for those same applications.

A design that allows independent work on two engines can declare
`dataflow(path, parallel=((systolic, tree),))`. Only assert this with hardware evidence.
A parallel group gives permission to consider simultaneous work. Resource reservations,
availability of operands and measured execution determine what actually overlaps.
The Atlas example leaves this field empty.

* Test generation records the declaration in `operations.json`. During program qualification,
  `candidate_handoffs` joins it to direct producer-consumer edges of the placed graph.
* CCA joins decoded instruction candidates to resolved storage dependencies. `phase.json`
  includes the declaration, a count of matching reads and up to four examples per pair.
  An unresolved read earns no match. The agent decides whether and how to fuse a region.
* To exercise the declaration and its negative controls, run
  `python -m pytest -q tests/unit/contracts/test_dataflow.py`.

Use similarly small declarations in other views. A packed control field can name its bits once
in `isa_encoding.py`. Both the decoder and a state guard use the resulting object.

```python
from merlin.contracts.isa.fields import Flags, bits

skip = Flags(bits("skip_stages", 7, 3), ("A", "B", "D", "ex", "store"))
assert skip.mask("A", "B", "D") == 7
assert str(skip.decode(prefix="skip_")["skip_store"]) == "bits(skip_stages, 4, 1)"
```

Use `skip.field` in the register layout. In `isa.py`, a sequencer names the launch
and state that clears on reuse. In `sw.py`, `isa.launch_inputs` checks the required
settings against that sequencer. Its roles identify inputs. They do not prescribe
a compiler schedule. For a two-beat bus, `PairedRows` derives both transfers including
the uneven final row. The hardware author supplies the split condition, byte width,
pitch, second-beat offset and enables.

### Check a proposed placement

[COSMA](https://arxiv.org/abs/2311.18246) studies how scheduling, scratchpad allocation and tensor replacement jointly affect off-chip traffic. A small piece of that problem arises even when the schedule and live buffers are given. Can a four-row transfer fit in eight rows with four rows occupied?

```python
from merlin.contracts.programming import Memory

local = Memory("local", 128, 16, 16, "byte", banks=2, bank_mapping="contiguous_rows")
layout = local.layout()
assert list(layout.starts(4, live=[range(0, 4)])) == [4]
assert list(layout.starts(4, live=[range(2, 6)])) == []
```

Each `range` is a live half-open interval of rows. In the second case each free span has only two rows. Use `local.layout(single_bank=True)` when a transfer must stay inside one contiguous bank. [RowLayout](../src/merlin/contracts/hardware/placement.py) also accepts alignment and guard rows. The command test generator uses this query when random sampling misses a free span. The compiler still decides which tensors to keep, evict or reload.

### Describe a traversal once

A [contraction](../src/merlin/contracts/iteration.py) relates named loop indices to the subscripts of two inputs and a result. The numerical update, its order and rounding still belong in `nums.py`. The matrix mapping in `sw.py` links to that equation through `MatrixCapability.equation`. Its `domain` uses the logical tile dimensions. The same projections can be bound to **counts of tiles** when describing a controller.

```python
from merlin.contracts.iteration import MATMUL

tile = MATMUL.bind(9, 11, 17)
assert tile.shape("lhs") == (9, 17)
assert tile.shape("rhs") == (17, 11)
assert tile.volume() == 9 * 11 * 17
assert tile.reuse("rhs") == 9
storage = tile.buffer("lhs", "a", "local", elements_per_row=16)
assert storage.rows == 18
```

Here each logical row starts on a fresh physical row. Pass the actual number of logical elements per row for the chosen packing. Scales, padding outside this layout and additional live copies require their own allocations. Reuse counts visits to the same index. Actual residency needs a storage and lifetime witness.

[TileGrid](../src/merlin/contracts/isa/traversal.py) pairs tile counts with padding in the same axis order. Bind each port once. Its burst width, number of requests and DMA regions then use the same geometry.

```python
from merlin.contracts.formulas import Symbols
from merlin.contracts.isa.equations import Address, Bytes
from merlin.contracts.isa.traversal import ProductStages, TileGrid
from merlin.contracts.iteration import MATMUL

v = Symbols()
grid = TileGrid(MATMUL.bind(v.i, v.j, v.k), (v.pad_i, v.pad_j, v.pad_k), v.tile, 1 << 32)
weights = grid.port("rhs", "weights", Address(v.base), stride=v.stride,
                    pitch=Bytes(v.row_pitch), element=Bytes(2), when=v.load,
                    transpose=v.transpose, trim=False)
burst = weights.burst(v.max_burst)
loads = weights.requests(burst)
reads = tuple(weights.regions(burst))
stages = ProductStages("prepare", "replace", "reuse")
counts = stages.stationary(grid.domain, "rhs", enabled=v.execute)
```

The example port always fetches complete row groups. Its outer stride counts elements and its inner pitch counts bytes. For a transposed request the projections and tails switch together. The controller must guard symbolic extents, valid padding, mode bits and nonzero burst limits, and supply the referenced fields. Pass the counts into `Controller.expand` and the regions into `footprint`. The stage rule applies only to hardware with one setup per product and one first use per stationary group. See [one implementation](../examples/designs/mx_gemmini/spec/sw.py) for load enables, precision guards and the separate readout protocol.

Use [Window](../src/merlin/contracts/isa/equations.py) for a dense rectangular slice. The address identifies the first element. The physical sizes of all inner dimensions determine the pitches. For a two-byte tensor with five rows per plane and eight columns per row the plane pitch is 80 bytes.

```python
from merlin.contracts.isa.equations import Address, Bytes, Window

window = Window((2, 3, 4), (5, 8), Bytes(2))
move = window.transfer("patch", Address(1024))
assert move.stride == Bytes(16)
assert window.last == Bytes(118)  # Start of the final two-byte element.
```

The language checks concrete extents at construction. For symbolic windows supply hardware bounds and guards. The current port primitive covers square tiles with two projected axes. Use explicit typed transfers for irregular or interleaved layouts. The portable software mapping currently accepts matrix products. Other single-reduction projections can be evaluated locally without introducing a new serialized operator.

### Typed transfers and scheduling

Use `Transfer` to distinguish a byte address, a byte width and row counts. The constructor checks the units and static extents. The binding checker resolves symbolic names. Run-time bounds and execution still need independent checks.

```python
from merlin.contracts.isa.equations import Address, Bytes, Rows, Transfer

start = Address(80).offset(Rows(3).pitch(Bytes(8)))
move = Transfer("image", start, Bytes(4), Rows(2), Bytes(8))
assert move.record()["address"] == 104
```

In `sw.py`, provide `resources=(Resource("port"), ...)` to `Execution` when the hardware establishes those limits. The optional `capacity` counts identical slots and `initiation_interval` sets their minimum issue spacing. Independent resources may operate simultaneously. The candidate supplies absolute start and completion cycles, resource occupancy in cycles, prerequisites and live buffer uses. Use `target.place(issues, buffers)` for a live target, or try this standalone example.

```python
from merlin.contracts.hardware.placement import RowLayout
from merlin.contracts.hardware.schedule import Buffer, Issue, Resource, place

plan = place(
    {"local": RowLayout(8)},
    [Resource("dma"), Resource("math")],
    [
        Issue("load", "dma", 0, 1, 5, uses=("a",)),
        Issue("product", "math", 2, 1, 7, uses=("b",)),
        Issue("store", "dma", 5, 1, 6, after=("load",), uses=("c",)),
    ],
    [Buffer(name, "local", 4) for name in "abc"],
)
assert plan.bases == {"a": 0, "b": 4, "c": 0}
```

The allocator searches simultaneous placements for a fixed schedule. A buffer remains live from first issue to last completion. Supply all uses, including external live-ins and observations. `ValueError` indicates malformed input or infeasibility. `TimeoutError` means the search budget ran out. This check neither predicts physical arbitration and backpressure nor selects an eviction policy.

A mapping with `IssueTiming` exposes `unit.product_issue(name, start)`. Pass this issue to `target.place` to check both the row port and the number of products in flight. Rows occupy the port through the final row launch. The tracker frees when the final result arrives. A whole-tile dependency waits through that cycle. These are the product constraints in the [slot checker](../src/merlin/verification/slots.py). Register hazards, row-wise forwarding, DMA waits, shared issue paths and physical stalls require their own evidence. A mapping without product timing refuses this query. For other machines use `Issue.also` to declare simultaneous resource reservations with separate durations.

## What the experiment agent chooses

| Constraint | Compiler decision |
| --- | --- |
| Rounding after each ordered update | Which loops can move without changing a result |
| Two physical weight slots | Whether to alternate slots and how early to prefetch |
| A load reserves a bank until completion | When a reader can consume it and when another load can reuse it |
| The application returns an intermediate | Which fused regions preserve that result |

The ISA tags sequencer setup and launch instructions with `hw_ctrl`. Put restrictions on the compiler in the study YAML.

```yaml
compiler:
  hardware_control: forbidden
```

The default is `allowed`. The study policy applies equally to every design. Turning it on leaves the generated machine catalog and its digest unchanged. Reserved and disabled forms stay unavailable under both settings. The preview lists the controlled instructions and policy exclusions. The compiler broker and grading processes receive the resolved policy.

## Bundled design packages

### Matrix units

```python
from merlin.contracts.authored import load_target

unit = load_target("examples/designs/atlas/spec").dot[0]
print(unit.tile, unit.weight_slots, unit.accumulators)
print(unit.tracker.last_result_cycles)
```

| Selected build | Instructions | First unit (M, N, K) | Weight slots | Accumulator tiles |
| --- | ---: | --- | ---: | ---: |
| [Gemmini](../examples/designs/gemmini/spec/sw.py) | 27 | 16, 16, 16 | 1 | 64 |
| [MX-Gemmini](../examples/designs/mx_gemmini/spec/sw.py) | 42 | 16, 16, 16 | Loop-managed | Unspecified |
| [Atlas](../examples/designs/atlas/spec/sw.py) | 99 | 32, 32, 32 | 2 | 2 |

Atlas reports 95 cycles from issue to the last result row for this unit. The other two units use hardware ordering. Queue occupancy can include waiting work. Use a trace to measure overlap.

Keep address units explicit. On Gemmini a scratchpad row holds 16 operand bytes and an accumulator row holds 64 bytes. Atlas VMEM addresses count four-byte words. A physical `storage_resources` entry, such as scale memory, names the RTL fact for bytes, banks, row width and depth. Check logical indexing and bank conflicts separately.

<details>
<summary>Elementwise operations, row programs and marked moves</summary>

* [Elementwise mappings](../src/merlin/contracts/numerics/elementwise.py) describe lane operations, saturating sums and pooling. A declared BF16 NaN word fixes the result for NaN inputs. The lane computes in f32 and rounds once. A row reduction broadcasts across a power-of-two column count.
* A scalar function may read one BF16 word and a literal byte or signed i32 cell, or two i32 cells. Its output can be BF16, E4M3 or i32. The verifier limits the expression graph to 128 distinct nodes. A maximum reduction can carry a signed seed between tiles.
* A row program names inputs, then stages such as `[result, instruction, lhs, rhs]`. Operands refer to earlier values or 16-bit literals. The last stage returns the result. Each instruction needs a unique full-tile mapping.
* A [move group](../src/merlin/compiler/discovery/moves.py) copies bits into complete tiles using supported views, slices, transposes, concatenations or positive-zero fills. The backend marks members and ordered outputs with `mark(members, outputs, group, name)`. Merlin rechecks the element mapping after normalization. Changed or out-of-block groups stay on the host. If all marks disappear, compare emitted calls with the original groups. The digest alone cannot catch swapped source values.

</details>

### Reuse arithmetic without choosing a schedule

[Atlas numerics](../examples/designs/atlas/spec/nums.py) declares equations and pins exact unary lookup tables by digest. A table maps each unsigned BF16 input word to one little-endian output word, totaling 131,072 bytes. Merlin reads verified entries from the numerical cache first. If an entry is absent, it looks up the same digest under bundled designs’ `provenance/tables/` directories. Corrupt entries fail closed. The ten bundled Atlas tables work offline without filling the cache.

To package a new design’s measured outputs, pass a directory of raw or gzip-compressed tables. The importer verifies the full set against `bf16_tables(...)` before writing any output. File names and simulator paths have no semantic meaning.

```sh
merlin design import-numerics "$DESIGN/spec" "$TABLE_DIRECTORY" --bundle "$DESIGN/provenance/tables"
```

The importer checks length, digest and declared sign symmetry. Without `--bundle` it caches bytes in `out/numerics/` or `MERLIN_NUMERICS_DIR`. The spec itself loads offline. For conversion equations, [BinaryFloat](../src/merlin/contracts/numerics/declarations.py) handles normalized significands. The author specifies subnormals, saturation, rounding, exceptional values and scale application.

### Unnamed bits and controller state

`Padding()` reserves unnamed bits as zero. Declare ignored masks explicitly. A permitted all-ones sentinel applies only across the declared mask. Overlapping, incomplete or out-of-range masks fail validation. The encoder emits canonical zero padding.

### Which commands run under hardware control?

Describe **who issues the next command** separately from **who may use that feature**.
A setup instruction writes state, a launch samples that state, and a hardware sequencer generates internal operations.
An ordinary operation may take many cycles or wait on another engine without being a sequencer.

| Decision | Where to make it |
| --- | --- |
| Which bits select a command or a reserved encoding? | Group the command layouts in `isa_encoding.py`. |
| Which command launches the controller? Which state survives reuse? | Declare a sequencer in `isa.py`. Supply the slot count and any exceptional clears. |
| Which effects are visible at issue or completion? | Bind the issue effect or channel wait in `isa.py`. |
| What arithmetic does a product perform, and in what reduction order? | Write the numerical equation in `nums.py`. |
| What work is forced by a launch? | Use the decoded inputs in `sw.py` for expansion, physical addresses, resource limits and completion. |
| What tiling, overlap and software schedule should be used? | The compiler author chooses from the legal alternatives. |

Here is a standalone scanner. The two registers set the endpoints. On slot reuse the first endpoint clears and the last one persists.

```python
from merlin.contracts.isa.rocc import Command, InstructionCatalog, SourceRegisters, sequencer, word

class Encoding:
    rocc = word(0x2B, xlen=32)

    class Scan:
        WINDOW = Command.pair(1, "first", "last")
        GO = Command(3, SourceRegisters(), description="Start a scan")

class Scanner(InstructionCatalog):
    encoding = Encoding
    scan = sequencer(
        encoding.Scan, launch=encoding.Scan.GO, slots=2,
        clear=((encoding.Scan.WINDOW, ("first",)),),
    )

scanner = Scanner()
assert all(row["hw_ctrl"] for row in scanner.build())
assert scanner.controllers["GO"]["configured_by"] == ["WINDOW"]
```

Use a family containing only the launch and its settings. For a configuration-dependent encoding, call
`self.sequencer(launch=..., slots=...)` and register the members on the returned family in decode order.
Merlin derives the setup list, tags the family and validates the reset fields.
Reserved and disabled entries remain recognizable and cannot configure a slot.
A whole command in `clear` resets its fields to zero. A pair names a subset. Both clear the presence flag.
An unset field has no assumed value. Use the lower-level `launch` protocol for explicit nonzero defaults.
A slot count gives no guarantee that two operations execute simultaneously.

To inspect a study restriction outside the runner, set `MERLIN_EXCLUDE_HW_CTRL=1` for a single command. This mirrors the broker setting. Older serialized designs can also carry fixed exclusions. The study cannot restore a prohibited instruction.

```sh
merlin design inspect "$SPEC" --control | jq .control
MERLIN_EXCLUDE_HW_CTRL=1 merlin design inspect "$SPEC" --control | jq .control.excluded_by_policy
merlin design lint "$SPEC" --python --effects
```

For a channel protocol use `self.issue.controller("WAIT", wait(["GET", "PUT"], channel="port"))` inside the catalog.
A wait completes prior issues on its channel. Use `self.issue.on` for issue gaps, settings loads and gated plane transfers.
Attach effects before export. Assembly rejects a modified ISA that disagrees with its catalog.
Replay one invocation on one `Controllers(design.isa)` instance. Supply source values through `registers` or a native `scalar` map.
A snapshot identifies each setting's writer. A reset has no writer.

For a finite protocol with no matching primitive, use [guarded transitions](../src/merlin/contracts/isa/automata.py).
For example, a two-entry queue accepts a push only when there is space.

```python
from merlin.contracts.formulas import Symbols
from merlin.contracts.isa.automata import Transition, machine

v = Symbols()
depth = v.state.depth
queue = machine(
    Transition("PUSH", {"depth": depth + 1}, when=depth < 2),
    Transition("POP", {"depth": depth - 1}, when=depth > 0),
    Transition("RESET", {"depth": 0}),
    registers={"depth": (2, 0)},  # bit width, reset value
)
```

Attach the rule with `self.issue.controller("PUSH", queue)`. Commands must have unambiguous active layouts.
All updates read the previous state. No enabled rule means refusal. Two enabled rules or an overflowing update are errors.
Qualification enumerates reachable states and referenced raw input bits within a transition budget.
This tests the declaration itself. Independent traces are still needed to qualify a particular implementation.

### Derive storage and contention from declarations

* `LoopInputs` binds named shape, address and stride equations once. Use `ports.axes` for the port names and `ports.values` for the equations. Duplicate roles fail validation.
* `RowDMA.derive` and `BlockOutputs.derive` recover geometry from compatible instruction cases. Keep physical constraints such as the DMA beat width separate from logical block sizes.
* `IndexedTransfer` describes a finite iteration domain, byte offset, contiguous byte width and optional predicate. For example, `Bytes(2 * (v.x ^ (v.y & 7)))` permutes eight two-byte columns. Unknown extents, address wrap or excessive enumeration leave the footprint unbounded.
* `arbitrate(target.issue_resources, queues, policy="round_robin", blocked=..., holds=...)` replays in-order queues. Each queue may issue once per cycle. Blocked ports refuse new grants. A hold extends service while preserving outstanding reservations. Pass the resulting issues to `target.place` to check buffer lifetimes. This requires a supplied arbitration policy and stall evidence. It cannot infer physical timing from command order.

See the [runnable tests](../tests/unit/contracts/test_behavior.py) for the scanner, queue, indexed transfer and conflicting resource requests.

## Inspect and generate a test

```sh
merlin design generate "$SPEC" --case three_panels --out "$OUT/three-panels"
```

Gemmini computes `[16,48] × [48,16] → [16,16]` over three 16-term panels. Inspect `program.mlir` for signed extensions and `test.json` for deterministic inputs, exact outputs and source identities. The generator checks the input bounds, partial sums, minimum storage and agreement with a wider product. The minimum allocation covers two operand tiles and a result tile. A complete buffering schedule needs further checks.

## Compare a spec with elaborated RTL

Set `HW` to generic CIRCT HW IR with source locations, or replace `--hw "$HW"` with `--fir "$FIR"` for elaborated FIRRTL.

```sh
merlin circt extract --design "$SPEC" --hw "$HW" --out "$OUT/facts"
merlin circt coverage "$OUT/facts" --design "$SPEC" --commands "$SPEC" \
  --out "$OUT/coverage.json"
```

The [coverage report](../examples/tutorials/02a-rtl-and-numerical-validation.ipynb) distinguishes confirmed facts, missing evidence and RTL observations without a binding. Re-extract facts after changing the build or selected ports.

### Qualify instruction effects

```sh
python -m merlin.testgen.qualification.suite "$SPEC" --facts "$OUT/facts" \
  --commands --out "$OUT/probes"
python -m merlin.testgen.qualification.replay "$SPEC" --facts "$OUT/facts" \
  --out "$OUT/replay" "$CAPTURES"/*.json
```

The suite reports unresolved obligations before exiting nonzero. Inspect `operations.json` by form for operands, persistent settings, mappings and parallelism limits. Read `obligations.json` for missing bindings. Compare claims with `commands/streams.json` for each actual program and engine. Add `--engine "$ENGINE"` to run observable programs.

Replay reads a `commands` array with `word`, optional `pc`, and `rs1`/`rs2` or a `scalar` map. It recomputes transitions and memory effects. Verify `source_matches` before attributing results to the current spec. [MX controller assumptions](mx-controller-effects.md)

### Make instruction results observable

A probe must change a known byte when the tested command runs. Compare it with a second program that omits that step and its settings. For simultaneous results declared with `write_outputs`, each destination must show a difference in its own readback interval. All results read pre-command state. Overlapping writes are refused.

An unreadable weight slot can feed a product whose output is readable. A fixed address can still use varied host data and a known initial value. Gated transfers require a completion witness. For setting-only instructions, `load_setting` declares the bank, latency and issue interval, while `issue_gap` advances the issue clock.

<details>
<summary>Replay checks and device prerequisites</summary>

Run portable controls from the repository root.

```sh
python -m pytest -q tests/unit/test_no_target_names.py \
  tests/unit/test_spec_portability.py tests/unit/test_command_probes.py
```

* [Native images](../tests/integration/contracts/test_native_command_probes.py) require `MERLIN_TEST_NATIVE_PROBES=1`, `MERLIN_IMAGE_RUNNER` and its `MERLIN_IMAGE_RUNNER_SHA256`. Check both halts, guards and the changed byte. Prediction-only runs can use different buffer addresses.
* [Resident scales](../tests/integration/contracts/test_resident_scales.py) uses `MERLIN_TEST_MX_CHAIN` and the matching Chipyard headers. The ordered reference preserves partial results between panels. Reversing the panels tests sensitivity to rounding.
* [Loop DMA](../tests/integration/contracts/test_controller_dma.py) compares predicted host ranges against ELF symbol extents. This checks coverage of addresses. For command order, [replay an isolated controller](cca-schedule.md#inspect-a-hardware-loop) and run `python -m merlin.testgen.qualification.controller_order --help`.

</details>

## Export a portable snapshot

```sh
merlin design export "$SPEC" --out "$OUT/spec"
merlin design machine "$OUT/spec" --out "$OUT/machine"
```

### Loading and exporting

`load_design(path)` assembles trusted bundled packages and reads external directories as flat data. `write_design(design, fresh_path)` exports the views and source hashes. Keep untrusted Python outside the bundled tree.

## Current scope

An integer reference checks the declared domain. A floating reference checks the sampled tile and exact update order. An encoding round trip checks the fields. None alone establishes a complete application result. See [test generation](design-derivation.md), [proof capsules](derivation-capsules.md) and [native validation](../examples/tutorials/02b-dispatch-and-native-validation.ipynb).
