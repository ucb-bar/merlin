# Load and export a design

After this page you can load a design in Python and hand it to another tool as data.

## Load

Merlin combines the six files into five validated views: configuration, ISA, numerics, software and application. A field that `sw.py` reads but **`isa_encoding.py`** never declared fails here.

```python
from merlin.contracts import load_design
from merlin.contracts.authored import load_target

design = load_design("examples/designs/gemmini/spec")
print(design.name, len(design.isa["instructions"]))       # gemmini 27

unit = load_target("examples/designs/gemmini/spec").dot[0]
print(unit.tile, unit.weight_slots, unit.accumulators)    # (16, 16, 16) 1 64
```

`load_design` returns the views as data. `load_target` returns the live object that `sw.py` builds, which you ask about tiles, slots and timing.

Only bundled designs run as Python: the spec directories under `examples/designs/` of your checkout. Merlin reads every other directory as a snapshot, so keep untrusted Python out of that tree.

## Export a snapshot

A snapshot is a data-only copy of the views with the hashes of their sources. Target compilers read it without running your code.

```sh
$ merlin design export examples/designs/gemmini/spec --out "$OUT/spec"
$ ls "$OUT/spec"
app.py  command-binding.json  config.py  isa.py  nums.py  sources.json  sw.py
$ merlin design machine "$OUT/spec" --out "$OUT/machine"
$ ls "$OUT/machine"
dialect  tests  tools
```

`machine` generates the machine dialect and its tests from the snapshot alone.

## From a mnemonic to an operation

In [RVV](../../examples/designs/rvv/spec/isa.py) the left side names the
instruction. The right side gives the effect, including the order of subtraction.

```python
VSUB_VV   = vd.write(vs2 - vs1)
```

The matching entry in `isa_encoding.py` supplies the selector and the fields
`vd, vs2, vs1, vm`. The mask bit selects which lanes participate. The generated
TableGen and xDSL operations both have the name `rvv_isa.vsub_vv`.
Their documentation shows encoded fields in declaration order. The executable
rule stays in the instruction record in `dialect/isa/machine.json`.

| Declaration | Generated machine operation |
| --- | --- |
| Vortex `WARP_SPLIT` | `vortex_isa.warp_split` |
| Gemmini `CONFIG` with the load payload | `gemmini_isa.config_load` |
| Atlas `VMATMUL_ACC` on the first engine | `atlas_isa.vmatmul_acc_mxu0` |
| MX-Gemmini `VPU_EXEC` with selector 3 for `ADDS` | `mx_gemmini_isa.vpu_exec` |

Separate payload layouts and engine variants have distinct names.
An operand that selects arithmetic within one layout stays an operand.
A compiler may only emit instructions allowed by the design.

## Check an export against RTL

The snapshot carries the equations. To compare them with CIRCT facts, choose the source package that declares the hardware.

```python
from pathlib import Path
from merlin.contracts.isa.command_binding import load_command_binding

source = Path("examples/designs/gemmini/spec")
target = load_command_binding(Path("out/spec"), Path("out/facts"), reference=source)
```

Merlin checks all five views and the ordered command binding against the same source revision. The design name and top module in the facts must match the source declaration. Editing the exported files or their receipt cannot give a snapshot its own RTL identity.

Next: [Lint and inspect a design](lint-and-inspect-a-design.md)
