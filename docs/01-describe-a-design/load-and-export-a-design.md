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

Next: [Lint and inspect a design](lint-and-inspect-a-design.md)
