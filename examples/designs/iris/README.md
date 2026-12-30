# Iris

[Saturn](../saturn/README.md) with a **matrix extension** (VME) on two harts. The directory holds only [`spec/sys.py`](spec/sys.py).

| Hart | Vector | Matrix unit |
|---|---|---|
| `hart0`, `hart1` | 256-bit registers, 128-bit datapath | VME: 8-bit operands, 32-bit accumulator, four slots, tile edge 32 |
| `hart2` | 256-bit registers, 256-bit datapath | None |

The VME is set up by `sf.msetmtype`, `sf.msettm`, `sf.msettn` and `sf.msettk`, then driven by `sf.vtzero.t`, `sf.mm.s.s`, `sf.vtmv.v.t` and `sf.vtdiscard`.

Status: the matrix declaration is provisional. The encoding, the type transitions and the tile state are not checked against RTL, and the floating-point formats are open.

Its compiler, `iris`, extends the `rvv` compiler.

```sh
merlin design system examples/designs/iris/spec
```

`hart2` has no matrix unit. The [iris-mlir](https://github.com/ucb-bar/iris-mlir) and [saturn-vectors](https://github.com/ucb-bar/saturn-vectors) sources are pinned in [`provenance/sources.json`](provenance/sources.json).
