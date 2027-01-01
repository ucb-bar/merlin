# Iris

[Saturn](../saturn/README.md) with a **matrix extension** (VME) on two harts. The directory holds only [`spec/sys.py`](spec/sys.py).

| Hart | Vector | Matrix unit |
|---|---|---|
| `hart0`, `hart1` | 256-bit registers, 128-bit datapath | VME: 8-bit operands, 32-bit accumulator, four slots, tile edge 32 |
| `hart2` | 256-bit registers, 256-bit datapath | None |

The VME shares **vector registers** and configuration with RVV. The pinned kernel issues `sf.msetmtype` twice because its Spike model can use the previous element width on the first write. `sf.msettn` sets the vector length to the number of columns. A regular vector setup ends matrix mode.

For signed products, select e8/m1 and set the rows and depth with `sf.msettm` and `sf.msettk`. Each `sf.mm.s.s` accumulates up to four outer products. The two input panels advance by two registers per product. A short update or `sf.vtzero.t` leaves cells outside the rectangle unchanged.

For row transfers, select e32/m4. `sf.vtmv.t.v` writes a vector group into a tile row and `sf.vtmv.v.t` reads it back. After `sf.vtdiscard`, software must initialize the tile before relying on its contents.

The signed path has separate checks for the setup logic and integer array. Full-core issue, timing and column transfers remain open.

FP8 replay is excluded. The array rounds after each multiply-add. The pinned Spike model groups the products and adds the result with round-to-odd. With one E4M3 product `0x01 × 0x01` and FP32 seed `0x49800000`, the RTL cell returns the seed under nearest-even rounding. Spike returns `0x49800001`.

Its compiler, `iris`, extends the `rvv` compiler.

```sh
merlin design system examples/designs/iris/spec
```

`hart2` has no matrix unit. The [iris-mlir](https://github.com/ucb-bar/iris-mlir) and [saturn-vectors](https://github.com/ucb-bar/saturn-vectors) sources are pinned in [`provenance/sources.json`](provenance/sources.json).
