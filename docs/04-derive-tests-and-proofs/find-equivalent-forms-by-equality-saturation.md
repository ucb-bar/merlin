# Find equivalent forms by equality saturation

After this page you can run one of Merlin's **rewrite rules** on a design and read the equivalent forms it found.

Equality saturation keeps every equivalent form of an expression in one class instead of replacing one with another. It adds forms until nothing changes or a budget runs out, and only then picks one.

## Run a rule

```sh
$ merlin design eqsat examples/designs/gemmini/spec --rule readout --out out/readout
$ ls out/readout
Certificate.lean  README.md  fractional-bound.mlir  readout-0.mlir  report.json
$ jq -c '.status, .regions[0].orders[:2]' out/readout/report.json
"matched"
[["round_even","lower","upper"],["lower","round_even","upper"]]
```

The report lists the orders proved equal, here the first two of six. `readout-0.mlir` is the search result itself:

```mlir
      %4 = equivalence.class %0 : f32
      %5 = math.roundeven %4 : f32
      %6 = equivalence.class %5 : f32
      %7 = arith.maximumf %6, %2 : f32
      %8 = arith.maximumf %4, %2 : f32
      %9 = equivalence.class %8 : f32
      %10 = math.roundeven %9 : f32
      %11 = equivalence.class %7, %10 : f32
```

Line `%11` is the finding: clamp after round (`%7`) and round after clamp (`%10`) sit in one class. `fractional-bound.mlir` is the control, a bound of 1.5 where the swap would be wrong. Add `--program PATH` to search a program of your own.

## The three rules

| Rule | Identity | Guard |
|---|---|---|
| [`readout`](../../src/merlin/compiler/discovery/readout_eqsat.py) | Round and clamp have [six valid orders](output-rounding-order-and-product-grouping.md) | Integral byte bounds, both binary32 roundings kept, no other readers |
| [`tile-rows`](../../lib/transformations/global-opt/tile_rows.py) | Packed rows times one weight give the same products per row | The same weight value, full-width slices, no effects |
| [`padded-dot`](../../lib/transformations/global-opt/padded_dot.py) | A gather, a matrix product and a view implement a convolution | Static layout, unit stride and dilation, signed bytes, zero padding |

Each rule writes a Lean certificate. The [indexed search](../02-indexed-equations/limits-of-indexed-equation-matching.md) uses the same machinery and records its merges without one.

`merlin design candidates SPEC PROGRAM.mlir` reports which rewrites apply to a given program, with the failed premise of each refusal.

Next: [Check a rewrite proof with Lean](check-a-rewrite-proof-with-lean.md)
