# Steer lowering with a plan

With a plan you select optional passes and choose among the alternatives that placement found legal. It cannot make an illegal region legal.

## Write a plan

Every program passes through eight fixed phases ([pipeline](../../src/merlin/compiler/pipeline/__init__.py)). Two of them read the plan: the transform phase runs the passes you name, and placement follows your preferences. Without a plan, Merlin runs no optional pass and takes the largest legal region for each site.

```json
{"schema": "merlin.plan",
 "transforms": [{"pass": "layout.propagate", "options": {"pointwise_only": true}}],
 "placement": {"units": ["gemmini"], "prefer": "largest",
               "sites": {"matmul_0": "host"}}}
```

This plan runs one layout pass and keeps the first site of the [lowering example](README.md) on the host:

```console
$ merlin lower tests/fixtures/frontend/int8 --design "$spec" --plan plan.json --out out/placed-host
forward: {'host': 1, 'gemmini': 2} sites; dispatches {'gemmini': 2}; host ops 128; bit-exact
```

## Find the names

`merlin lib transforms SPEC` prints the passes a plan can name. Site names come from `placement.json` of an earlier run. The docstring of [placement](../../src/merlin/compiler/placement/__init__.py) lists every `placement` key. Two groups have their own pages: [branches and loops](../08-compiler-optimizations/optimize-across-dispatches.md), and `automatic` for [dispatch selection](../06-select-dispatches/README.md).

## Avoid three mistakes

The cleanup rewrites `scalar.cse` and `scalar.licm` always run, and a plan that names them is invalid. A variant number in `sites` belongs to one bundle and one design, so keep such numbers out of plans you mean to reuse. And when a pass would hide a matrix product from placement, the transform phase declines it: `lowering.json` records the pass as `declined` with the reason. Folding a transpose into the index maps of a product is one such case. Kept explicit, the transpose costs one copy of each element. A product that placement cannot recognize costs every multiply-add on the host.

Next: [Conversion of regions into dispatches](conversion-of-regions-into-dispatches.md)
