# Frontend fixture bundles

`m2m.bundle` bundles written by model2MLIR at the commit recorded in each
`bundle.json` (`m2m.git_commit`):

- `fp32/` and `int8/`: the small program in `workload/` (conv, batch norm, ReLU, layer
  norm, linear, a mask-driven `where` and GELU), with the default static W8A8 recipe;
- `session-int8/`: the three-program session in `session-workload/` (encode -> step,
  recurrent -> head, where head has no contraction and stays float);
- `attention-int8/`: one attention block (`attention-workload/`) with model2MLIR's
  `tests/fixtures/recipes/merlin_tiny_llama.json` protocol recipe: integer epilogues and
  static per-head attention planes, whose plane casts are recorded int8 conversions.

```sh
m2m capture tests/fixtures/frontend/workload --format fp32 --out tests/fixtures/frontend/fp32
m2m capture tests/fixtures/frontend/workload --format int8 --out tests/fixtures/frontend/int8
m2m capture tests/fixtures/frontend/session-workload --format int8 --out tests/fixtures/frontend/session-int8
m2m capture tests/fixtures/frontend/attention-workload --format int8 \
    --recipe <model2mlir>/tests/fixtures/recipes/merlin_tiny_llama.json --out tests/fixtures/frontend/attention-int8
```

The tests read them as stored; regenerating them changes their hashes and `bundle.json`.

`attention-int8/recipe.json` differs from a fresh capture in one field, the `reviewed_by` note of its
methodology variant, and in the recipe digest that `recipe.json` and `bundle.json` record for it.
