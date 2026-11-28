# Frontend fixture bundles

`fp32/` and `int8/` are `m2m.bundle.v1` bundles of the small program in `workload/`
(conv, batch norm, ReLU, layer norm, linear, a mask-driven `where` and GELU), written by
model2MLIR at `abc23b1` with the default static W8A8 recipe:

```sh
m2m capture tests/fixtures/frontend/workload --format fp32 --out tests/fixtures/frontend/fp32
m2m capture tests/fixtures/frontend/workload --format int8 --out tests/fixtures/frontend/int8
```

`session-int8/` is the three-program session in `session-workload/` (encode -> step,
recurrent -> head, where head has no contraction and stays float), captured with
`m2m capture tests/fixtures/frontend/session-workload --format int8 --out ...` at the
same model2MLIR commit as recorded in its `bundle.json`.

The tests read them as stored; regenerating them changes their hashes and `bundle.json`.
