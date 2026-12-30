# Conversion of regions into dispatches

The last rewriting phase of [lowering](README.md) replaces each placed region by a call to a private function. After this page you can explain why Merlin refused to outline a region and trace a merged operation back to its sites.

## Outlining

Merlin puts the call where the last operation of the region stood. The arguments are the values the region reads from outside, and the results are the values the rest of the program reads. The body states the computation exactly: a direct **convolution** keeps its stride, dilation and padding, a scaled projection its rounding and saturation.

That move is exact only under two conditions, and [materialize.py](../../src/merlin/compiler/interface/materialize.py) refuses the region before it changes anything when one fails:

```python
if outside and all(result is not o for o in outputs):
    raise OutlineError(f"{sites}: {member.name} is read outside its region")
if any(position[_top(r, block)] < position[anchor] for r in outside):
    raise OutlineError(f"{sites}: a result is read before the dispatch insertion point")
```

The first error means the program observes an intermediate value that the dispatch would hide. The second means a reader of a result sits above the place where the call would go.

## Early insertion

A dispatch that groups several products normally runs at the last of them. When a reader needs a result sooner, Merlin may put the call at the first product, but only if every operand is defined before that point and every operation in between is free of side effects. Otherwise lowering stops with `unsafe early dispatch insertion`.

## Trace merged operations

Normalization fuses pointwise operations and removes duplicates, so one operation of the placed program can stand for several of the capture. Ask Merlin to keep the link:

```json
{"schema": "merlin.plan", "placement": {"trace_origins": true}}
```

A fused or shared operation then carries the attribute `prov.original_sites` with every site that went into it. Use it when a [refusal](../06-select-dispatches/legal-dispatch-candidates.md) names an operation you cannot find in your model.

## Tiles with their own arithmetic

Some captures bind a product to a mapping of the design from the start. Such a tile enters placement with the numerical recipe its capture verified, and the dispatch body keeps that arithmetic. In the Atlas example design the two matrix units compute with different equations ([sw.py](../../examples/designs/atlas/spec/sw.py)):

```python
systolic = ARRAY.unit(isa, "mxu0_matmul", suffix="_MXU0", tile=shape, result=RESULT,
                      equation=nums.SYSTOLIC, timing=systolic_timing(cfg))
tree = ARRAY.unit(isa, "mxu1_matmul", suffix="_MXU1", tile=shape, result=RESULT,
                  equation=nums.TREE, timing=inner_product_timing(cfg))
```

A result checked on one of them says nothing about the other. A bound tile goes to its device unless the plan sets `placement.bound_tiles` to `"host"`, which selects the verified host body.

Next: [Check a placed program](check-a-placed-program.md)
