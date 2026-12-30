# Declare engines and paths

After this page you can say which **hardware unit** can hand a value to which without going through the host.

An engine is the hardware unit that executes a group of mappings. A path says one engine can produce a value another reads directly, and one value passed that way is a handoff. Test generation uses paths to build connected probes, and [CCA](../09-common-compute-abstraction/README.md) to count the handoffs an expert binary performs.

[Atlas](../../examples/designs/atlas/spec/sw.py) binds the shape and arithmetic
to each engine in `compute()`. The dataflow names both producers and
their common consumer.

```python
def compute(self) -> Compute:
    cfg = self.cfg
    mxu0 = SystolicArray(tile=cfg.tile, arithmetic=nums.SYSTOLIC)
    mxu1 = InnerProductTree(tile=cfg.tile, arithmetic=nums.TREE)
    systolic = ARRAY.unit(
        self.isa, "mxu0_matmul", suffix="_MXU0", product=mxu0, result=RESULT, timing=systolic_timing(cfg),
    )
    tree = ARRAY.unit(
        self.isa, "mxu1_matmul", suffix="_MXU1", product=mxu1, result=RESULT, timing=inner_product_timing(cfg),
    )
    return Compute((systolic, tree), self.vector())

def dataflow(self) -> Dataflow:
    systolic, tree = self.engines.matrix
    mxu0 = systolic.engine("systolic")
    mxu1 = tree.engine("tree")
    vpu = self.engines.vector.engine("vpu")
    return (mxu0 | mxu1).feeds(vpu)
```

`|` groups alternative producers. `feeds` draws the edge.

[RVV](../../examples/designs/rvv/spec/sw.py) allows a later instruction on
the same unit to read a register result. It opts in with `feedback=True`.

```python
def lanes(self) -> Lanes:
    cfg = self.cfg
    words = RvvMath.lanes(vl=cfg.vl, sew=cfg.sew)
    return Lanes("vector", RVV, bits=cfg.sew, words=words, feedback=True, prefix="vector_")
```

[VTA](../../examples/designs/vta/spec/sw.py) groups the indexed operations
with `engine = "compute"`. Sharing a unit alone grants no handoff.

A path is permission to look for a handoff. [`test_dataflow.py`](../../tests/unit/contracts/test_dataflow.py) shows what it grants:

```python
    x = Engine("a", ("narrow",))
    y = Engine("b", ("wide",))
    z = Engine("c", ("multiply", "square"))
    flow = dataflow((x | y).feeds(z), parallel=((x, y),)).record()
    assert flow["parallel"] == [["a", "b"]]
    assert handoffs(flow, {"wide"}, {"square"}) == [["b", "c"]]
    assert not handoffs(flow, {"square"}, {"wide"})
```

The edge runs one way, and only between mappings the two engines own. Formats, rounding and register hazards are still checked for each candidate. A route `a.feeds(b).feeds(c)` gives no direct path from `a` to `c`.

`parallel=((x, y),)` says the two engines can be issued independently. Assert it only with hardware evidence. `exclusive(a, b)` declares a shared resource of capacity one, and `b.requires(a)` says a producer must have completed.

Next: [Declare vector lanes and thread groups](declare-vector-lanes-and-thread-groups.md)
