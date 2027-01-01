# Declare engines and paths

An engine is the **hardware unit** that executes a group of mappings. A path says one engine can produce a value another reads directly, and one value passed that way is a handoff. Test generation uses paths to build connected probes, and [CCA](../09-common-compute-abstraction/README.md) to count the handoffs an expert binary performs.

[Atlas](../../examples/designs/atlas/spec/sw.py) binds the shape and arithmetic
to each engine in `compute()`. The dataflow names both producers and
their common consumer. The [register equations](declare-tile-instructions.md#a-resident-accumulator)
identify the three files and the weight orientation. Both engines use the same instructions.
The decoder selects the engine by bit 25.

```python
def compute(self) -> hw.Compute:
    cfg, n = self.cfg, self.cfg.tile
    # The array registers every hop in both dimensions. The tree registers each cut.
    mesh = sw.IssueTiming.pipeline(
        n, startup=STARTUP, stages=n - 1, skew=n - 1,
        trackers=cfg.systolic_trackers, read_ports=2, overlap_fills=True,
    )
    tree = sw.IssueTiming.pipeline(
        n, startup=STARTUP, stages=1 + len(cfg.inner_product_cuts),
        trackers=cfg.inner_product_trackers, read_ports=2, overlap_fills=False,
    )
    mxu0 = self.matrix.unit(
        "mxu0_matmul", suffix="_MXU0", result=RESULT, timing=mesh,
        product=SystolicArray(tile=n, arithmetic=nums.SYSTOLIC),
    )
    mxu1 = self.matrix.unit(
        "mxu1_matmul", suffix="_MXU1", result=RESULT, timing=tree,
        product=InnerProductTree(tile=n, arithmetic=nums.TREE),
    )
    return hw.Compute((mxu0, mxu1), self.vector())

def dataflow(self) -> Dataflow:
    systolic, tree = self.engines.matrix
    return (systolic.engine("systolic") | tree.engine("tree")).feeds(self.engines.vector.engine("vpu"))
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

The [dataflow example](../../tests/unit/contracts/test_dataflow.py) connects two producers to a third engine.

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

Next → [Declare vector lanes and thread groups](declare-vector-lanes-and-thread-groups.md)
