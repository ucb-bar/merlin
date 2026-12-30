# Declare engines and paths

After this page you can say which hardware unit can hand a value to which without going through the host.

An engine is the hardware unit that executes a group of mappings. A path says one engine can produce a value another reads directly, and one value passed that way is a handoff. Test generation uses paths to build connected probes, and [CCA](../09-common-compute-abstraction/README.md) to count the handoffs an expert binary performs.

The bundled Atlas design has two matrix engines, and both write results its vector engine can read. From its [`sw.py`](../../examples/designs/atlas/spec/sw.py):

```python
    def dataflow(self) -> Dataflow:
        systolic, tree = self.engines.matrix
        vpu = self.engines.vector.engine("vpu")
        array = systolic.engine("systolic").on(Matrix("systolic"))
        inner = tree.engine("tree").on(Matrix("inner_product_tree"))
        return (array | inner).feeds(vpu)
```

`|` groups alternative producers and `feeds` draws the edge. A design with a single engine returns `dataflow(engine)` with no edge.

A path is permission to look for a handoff. [`test_dataflow.py`](../../tests/unit/contracts/test_dataflow.py) shows what it grants:

```python
    x = Engine("a", ("narrow",))
    y = Engine("b", ("wide",))
    z = Engine("c", ("multiply", "square"))
    flow = dataflow((x | y).feeds(z), parallel=((x, y),)).record()
    assert handoffs(flow, {"wide"}, {"square"}) == [["b", "c"]]
    assert not handoffs(flow, {"square"}, {"wide"})
```

The edge runs one way, and only between mappings the two engines own. Formats, rounding and register hazards are still checked for each candidate. A route `a.feeds(b).feeds(c)` gives no direct path from `a` to `c`.

`parallel=((x, y),)` says the two engines can be issued independently. Assert it only with hardware evidence. `exclusive(a, b)` declares a shared resource of capacity one, and `b.requires(a)` says a producer must have completed.

Next: [Declare vector lanes and thread groups](declare-vector-lanes-and-thread-groups.md)
