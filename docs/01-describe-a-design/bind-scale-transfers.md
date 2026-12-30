# Bind scale and codebook transfers

[MX-Gemmini](../../examples/designs/mx_gemmini/spec/sw.py) keeps the same
stationary operand. It adds **scale configuration** between fetch and compute.

```python
domain = ctrl.Matmul(v.I, v.J, v.K, tile=v.DIM, stationary="rhs", offset_limit=OFFSET_LIMIT)
resident = domain.resident(LOCAL.backing, left_base=v.A_spad, right_end=v.B_spad_end)

def stages(self) -> tuple[Stage, ...]:
    return (
        self.decode(),
        self.fetch(),
        self.configure_scales(),
        self.domain.issue(self.products, enabled=v.executes),
        self.store(),
    )
```

The same expression describes the reads in MX. Its two width selectors
for D must agree. The fetch stage also issues scale and codebook reads,
and a separate store stage handles the packed result.

```python
codes = PanelFormat(size.operand, v.block_len)
sums = PanelFormat(v.acc_bytes, v.block_len_acc)
lhs  = PackedPanel(v.A, codes)
rhs  = PackedPanel(v.B, codes)
bias = PackedPanel(v.D, codes.select(v.low_d, sums))

MVIN, MVIN2, MVIN3 = self.load_ports("MVIN", "MVIN2", "MVIN3")
A = lhs.via(MVIN, transpose=v.transpose_a)
B = rhs.via(MVIN2, transpose=v.transpose_b, trim=False)
D = bias.via(MVIN3, requires=v.low_d == MVIN3.flag("shrunk"))

panels = self.domain.loads(A @ B + D)
```

## Scale state across launches

A matrix launch can read an existing window or replace it. The [scale
window](../../examples/designs/mx_gemmini/spec/sw.py) gets its field
widths from the [configuration word](../../examples/designs/mx_gemmini/spec/isa_encoding.py).
A managed product sets the base to zero and takes its tile counts from
the launch. Skipping execution keeps the configured base and counts.

```python
managed = all_of(v.scale_managed, v.executes)
retained = 1 - managed
selected = Equations(
    scale_base=retained * current.dram,
    scale_tiles_i=managed * config["i"].truncate(v.I) + retained * current.i,
    scale_tiles_j=managed * config["j"].truncate(v.J) + retained * current.j,
)
```

`ResidentScales.planes` checks whether a later product can reuse the
scale banks. It checks the format tags, tile counts and K grouping.

Next → [Declare arithmetic](declare-arithmetic.md)
