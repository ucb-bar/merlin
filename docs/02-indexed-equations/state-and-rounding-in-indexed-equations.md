# State and rounding in indexed equations

After this page you can describe an instruction that rounds once across two operations, or keeps state between issues.

## One rounding

A fused **multiply-add** computes `x*y + c` and rounds once. Rounding the product first can give a different answer: for `x = 1 + 2^-23`, `y = 1 - 2^-23` and `c = -1`, the fused result is `-2^-46` and the two-step result is zero. From the bundled Muon design, [`nums.py`](../../examples/designs/muon/spec/nums.py):

```python
    t = Axis("thread", cfg.threads)
    x, y, c, z = (Tensor(name, (cfg.threads,), "float32") for name in ("x", "y", "c", "z"))
    return Equation(z[t], fma(x[t], y[t], c[t]), "fp32_frm" if dynamic else "fp32_rne")
```

`fp32_rne` fixes round-to-nearest-even. `fp32_frm` reads the mode at run time, and Merlin keeps that form out of any match that assumes nearest-even. In a program, only an explicit `math.fma` matches.

## State that persists

`accumulate` adds a reduction to a value the instruction already holds. From the bundled VTA design, [`nums.py`](../../examples/designs/vta/spec/nums.py):

```python
    return Equation(s[b, j], accumulate(a[b, j], sum_over(k, x[b, k] * w[j, k])), "wrap")
...
WRITEBACK = Writeback(clear="reset", readout="output", bits=8, before_clear=True)
```

The equation gives the updated sum. `Writeback` says what happens next: the `reset` field clears the state, the output is its low eight bits, and `before_clear=True` takes the output before the clear. When the instruction walks its operands through microcode, write that walk as loops and pass it to `Kernel.microcoded`, as the same design's [`sw.py`](../../examples/designs/vta/spec/sw.py) does. Each argument after the packet is the memory of that name, `temporal` runs its iterations one after another, and `load` and `store` move one tile. Merlin runs each loop body once and reads the strides and the operand order from the addresses.

Next: [Match a program against indexed equations](match-a-program-against-indexed-equations.md)
