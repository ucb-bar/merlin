# Kodiak

[Saturn](../saturn/README.md) with an **outer-product unit** (OPU) on two cores. The directory holds only [`spec/sys.py`](spec/sys.py).

| Core | Vector | Matrix unit |
|---|---|---|
| `compute0`, `compute1` | 512-bit registers, 256-bit datapath | OPU: 8-bit operands, 32-bit accumulator, tile edge 64 |
| `scalar` | None | None |

The core names are logical labels. The OPU has four commands, `OPMACC`, `OPMVIN`, `OPMVINBCAST` and `OPMVOUT`, and its operands come from vector registers. A nonempty vector length enables the whole panel and does not select a row count.

The declaration covers slot 1 and full rows on the pinned BME family implementation. In that sequencer `OPMACC` releases a left operand group after its first use. `OPMVOUT` writes a row in eight groups. It reserves only the first register at dispatch and omits the last group from the pending writes. A consumer cannot rely on those signals alone to know when the row is ready.

The deployed revision, column transfers and full-core write arbitration remain unverified.

Its compiler, `kodiak`, extends the `rvv` compiler.

```sh
merlin design system examples/designs/kodiak/spec --qualify
```

The report shows the full update of the accumulator and the condition under which a command issues. [Check operands held in vector registers](../../../docs/03-check-a-design-against-hardware/check-operands-held-in-vector-registers.md) uses this system. The [kodiak-mlir](https://github.com/ucb-bar/kodiak-mlir) and [saturn-vectors](https://github.com/ucb-ee194-tapeout/saturn-vectors) sources are pinned in [`provenance/sources.json`](provenance/sources.json).
