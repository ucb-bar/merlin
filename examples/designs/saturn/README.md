# Saturn

Two instances of the [RVV](../rvv/README.md) design. The directory holds only [`spec/sys.py`](spec/sys.py) and inherits the **six files** of its parent.

| System | Vector registers | Datapath | Status |
|---|---|---|---|
| `saturn` | 512 bits | Not bound | Comparison profile without an execution receipt |
| `saturn_ee290` | 256 bits | 128 bits | Follows the `EE290SimConfig` build |

Both select 8-bit elements with eight of them active. Neither adds an instruction.

```sh
merlin design system examples/designs/saturn/spec
```

[Kodiak](../kodiak/README.md) and [Iris](../iris/README.md) derive from `saturn` and add a matrix unit each. The Chipyard, Saturn and Shuttle sources behind the two profiles are pinned in [`provenance/sources.json`](provenance/sources.json).
