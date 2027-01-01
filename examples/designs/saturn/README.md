# Saturn

Two instances of the [RVV](../rvv/README.md) design. The directory holds only [`spec/sys.py`](spec/sys.py) and inherits the **six files** of its parent.

| System | Vector registers | Datapath | Status |
|---|---|---|---|
| `saturn` | 512 bits | Not bound | Comparison profile without an execution receipt |
| `saturn_ee290` | 256 bits | 128 bits | Follows the `EE290SimConfig` build |

Both select 8-bit elements with eight of them active. Neither adds an instruction.

EE290 stores its 32 **vector registers** in four interleaved banks. Each bank
holds 16 words of 128 bits. The two halves of register `v2`, for example,
occupy row 1 of banks 0 and 1. Reset does not clear those words.

In EE290, bit 8 of `vtype` selects an alternate number format. For example,
writing `0x100` selects 8-bit elements in one register. Base Spike sets
`vill` for that word. Merlin requires an explicit extension to interpret it.

The EE290 profile has two status hazards. An immediate `vxsat` read can miss a pending saturation. The segmented FP32/64 pipeline routes its invalid signal to bit 0 of `fflags` and drops the other exception signals. For example, vector `0 × infinity` can set the inexact bit instead of the invalid bit. A fence does not correct the wiring. Keep the RVV exception result as the architectural reference.

```sh
merlin design system examples/designs/saturn/spec
```

[Kodiak](../kodiak/README.md) and [Iris](../iris/README.md) derive from `saturn` and add a matrix unit each. The Chipyard, Saturn and Shuttle sources behind the two profiles are pinned in [`provenance/sources.json`](provenance/sources.json).
