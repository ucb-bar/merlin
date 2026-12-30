# Memories the host sees

[sw.py](spec/sw.py) records the memory a program can allocate. It models capacity as the host sees it. It says nothing about the arithmetic or the bank layout inside.

| Memory | Size | Row |
|---|---|---|
| Scratchpad | 256 KiB | 16 bytes |
| Accumulator | 64 KiB | 512 rows. The tiling bound budgets 64 BF16 results per row, 128 bytes |
| Scale memory | 16 KiB | Eight banks of 128 rows of 16 bytes |

```sh
merlin design inspect examples/designs/mx_gemmini/spec --facts out/tools/circt/gemmini-mx
```

With RTL facts, `inspect` checks the scale memory against the fact `storage.ScalingFactorMem.subs`. The hardware loop allocates the scale windows and arbitrates between them.

## What the sources leave open

The hardware sources do not say how the accumulator is split into banks, or how many weight slots of a processing element software can see. The design lists both as unknown instead of guessing.

The query for the smallest tile storage leaves out the scale and codebook windows, other resident buffers and the full allocation of a hardware loop. Add those when you size a program.

The [RTL and numerical validation notebook](../../tutorials/02a-rtl-and-numerical-validation.ipynb) binds the scale memory to its RTL fact.
