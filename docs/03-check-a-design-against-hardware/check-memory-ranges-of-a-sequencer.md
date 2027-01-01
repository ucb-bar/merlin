# Check memory ranges of a sequencer

A legal base row can still put an operand outside storage. It can also
place the result on top of an input. For example, these four packets
configure a packed product and deliberately put the output on top of
one operand.

```sh
printf '%s\n' '[[2142331,124932,281474976710656],[304132219,0,34360000516],[807448699,1024,4096],[270577787,0,2199023256120]]' > "$OUT/reuse.json"
merlin design system examples/designs/radiance/spec --gateway-packets "$OUT/reuse.json" \
  | jq '.gateway | {status, launch_rows}'
```

All three spans fit. The left operand occupies rows [1024, 1536), the
right [3584, 4096) and the result [512, 2560). The report records the
intersection in `reused_rows`. The output producer needs evidence that
each affected input row has been consumed before reuse. No input moves
were supplied, so both reads show 512 missing rows. The status stays
`partial`.

## Author the equations once

The [matrix controller](../../examples/designs/mx_gemmini/spec/sw.py)
uses one traversal for issue counts and local reads.

```python
domain = ctrl.Matmul(v.I, v.J, v.K, tile=v.DIM, stationary="rhs", offset_limit=DMA.offset_limit)
resident = domain.resident(LOCAL.backing, left_base=v.A_spad, right_end=v.B_spad_end)
```

The two addresses come from the same **setup command**.

```python
inputs = self.resident.bind_panels(
    r.bounds, r.local, operands=(r.operands, r.operand_strides), results=(r.result, r.result_stride),
    scales=(r.bind_scales, r.bind_scale_strides), tables=r.bind_weight_codebooks,
)
```

Both reads share the direct product guard. A local write has its own
enable and a separate row count per result tile.

```python
local_rows = resident.footprint(
    requires=LoopWS.local, complete=Packing.full_groups, sums=("accumulator", Packing.accumulator_rows),
    output=Rows(v.c_spad_row), per_tile=Packing.bf16_rows_per_tile, write=v.stores_spad, direct=Transfers.bypass,
)
```

The left operand spans I and K and streams past each of J weight groups.
The right operand spans K and J. It is loaded once and held across I.
Its base is the exclusive end minus the projected row count. The result
can have a different row count per tile. These declarations produce the
same `RowUse` records as an explicit range. A false `when` means an inactive port. An unknown guard,
an unproved `requires` or an unresolved address prevents a range claim.
The checker preserves negative and oversized ranges before any hardware
truncation. CCA records the same equations in the lifted loop's
`local_rows`. System assembly captures the ordered equations from the same import as
the design. The gateway checks the source hashes and design identity
before using that immutable data. It needs no second spec import or
physical decoder catalog. A flat snapshot without this binding leaves
the projection unavailable.

Next → [Replay resident products](replay-resident-products.md)
