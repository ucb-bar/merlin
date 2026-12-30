# Row rule for transfers

`row_problem` in `rows.py` decides whether a list of commands may replace one transfer on a given mover. [rows.lean](../../../../lib/transformations/target/common/movement/rows.lean) proves the rule. The limits of the mover, the local row size and both start addresses are variables, so the theorems hold for every design.

| Theorem | Says |
|---|---|
| `accepts_sound` | An accepted list has only legal commands, moves each byte of the row once and moves no other byte |
| `accepts_copies` | Running it leaves the same bytes as the transfer it replaces |

```lean
theorem accepts_copies {s : Site} {n : Nat} {cs : List Command} (h : accepts s n cs = true)
    {V : Type} (source target : Bytes V) : run source cs target = copy source 0 n target
```

Two more theorems show that the rule is not empty. `sizes_alone_wrong` shows why the rule must look at each start address. `rejects_partial_unit` is a 112-byte command on a mover that moves multiples of 32 bytes.

## Tested, not proved

The rest of `check_rows` is tested: reading transfers out of MLIR, completion tags, channels, and the comparison of the remaining program. The library entry `move.split_rows` is therefore labelled `checked` in the catalog, not proved.

Back: [Lean proofs](README.md)
