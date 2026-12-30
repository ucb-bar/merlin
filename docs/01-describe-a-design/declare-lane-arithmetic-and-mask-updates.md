# Declare lane arithmetic and mask updates

After this page you can declare instructions that compute one value per thread, and instructions that change which threads are active.

A lane is one element of a [row or one thread of a group](declare-vector-lanes-and-thread-groups.md).

## Arithmetic on each lane

The bundled Muon and Vortex designs declare their integer arithmetic with one call. From Muon's [`isa.py`](../../examples/designs/muon/spec/isa.py):

```python
    def arithmetic(self) -> None:
        enc = self.encoding
        self.lane_arithmetic(enc, multiply=enc.multiply)
```

`lane_arithmetic` applies the RV32 integer equations to each **active thread**, even in a wider instruction word. Each operation becomes one scalar expression bound to the register or immediate fields of its instruction. An encoding that does not follow RV32 binds an operation directly:

```python
self.issue.lanes(name, LaneEquation(WordOp.SUB, "z", "x", "y", bits=8))
```

The three names are operands the instruction declares: destination, left and right. They must differ, and the loader refuses an equation whose register directions disagree with them. `bits` is 8, 16 or 32.

`merlin design support` writes `lane_registers.json`. Each instruction gets five CPU cases, one of them spelled out, and a digest of all five:

```sh
$ jq -c '.ADD | {status, cases, device_executed, word: .example.word, fields: .example.fields}' "$OUT/support/lane_registers.json"
{"status":"checked_cpu","cases":5,"device_executed":false,"word":"0x20100633","fields":{"rd":3,"rs1":1,"rs2":2}}
```

## Updates of the active mask

An instruction that changes which threads run names a `MaskOp`. From the same file:

```python
        control("TMC", MaskOp.SET, operands=enc.one)
        split("WARP_SPLIT", MaskOp.SPLIT)
        control("WARP_JOIN", MaskOp.JOIN, operands=enc.join)
        pred("PRED", MaskOp.FILTER)
```

| `MaskOp` | Effect |
|---|---|
| `SET` | Replace the active mask from the leader |
| `FILTER`, `FILTER_NOT` | Keep the threads a predicate selects, with a fallback when none is left |
| `SPLIT`, `SPLIT_NOT` | Partition the active threads on a predicate |
| `JOIN` | Resume the deferred path or restore the parent mask |

The `Warp` of the engine supplies the policy: `first` says which path runs first, `leader` which thread supplies a scalar value, and `uniform_frame` whether a branch all threads take the same way still occupies a stack entry.

The generated `warp_control.json` holds worked sequences with their instruction words, masks and stack markers:

```sh
$ jq -c '.WARP_SPLIT.examples[1].steps[0] | {instruction, word, active}' "$OUT/support/warp_control.json"
{"instruction":"WARP_SPLIT","word":"0x14000b","active":"0x1"}
```

Both files are CPU results. `device_executed` stays false until a simulator or the hardware has run them.

Next: [Declare applications](declare-applications.md)
