# Declare lane arithmetic and mask updates

A [lane](declare-vector-lanes-and-thread-groups.md) computes one result per **active thread**. A mask selects the threads that run.

## Arithmetic on each lane

The bundled Muon and Vortex designs declare their integer arithmetic with one call. From Muon's [`isa.py`](../../examples/designs/muon/spec/isa.py):

```python
enc = self.encoding
self.lane_arithmetic(enc, multiply=enc.multiply)
```

`lane_arithmetic` binds RV32 integer arithmetic to register and immediate fields, even in a wider instruction word. Other encodings can bind an operation directly.

```python
self.issue.lanes(name, LaneEquation(WordOp.SUB, "z", "x", "y", bits=8))
```

The three operands are destination, left and right. They must differ. `bits` is 8, 16 or 32.

Muon reads floating values from the same registers. In [`nums.py`](../../examples/designs/muon/spec/nums.py) the binary32 view rounds once, to nearest even by default. In **`isa.py`** each mnemonic selects its arithmetic.

```python
class Floating:
    FADD_S      = fd.write(fs1 + fs2)
    FSUB_S      = fd.write(fs1 - fs2)
    FMUL_S      = fd.write(fs1 * fs2)
    FMADD_S     = fd.fma(fs1, fs2, fs3)
    FMADD_S_DYN = fd.fma(fs1, fs2, fs3, dynamic=True)
```

`self.equations(self.Floating, enc.fp, enc.fused)` checks source order. `Kernel.pointwise` in [`sw.py`](../../examples/designs/muon/spec/sw.py) uses these equations directly. A mapping that changes the operation or rounding fails validation.

`merlin design support` writes `lane_registers.json`. Each instruction gets five CPU cases, one of them spelled out, and a digest of all five:

```sh
$ jq -c '.ADD | {status, cases, device_executed, word: .example.word, fields: .example.fields}' "$OUT/support/lane_registers.json"
{"status":"checked_cpu","cases":5,"device_executed":false,"word":"0x20100633","fields":{"rd":3,"rs1":1,"rs2":2}}
```

## Updates of the active mask

The warp operations in Muon's `isa.py` bind the mask changes to their source registers.

```python
TMC        = warp.activate(rs1)
WARP_SPLIT = warp.split(rs1)
WARP_JOIN  = warp.join()
PRED       = warp.filter(rs1, rs2)
```

| `MaskOp` | Effect |
|---|---|
| `SET` | Replace the active mask from the leader |
| `FILTER`, `FILTER_NOT` | Keep the threads a predicate selects, with a fallback when none is left |
| `SPLIT`, `SPLIT_NOT` | Partition the active threads on a predicate |
| `JOIN` | Resume the deferred path or restore the parent mask |

The engine's `Warp` declares which path runs `first` after a split. Set `uniform_frame=True` if a uniform split still uses a stack entry.

For a conditional branch, choose `branch="any"` if a single true comparison redirects the group, or `branch="leader"` if only the leader decides. The `leader` also supplies scalar operands. Muon takes a branch if any active lane matches, while the first active lane supplies the `JALR` target.

The generated `warp_control.json` records instruction words, masks and stack markers.

```sh
$ jq -c '.WARP_SPLIT.examples[1].steps[0] | {instruction, word, active}' "$OUT/support/warp_control.json"
{"instruction":"WARP_SPLIT","word":"0x14000b","active":"0x1"}
```

Both files are CPU results. `device_executed` stays false until a simulator or the hardware has run them.

Next: [Declare applications](declare-applications.md)
