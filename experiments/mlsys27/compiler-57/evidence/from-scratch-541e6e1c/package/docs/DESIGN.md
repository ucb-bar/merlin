# gemc: design

`gemmini-opt` parses one program, lowers it to one kernel and prints three views of the same lowering: target
MLIR, the command buffer, and LLVM-dialect MLIR with `.insn` RoCC commands.

| File | Role |
| --- | --- |
| `parse.py`, `iface.py` | xDSL parsing of linalg; the `merlin_iface` text grammar |
| `lower_iface.py` | one documented ABI command per interface operation |
| `lower_linalg.py`, `scalar.py` | lazy affine accesses and integer-polynomial scalar bodies; axes come from indexing maps |
| `compose.py` | contraction / operand-sum chains whose instruction trace is audited exactly |
| `contraction.py`, `movement.py`, `windows.py` | operation families of the interface dialect |
| `words.py`, `intfn.py`, `scalarfn.py`, `quantops.py` | wrapping i8/i32 arithmetic, integer selections, exact f32-valued functions, quantize/dequantize |
| `mixed.py`, `hostlane.py` | whole programs with float islands: task schedule, scalar host loops |
| `arena.py` | temporaries with disjoint fence-to-fence lifetimes share storage (linalg route only) |
| `linconv.py` | linalg convolutions without stored windows |
| `named.py` | named linalg operations through their indexing maps; runtime elementwise products |
| `prims.py` | device primitives: copy, accumulate, matmul, literal linear map, byte select, transpose |
| `kir.py`, `isa.py` | loop IR with affine command operands, encodings, LLVM printing |
| `cmdbuf.py` | persisted buffers for both carriers: fences, placement, whole-program plan |

## Conditions that make the lowerings exact

- Every weight-stationary compute reduces over at most 16 int8 products, so a mesh partial sum is at most 2^18 and
  never reaches the 20-bit limit. Longer reductions accumulate in the wrapping int32 accumulator.
- The i8 readout is `sat8(rne(f32(relu?(acc)) * scale))`. A scale that stands for a rational is used only after an
  exhaustive check over the reachable accumulator range.
- i8 results of wrapping arithmetic are accumulated at full width and truncated by selecting the stored low byte.
- i32 multiplication uses signed base-256 digits and shifted partial sums, modulo 2^32.
- Fences separate a DRAM write from a later read, and overlapping loads; the RTL orders neither.
- Interface movement operations use loads and stores only, because their capsules forbid compute commands.

## Limits

- Arithmetic on f32 storage by literals, other than x * 1 and x / 1, is the declared quantized model: byte quantization at 1/64, the
  exact rational operation, byte quantization at 1/64, one dequantization. Both scales come from the fixed [-1, 1] observer domain
  (`scalarfn.declared_quantization`). Beside integer contractions the same arithmetic is an IEEE host task instead.
- In a device task the host executes loops, addresses and command issue only. Arithmetic on f32 storage runs in explicit host tasks,
  and only in programs that also contain device contractions.
- In a program with integer contractions, quantize, dequantize and the exact rational readout are also host tasks, the site the
  software specification gives them (`mixed.prefers`). Programs without a contraction keep the exact mesh lowering.
- Output-stationary selection: linalg sources carry no dataflow marker. `compose.py` states its selection rule and the
  K threshold, which is a policy chosen to fit the public capsules, not a property derived from the hardware.
