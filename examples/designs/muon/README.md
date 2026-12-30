# Muon

One core that runs the same instruction on a group of threads at a time. The design describes the core alone. [Radiance](../radiance/README.md) puts two of them beside a matrix unit.

| Fact | Value | Declared in |
|---|---|---|
| Threads per group | 16 | `config.py` |
| Groups per core | 8 | `config.py` |
| Register width | 32 bits | `config.py` |
| Architectural registers | 128, addressed by 8-bit fields | `config.py`, `isa_encoding.py` |
| Instruction width | 64 bits | `isa_encoding.py` |
| Branch stack | 8 entries per group. A branch all threads take the same way uses one too | `config.py`, `sw.py` |

A split pushes onto the internal stack and a join pops it. Neither passes a token through a register. The selector of a shift sits in bits 58 to 52, apart from its five-bit count. The legacy `BAR` instruction is not available.

| View | Declared | Left open |
|---|---|---|
| Configuration | The sizes above and a stack word stride of 16 | Physical register banking and memory capacities |
| Instructions | Fixed-format register fields, split and join, fences, one barrier | Optional instruction families. Only synchronous spawning of groups is modeled |
| Arithmetic | Wrapping 32-bit integers. Binary32 add, subtract, multiply and fused multiply-add, rounded to nearest even | The live rounding mode, floating flags, any order of reduction |
| Software | One 32-bit register set per thread, shared by the integer and the floating view | Address translation, cache coherence and timing |
| Applications | The standard captures as requests | Placement on the device and accuracy |
| System | A block callback with its launch, barrier and two fence scopes | Everything outside the core. A containing system adds it |

## Check it

Run from the repository root. `merlin design support` needs PyTorch and model2MLIR.

```sh
spec=examples/designs/muon/spec
merlin design lint "$spec" --python --effects
merlin design system "$spec" --out "$OUT/core.json"
merlin design support "$spec" --out "$OUT/support"
MERLIN_DESIGN_SPEC="$spec" python -m pytest -q "$OUT/support/tests/test_support.py"
python -m pytest -q tests/unit/contracts/test_wide_simt.py tests/unit/compiler/test_pointwise_words.py \
  tests/unit/compiler/test_fused_equations.py
```

`support/tests/case-003/` is the binary32 addition: the captured program, its operands and **reference results**, the MLIR and the placement. `support/fused/fmadd_s/` holds the fused multiply-add. `FMADD_S_DYN` takes its rounding from a live register, so the generator reports `requires_live_rounding` for it.

None of this runs the device. The sources of the instruction layout, the simulator and the callback are pinned in [`provenance/sources.json`](provenance/sources.json): [radiance](https://github.com/ucb-bar/radiance), [muon-mlir](https://github.com/ucb-bar/muon-mlir) and [cyclotron](https://github.com/hansungk/cyclotron), the simulator of the Muon core, a public repository in its author's account. See [declare lane arithmetic and mask updates](../../../docs/01-describe-a-design/declare-lane-arithmetic-and-mask-updates.md) for the declarations this design uses.
