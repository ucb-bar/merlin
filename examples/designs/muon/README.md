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

The compiler's block callback requires 16 lanes and a stack stride of one or sixteen words. Other lane counts can describe a standalone core when each floating-point pipeline divides the warp into whole packets.

Each core has 256 physical registers. Register zero is reserved. The rename counter signals overflow on the 255th distinct nonzero destination across all warps. Rewriting the same register in the same warp reuses its slot. Replay counts only assignments visible in the trace.

In `ALUPipe.scala`, a conditional branch redirects the warp if **any active lane** satisfies the comparison. Cyclotron uses the first active lane, so it can disagree when threads compare differently. `JALR` takes the target from the first active lane in both implementations.

A split pushes onto the internal stack and a join pops it. Neither passes a token through a register. The selector of a shift sits in bits 58 to 52, apart from its five-bit count. The legacy `BAR` instruction is not available.

| View | Declared | Left open |
|---|---|---|
| Configuration | The sizes above and a stack word stride of 16 | Bank contention and cache timing |
| Instructions | Fixed-format register fields, split and join, fences, one barrier | Optional instruction families. Only synchronous spawning of groups is modeled |
| Arithmetic | Wrapping 32-bit integers. Binary32 add, subtract, multiply and fused multiply-add, rounded to nearest even | The live rounding mode, floating flags, any order of reduction |
| Software | One 32-bit register set per thread, shared by the integer and the floating view | Global address translation and cache coherence |
| Applications | The standard captures as requests | Placement on the device and accuracy |
| System | A block callback with its launch, barrier and two fence scopes | Everything outside the core. A containing system adds it |

Each lane computes a 32-bit address. The global and shared ports carry the low 31 bits, so `0` and `0x80000000` reach the same word. Global offsets go through the cluster's programmable address prefix.

`LW_SHARED` and `SW_SHARED` reach 128 KiB of shared RAM. The cluster also sets address bit 30 here, so `0x40000000` names the first word too. The last word starts at offset `0x1fffc`. Mailbox accesses require canonical offsets on a separately declared register page.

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
