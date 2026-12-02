# Expert MLP capacity with no DRAM

The [capacity receipt](evidence/smolvla-expert-mlp-vmem-capacity-v1.json) reads
the pinned complete SmolVLA safetensors header and verifies layer-0 MLP
weights: gate and up are `[2048,720]`, down is `[720,2048]`, with no biases.
The source sequence has 50 rows. For a 32-row Atlas tile, it budgets a
64-row padded layout so the second tile has 18 valid and 14 padded rows.
It budgets an explicit 4-byte guard after each peak allocation and starts
VMEM at `0x1000`.

The gate and up projections share a 704-column FP8 weight bank slot. Each
phase loads gate weights, computes its gate output into a temporary BF16
slice, replaces those immutable weights with up weights, then computes up and
would apply SiLU(gate)×up on Atlas into the padded 64×2048 BF16 intermediate.
The phases are 704, 704 and 640 output columns. Interleaving gate/up weight
loads lets a single temporary gate slice be reused. A full MLP has six such
gate/up weight loads and three down weight loads. The down projection uses
256, 256 and 208 valid columns, with the last phase padded to 224 columns.

| Phase family | Peak VMEM bytes including guard | Headroom below 1 MiB | Largest weight bank | Scratch and constants |
| --- | ---: | ---: | ---: | ---: |
| Gate/up fused candidate | 989,188 | 59,388 | 518,144 B | 16 KiB + 4 KiB |
| Down projection | 905,220 | 143,356 | 524,288 B | 16 KiB + 4 KiB |

The largest gate/up phase also holds padded M64×K736 BF16 input (94,208 B),
the M64×N2048 BF16 fused intermediate (262,144 B), and a M64×N704 BF16
temporary gate slice (90,112 B). The down phase holds the same intermediate
and a padded M64×N736 BF16 output (94,208 B). A larger 800-column gate/up
bank is rejected at 1,072,132 bytes with the same regions.

**This is a capacity result only.** The source-derived full-K gate output
tiles do execute in the pinned model, but the complete 50×2048 gate, up,
SiLU/multiply, and down path does not. The plan has not proved that 16 KiB
scratch suffices for an emitted schedule, that the previous and next Atlas
layers can exchange padded tensors, or that the VPU EXP/RECIP/MUL sequence
matches an explicitly selected SiLU numerical policy. Immutable FP8 weights
must arrive via a device-side bank upload before each phase; no host readback
or numerical transformation of intermediates is allowed. The planner emits
no program and its `board_ready` field is false.

Reproduce with `plan_smolvla_expert_mlp_vmem_only.py --checkpoint
<pinned-model.safetensors> --out <fresh-task-tmp-json>`; the JSON binds the
checkpoint and generator SHA-256. Use `--gate-bank 800` to reproduce the
capacity refusal.
