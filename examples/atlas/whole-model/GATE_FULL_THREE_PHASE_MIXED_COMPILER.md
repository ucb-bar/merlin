# Full pretrained gate with both MXUs

This offline result compiles and models the complete pretrained SmolVLA gate
fraction M50 × N2048 × K720. All 50 valid rows and 2,048 output channels are
covered by 32 source-derived N64 subgroup programs. Each subgroup processes
two M32 blocks and all 23 K32 panels; the second M block has 18 valid and
14 zero-padded rows. Local N tile 0 uses MXU0's ordered BF16 FMA arithmetic,
and local N tile 1 uses MXU1's anchored IPT cap448 arithmetic. Each unit's
output is checked against its own independent exact target oracle.

`prepare_gate_full_three_phase.py --mixed-units` emits a checked Merlin
semantic request and Atlas resident virtual IR for every subgroup, then uses
the single `--atlas-bringup-no-dram` mode flag and the registered optimized
`--atlas-compile` pipeline. The source mapping is a checked gate-specific
lowering of pretrained tensor capture; it is not a general full-model
compiler. The [compile manifest](fixtures/gate_full_three_phase_mixed_compiler/manifest.json)
records each phase/group, semantic request digest, source receipt SHA-256,
source request SHA-256, virtual IR SHA-256, image SHA-256, and image size. All
32 compiled images and compile receipts are packaged with it for model
replay. The source emitter reproduces the virtual sources and requests;
their manifest hashes allow byte-for-byte checks after regeneration.
The largest image is **5,700 bytes**, below Merlin's practical 64 KiB
program cap. The selected RTL is
`0079c0541111197741a231c002e3843fa6f545b2`, and the Atlas compiler
binary SHA-256 is
`6be8e4adf6ca0c7b8c9fedffd09ba96f6cf18defad773b3a8d4560767af1c294`.
Every image is VMEM-resident, has zero DMA instructions, and requires no DRAM.

`profile_gate_full_three_phase_same_core.py --mixed-units` ran all 32 images
on **one retained-VMEM `npu_model` Core per run**, twice with separate
randomized initial states. The host staged 94,208 BF16 activation bytes once,
initialized the persistent output region once, and uploaded only immutable
prequantized FP8 weights at the three phase boundaries:

| Phase | N channels | Immutable weight upload |
| --- | ---: | ---: |
| 0 | 896 | 659,456 bytes |
| 1 | 896 | 659,456 bytes |
| 2 | 256 | 188,416 bytes |

The total immutable upload is **1,507,328 bytes**. Between subgroup
launches, the model reloads IMEM after halt and never writes VMEM. It never
copies a model VMEM snapshot back as the next launch's input. After every
launch, all **1,046,528 VMEM bytes** outside the reserved 2 KiB PACK scratch
matched the expected state, including prior outputs and guards. The final
output contains **102,400 valid elements** and 28,672 padded-row elements;
all 131,072 BF16 positions matched unit-specific target oracle bytes. Both
complete runs had identical cycle, instruction, busy and output receipts.
The pinned model revision is
`74982e7c68bd28ba6505b4df37290f198102ccce`.

| Complete 32-launch model interval | All MXU0 gate | Mixed MXU0 + MXU1 gate |
| --- | ---: | ---: |
| Compute cycles | 365,312 | **320,960** |
| Retired instructions | 46,068 | 45,492 |
| Valid source MACs/cycle | 201.82 | **229.71** |
| MXU0 engine busy | 78.57% | 75.23% |
| MXU1 engine busy | 13.49% | 31.84% |
| VPU engine busy | 55.90% | 63.63% |
| Mean absolute error vs source FP32 | 0.02144819 | 0.01895915 |
| Max absolute error vs source FP32 | 0.23705935 | 0.23705935 |

The mixed schedule improves complete-interval valid MAC throughput by
**13.8%**. Engine busy includes weight pushes and pops and is separate from
useful MAC throughput. The all-MXU0 program's MXU1 busy is compiler PACK
relayout, not useful gate matmul. The two arithmetic policies yield different
target bytes, so the mixed result is an ablation, not a byte-identical
replacement for the all-MXU0 reference.

The [model receipt](fixtures/gate_full_three_phase_mixed_compiler/model_receipt.json)
reports **compute-only** model cycles. Physical UART/JTAG weight upload and
halted IMEM reload times were not modeled or measured; they must be added to
estimate board end-to-end latency. No physical board ran.

The packaged binaries and receipts can be replayed without recompiling:

```sh
PYTHONPATH="$MODEL_ROOT:$ATLAS_SOURCE:$ATLAS_SOURCE/python:src" python \
  examples/atlas/whole-model/profile_gate_full_three_phase_same_core.py \
  --compiled-root examples/atlas/whole-model/fixtures/gate_full_three_phase_mixed_compiler \
  --mixed-units \
  --fixture-npz examples/atlas/whole-model/fixtures/gate_full_m50n2048/tile.npz \
  --fixture-receipt examples/atlas/whole-model/fixtures/gate_full_m50n2048/receipt.json \
  --atlas-source "$ATLAS_SOURCE" --model-root "$MODEL_ROOT" \
  --model-git-dir "$MODEL_GIT_DIR" --out "$TMPDIR/mixed-full-replay.json"
```
