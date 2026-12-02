# Full pretrained SmolVLA expert MLP, offline Atlas model

This schedule covers expert layer 0 gate/up K720 → VPU SiLU×up → down K2048
for the full source M50×N720 output. It is two padded M32 blocks. Each block
has 64 connected gate/up channel producers and 23 complete-K down output
tiles, for 174 compiler-generated program images total. Gate/up and down
weights are source-derived TorchAO BF16-first E4M3 with Atlas E8M0 weight
code 116; BF16 activations are packed on Atlas with code 122. The checkpoint
has no expert MLP projection bias keys.

The BF16 source input is the **coherent new M50 capture** at
`model2mlir/workloads/smolvla/fixtures/expert_full_activation/tile.npz`,
SHA256 `824b4770d1bd70943560c95a50509090f728b5a088c3bbf4af38b07989894047`.
Its first M32 rows differ in 13,841 BF16 words from the earlier standalone
M32 fixture. Mixing the old M32 activation or its output oracle with this
capture would invalidate the result. The full checkpoint safetensors SHA256
is `7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb`.
The source activation came from a seeded synthetic model-ready input in the
SmolVLA end-to-end flow; it fixes representative layer geometry and pretrained
weights, not a measured robotics data distribution.

## Resident VMEM layout

| Purpose | Byte range, end exclusive |
| --- | ---: |
| M0 raw BF16 activation | 540,672–587,776 |
| Gate/up immutable weight slots | 587,776–634,880 |
| Gate/up scratch and 64 BF16 SiLU×up product tiles | 637,952–773,120 |
| 46 BF16 down output tiles | 786,432–880,640 |
| M1 raw BF16 activation | 880,640–927,744 |
| Atlas full resident external slot limit | 1,019,904 |
| Atlas private spill tail | 1,019,904–1,048,576 |

The first 23 down output tiles stay in VMEM while the second M block reuses
the product region. The M1 input strip is preloaded before the first phase;
no numerical activation or intermediate is uploaded afterward. At halted,
drained phase boundaries, the host may replace only immutable FP8 weights and
the next program. Down weights reuse the dead lower activation/weight region.
The exact ordered upload addresses and hashes are in `phase-manifest.json`.

`abi.json` lists the SHA256 of every generated virtual source. The committed
M1 producer K0 and final M1/N22 reducer show both bank-3 input and output
addressing, with one-flag Merlin source/compile receipts, machine IR, and
binary. Regenerate all sources with `generate_expert_full_layer_phases.py
--m-blocks 2 --n-tiles 23` using the three hashes in `abi.json`. Each phase
compiles through the existing **single** `--atlas-bringup-no-dram` target
flag with its virtual source and source receipt. The manifest builder can
rerun all 174 such compilations using `--compile-all`; it checks each image
against the model receipt. A bare workload name cannot yet launch the whole
layer because Merlin's current adapter compiles one virtual image per call.

From the Merlin worktree in a managed task, with its sibling Model2MLIR and
Atlas-MLIR worktrees available, regenerate and check the ordered manifest:

```sh
PYTHONPATH=../atlas-mlir/python python examples/atlas/whole-model/generate_expert_full_layer_phases.py \
  --out-dir "$TMPDIR/expert-full-sources" --m-blocks 2 --n-tiles 23 \
  --gate-up-fixture-sha 6cea272cca0bea4ac94c38a6d91c641377afd6d5ce40972f6998d394bc867af8 \
  --down-fixture-sha dca6cd4e92d4765563c0752407c5a579329b42dcb5a79acd98f70b69b168ae2b \
  --activation-fixture-sha 824b4770d1bd70943560c95a50509090f728b5a088c3bbf4af38b07989894047
PYTHONPATH=../atlas-mlir/python:examples/atlas/whole-model python \
  examples/atlas/whole-model/build_expert_full_layer_manifest.py \
  --phase-dir "$TMPDIR/expert-full-sources" \
  --model-receipt examples/atlas/whole-model/evidence/smolvla-expert-full-m50n720-model-v1.json \
  --activation-fixture ../model2mlir/workloads/smolvla/fixtures/expert_full_activation/tile.npz \
  --gate-up-fixture examples/atlas/whole-model/fixtures/expert_full_gate_up_fp8.npz \
  --down-fixture examples/atlas/whole-model/fixtures/expert_full_down_fp8.npz \
  --out "$TMPDIR/expert-full-manifest.json" \
  --compile-all --merlin-src src --atlas-bin "$ATLAS_BIN" \
  --atlas-source ../atlas-mlir --compile-out "$TMPDIR/expert-full-images"
```

`--compile-all` invokes Merlin's one flag once per phase and compares each
emitted image against the model receipt. It takes time; omit it to regenerate
and verify only source/upload hashes. Set `$ATLAS_BIN` to the built directory
containing `atlas-opt` and `atlas-emit` from Atlas-MLIR revision `84fa32c`.

The independent ordered MXU0 oracle uses selected RTL BF16 `fma_bits` and
VPU BF16 TANH/multiply behavior. For this full replay, an O3 native port
accelerated the FMA loop after 111,520 scalar triples and K32/K64/K736/K2048
dots matched pinned Python `npu_model` bit for bit. Build it with:

```sh
g++ -O3 -std=c++17 -shared -fPIC examples/atlas/whole-model/ordered_fma_oracle.cpp -o "$TMPDIR/ordered_fma_oracle.so"
```

The model receipt records all 174 image bytes/SHA, exact source fixture and
compiler/model revisions, per-phase cycle and instruction counters, and
the SHA of the **entire 1 MiB VMEM** after every phase in two initialized
seeds. Every byte is also checked immediately after each upload. Source
FP32 versus quantized target errors are
reported separately from bit-exact target model checks.

## Measured offline result

Both seeds, 317 and 719, passed all 174 phases. The model receipt is
`../../evidence/smolvla-expert-full-m50n720-model-v1.json`; the final complete
VMEM SHA256 is
`bcae796aea2047f6726612e29389ee4eb5da85a00639f3dc31a96556e1860bea`.
All 50×720 natural output elements were produced in 64×736 padded physical
tiles. The largest program image is 6,176 B.

| Compute-only quantity | Result |
| --- | ---: |
| Device cycles, excluding uploads | 1,351,658 |
| Useful pretrained MACs | 221,184,000 |
| Useful MAC/device cycle | 163.64 |
| MXU0 busy duty | 86.36% |
| VPU busy duty | 92.34% |
| MXU1 busy duty | 0% |
| Immutable weight bytes uploaded after initial staging | 8,996,864 |
| Program image bytes uploaded | 871,016 |

Against the captured unquantized FP32 source output, the quantized BF16
target has MAE 0.01022, RMSE 0.01311, and maximum absolute error 0.08411
over the 36,000 natural elements. The source output RMS is 0.18456, so this
RMSE is 7.10% of source RMS. These source-vs-target errors measure the chosen
Atlas quantization; the separate ordered target oracle matched the model
outputs exactly.

This is offline model qualification. Program and immutable weight upload
time is excluded from device cycle utilization; the physical USB/UART
transport and a safe board reset/upload protocol remain unqualified. There
were no board runs, DRAM accesses, or DMA operations.
