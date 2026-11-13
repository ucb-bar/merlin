# Atlas: whole-model entrypoints

The current board-disconnected SmolVLA campaign is tracked in the
[bounded offline goal](OFFLINE_12H_GOAL.md) and
[results/readiness matrix](OFFLINE_RESULTS_MATRIX.md). New executable
candidates use VMEM only, with no DRAM or DMA; model-only utilization and
earlier board results are labeled separately.

## Pretrained SmolVLA gate32 device-scale model check

`compile_gate32_device.py` compiles the pretrained, MXU0-domain 32×32×32
gate projection panel as one MXU0 matmul followed by a VPU BF16 multiply by
the declared `2^-16` scale. Inputs are the exact TorchAO FP8 bytes from
`gate32_mxu0_domain/panel.npz`; `profile_unit_tiles.py --device-scaled`
compares the physical device output to the fixture's BF16 words and verifies
all inputs, the constant, and guard bytes. The host stages and checks bytes;
all numerical work between input and output executes in the Atlas program.

The [gate32 model receipt](evidence/smolvla-gate32-device-model-v1.json)
records two exact, repeatable `npu_model` runs: 4,929 cycles and 51 retired
instructions per run; MXU0 busy 98 cycles, MXU1 busy 0, VPU busy 66, DMA busy
4,567. The image is 208 bytes (SHA-256
`ef84b9442379d27c63e22e9d606710fdd2ae46e32515ebb0d00d53c40f6bc661`).
Its 4,096-byte input DMA and 2,048-byte output DMA dominate the complete
modeled interval. This is model evidence, with zero board runs.

The compiler recipe requires a source-matched Merlin native snapshot and the
selected Atlas source and `ATLAS_OOT_BIN_DIR`. For example, from a prepared
task with `PYTHONPATH` including the matching Merlin `src`, Atlas root, and
Atlas `python` paths:

```sh
python examples/atlas/whole-model/compile_gate32_device.py \
  --fixture-npz /path/to/gate32_mxu0_domain/panel.npz \
  --fixture-receipt /path/to/gate32_mxu0_domain/receipt.json \
  --atlas-source /path/to/atlas-mlir --snapshot /path/to/snapshot \
  --out "$TMPDIR/gate32-device"
```

The image is **not board-ready**: its source and output are declared
`external`, and the selected native binding requires DRAM input/output
storage (`binding.py`, `AtlasNativeBinding.compile`). Its generated stream
loads and stores through DMA. The image fits the 64 KiB practical code cap,
and its three input buffers plus output total only 6,144 payload bytes, but
those size checks do not establish a VMEM-only execution path. A qualified
VMEM resident boundary and a model rerun of that changed image are needed
before any board use. No speculative binary patch or JTAG action was done.

A separate [hand-scheduled VMEM source](gate32_scaled_vmem.mlir) adapts the
already qualified on-chip GEMM/VPU instruction forms for this same gate32
panel. `profile_gate32_vmem.py` verifies and emits it with the selected Atlas
tools, then runs the pinned model twice against the independent pretrained
BF16 fixture. The [VMEM model receipt](evidence/smolvla-gate32-vmem-model-v1.json)
reports a 124-byte image (SHA-256
`9b78eca90eb5cce65bcde529eca3e43b0981c332c3bde478ea41cea4c7eda53d`),
zero DMA, a 4 KiB input/output window, exact output and guard checks, and
repeatable 832 modeled cycles. Its sampled in-program counters are 824 cycles
and 22 instructions; modeled MXU0/VPU busy cycles are 161/131. This source is
explicitly **hand-scheduled**, not a Merlin native binding publication. It has
zero board runs and remains separate from the DRAM-backed compiler evidence.

The [runtime-pack VMEM source](gate32_runtime_pack_vmem.mlir) starts from the
fixture's BF16 activation words in ordinary row-major order at VMEM
`0x1000..0x17ff`. The VPU packs them with E8M0 code 122, writes the packed
FP8 bytes at `0x2400..0x27ff` for checking, feeds MXU0 together with the
immutable TorchAO FP8 weight at `0x1800..0x1bff`, then applies the same
`2^-16` BF16 scale on the VPU. The BF16 result occupies
`0x1c00..0x23ff` in pair-halves layout. The
[runtime-pack model receipt](evidence/smolvla-gate32-runtime-pack-vmem-model-v1.json)
records two byte-exact runs against both the TorchAO FP8 activation and the
pretrained output oracle: 1,099 modeled cycles, 1,091 sampled cycles, 33
sampled instructions, MXU0/VPU busy 161/197 cycles, zero DMA. The image is
168 bytes, uses 6,144 VMEM bytes, and [passed once on the SoC board](../../../../atlas-mlir/examples/handoff/board_suite/GEMM32_FILE_DRIVEN.md). It is a separate
hand-scheduled program; its result does not qualify the native compiler's
BF16-to-FP8 fusion path.

For a separate scheduling ablation, [serial](gate32_two_panel_serial.mlir)
and [interleaved](gate32_two_panel_interleaved.mlir) hand-scheduled VMEM images
run the same prepacked gate32 fixture twice. The
[model overlap receipt](evidence/smolvla-gate32-two-panel-overlap-model-v1.json)
checks both exact outputs, both input pairs and guards in two repeat runs per
image. The serial image takes 1,528 model cycles and has zero concurrent
MXU0/VPU busy cycles; the interleaved image takes 1,401 cycles and has 66
concurrent busy cycles. Both retire 46 sampled instructions and have the same
MXU0/VPU busy totals (322/197 cycles), with zero DMA. The 127-cycle reduction
is a model result for two identical panels and explicit diagnostic waits. The
interleaved image passed on the SoC board at 1,393 sampled cycles; the serial
image was not board-run. This is not a runtime-pack pipeline result.

The corresponding VMEM-only [MXU1 runtime-pack image](gate32_runtime_pack_mxu1_vmem.mlir)
passed on the board at 1,091 sampled cycles and 33 instructions, using an
independent MXU1-cap448 BF16 oracle. Both gate tile runs restored the full
protected VMEM window and resumed the host. They are separate MXU0 and MXU1
runs, with no combined-unit utilization measurement. See the
[utilization ledger](SMOLVLA_UTILIZATION_LEDGER.md).

For a higher-occupancy model ablation, the [gate tile reuse sweep](GATE32_REUSE_SWEEP.md)
repeats one prepacked pretrained panel two, four or eight times with exact
outputs and zero DMA. The eight-panel interleaved image reaches 47.3% MXU0
and 26.6% VPU busy time, with 264 modeled concurrent busy cycles. This is
model-only schedule evidence, not eight distinct model tiles or a board run.

`profile_native_gate32_resident.py` replays the native 508-byte MXU1 resident
image against the same pretrained panel. The
[correct physical-staging receipt](evidence/smolvla-gate32-native-mxu1-physical-model-v1.json)
uses `pack_bf16_pair_halves` on the BF16 activation before the device's DRAM
input. It gets the exact TorchAO FP8 packed bytes and an exact independent
MXU1-cap448 dot plus VPU scale output in two model runs. The MXU1 target
output differs from the fixture's MXU0-ordered BF16 output by 796/2,048
bytes, as the two numerical policies differ. It takes 10,416 modeled cycles;
MXU0/MXU1/VPU/DMA busy cycles are 35/70/199/9,662. MXU0 appears in the
native pack region's implementation.

The [row-major diagnostic receipt](evidence/smolvla-gate32-native-mxu1-rowmajor-diagnostic-v1.json)
replays the BF16 bytes written by the original resident intake file. It
reproduces the staged FP8 16-byte chunk order `0,32,1,33,...,31,63` and
wrong final output. The compiler's region arithmetic matches its staged
bytes; the intake must publish and obey the BF16 pair-halves input ABI. The
runner's default physical mode asserts this and the independent MXU1 output
oracle. `--input-layout row-major --record-mismatch` only records the failing
diagnostic. Both receipts are model-only and have zero board runs.

## SmolVLA attention and vision patch diagnostics

The [attention VMEM diagnostic](ATTENTION32_VMEM.md) runs a 32-key QK→VPU
softmax/FP8 pack→PV chain in one zero-DMA program using MXU0, VPU, and MXU1.
Its pretrained head-0 panel passed two pinned model runs, but the Q/K/V inputs
are prepacked fixtures, the original reduction and sequence are larger, and
it has no board or full-layer equivalence result yet.

The [vision patch diagnostic](PATCH32.md) uses pretrained Conv2d weights and
a seeded image fixture for one K32 partial matrix panel. VPU activation pack,
MXU0 and VPU output scale passed both model and guarded SoC board checks.
Patch gathering was performed offline for the fixture; device gathering,
remaining reduction panels and post-reduction bias are pending.

## Independent MXU0 size ablations

`run_unit_ablations.py` generates 14 diagnostic GEMM cases: a 32×32 output
with K=32/64/128/256, plus independent M and N sweeps at 16/31/33/64/65.
It compiles each case through the Merlin native binding and writes
`ablation.json` with program size, live input/output footprint, and conservative
IMEM/VMEM admission checks. Supply `--max-cases 1` for the first tile. With a
pinned `npu_model` source and Git directory, `--model-root` and
`--model-git-dir` additionally invoke `profile_complete_projection.py` on
single-image cases; that profiler checks an independent Atlas arithmetic oracle
and records MXU0/MXU1/VPU busy-cycle deltas. A failed profile is retained in a
case log and makes the driver fail.

`--include-secondary` additionally tries an MXU1 tile, MXU0/MXU1 plus VPU
consumer graphs, and VPU-only add/mul/ReLU at 1/4/16/64 tiles. Compiler
refusals are retained as explicit cases. On the current compiler, all three
standalone 32×32 VPU operations, MXU0→VPU add/mul/ReLU, MXU1 32×32×32, and
two MXU0 products→VPU add compile. Mixed MXU0+MXU1→VPU and multi-tile VPU
requests are refused. The former needs mixed-unit DAG lowering; the latter
needs a pointwise loop or multiple bounded tile launches. These results
identify lowering work; they are not performance or numerical measurements.
The [mixed-unit gap](MIXED_MXU_ABLATION_GAP.md) records the exact binding and
verification changes needed before a safe MXU0+MXU1→VPU overlap experiment.
The [eight executed secondary model cases](evidence/atlas-unit-ablations-model-v1.json)
record exact synthetic output/guard checks, repeatable cycle and instruction
CSR deltas, per-unit busy cycles, and DMA byte counts. They are model-only
measurements of compiled target code.

Generated programs use DRAM/DMA. The board field is therefore explicitly
`requires_vmem_resident_lowering`, even if image and buffer sizes fit; this
driver never touches JTAG. MXU1 continuation and simultaneous unit overlap
require separately qualified execution and model traces.

The first executed 32×32×32 MXU0 case has a compact
[cycle-model receipt](evidence/atlas-mxu0-ablation-32-model-v1.json). Its two
samples are numerically exact but fail the selected cycle repeatability gate;
the receipt preserves both samples and labels the synthetic operands.
Do not use this sweep's compile status as numerical or board evidence.

For the 2026-11-06 bringup review, see the [meeting brief and figure set](MEETING_BRIEF_2026-11-06.md).
The [split PR merge audit](PR_MERGE_READINESS_2026-11-06.md) records the
published heads, local commits, checked gates, and remaining merge blockers.
The generated package includes a 43-row `coverage_matrix.csv` that labels
planned family/phase demand, diagnostic bodies, measured bodies, and missing
source-equivalent operator, layer, and RTL evidence.
The [measured M/N/K sweep](MEASURED_SHAPE_SWEEP.md) records the diagnostic
π₀.₅ expert projection receipts and their pinned memory/numeric contract.
The [attention-score probes](ATTENTION_SCORE_PROBES.md) record Q·Kᵀ bodies for
both models, with full attention still unmeasured.
The [measured attention-score sweep](MEASURED_ATTENTION_SCORE_SWEEP.md) records
18 selected M/N/K body measurements and their verification tiers.
The [staged attention score and softmax probe](STAGEWISE_ATTENTION_SCORE_SOFTMAX.md)
passes measured Q·Kᵀ values through separately measured score scaling and
softmax programs. The [staged value-product probe](STAGEWISE_ATTENTION_VALUE_PRODUCT.md)
continues with eight measured P·V heads and an uncompiled probability-scale
ablation. The [staged O projection](STAGEWISE_ATTENTION_OUTPUT_PROJECTION.md)
feeds those measured heads into the selected output-projection program. The
[application quantization audit](APPLICATION_QUANTIZATION_GAP.md) compares its
scale-zero conversions with the isolated scaled projection contracts. These
separate programs do not measure a complete attention or layer execution.
The [global projection scale probe](GLOBAL_PROJECTION_SCALE_CANDIDATES.md)
tests six shared format-only scale pairs and counts isolated FP8 codes outside
the selected application's input domain.
The [compiled +3/+11 diagnostic](COMPILED_GLOBAL_SCALE_DIAGNOSTIC.md) binds
generated C conversion to captured Q and down operands, measures both MXU0
matrix bodies, and compares Q with same-byte hand-scheduled MXU1.
The [measured Q/K/V propagation analysis](MEASURED_QKV_PROPAGATION.md) uses the
isolated projection outputs in source F32 downstream attention math to
separate projection-error contributions; the downstream programs have not run
on those projected values.
The [π₀.₅ patch-convolution matrix diagnostic](PATCH_CONV_MATRIX_DIAGNOSTIC.md)
records source flattening, compiler factors, and the missing full-convolution
steps.

See the [first shape and scale ablation results](ABLATION_RESULTS.md) and the
[chip bringup measurement plan](BRINGUP_MEASUREMENTS.md) for the current
evidence and the RTL/hardware experiments that remain.
The [all-layer latency and utilization status](LATENCY_UTILIZATION_STATUS.md)
counts every observed operation and operand edge, preserves numbered layers,
and separates the ledger's five partial `npu_model` body profiles, two
complete diagnostic anchor projections, and seven shape variants from
missing full-layer timings.
[`build_latency_utilization_ledger.py`](build_latency_utilization_ledger.py)
generates `ledger.json`, `operands.csv`, and `layers.md` from pinned exports and
compiler reports. Regenerate the π₀.₅ observed export with the current
`export_pi05_shapes.py` before building the ledger; each node now retains its
concrete `module_path` alongside the normalized grouping role.
The [host ISA, model-memory, and RTL route](NPU_MODEL_RTL_ROUTE.md) records the
existing QEMU-to-`npu_model` bridge and the calibrated DMA curve selected for
the first timing receipts.
The [complete projection profile](COMPLETE_PROJECTION_PROFILE.md) gives the
persistent-Core method and reproduction commands for the two priority Gemma
decode and π₀.₅ expert geometries.

## Source-derived shape demand

[`decompose_shapes.py`](decompose_shapes.py) turns the pinned
[`shape_contracts.json`](shape_contracts.json) into a grouped shape demand for
Gemma 2 2B prefill and decode and π₀.₅ prefix and repeated expert steps. From the
managed task, run:

```sh
python examples/atlas/whole-model/decompose_shapes.py \
  --model2mlir ../model2mlir \
  --out-dir "$TMPDIR/atlas-shape-demand"
```

It checks the three model2MLIR source-file hashes before writing deterministic
`shape-demand.json` and `shape-demand.md`. The specification pins model2MLIR
`b7a422d`, openpi `215abfb`, and Transformers 4.53.2. Gemma uses the loader's
128-token prefill and 32-step static-cache decode defaults; π₀.₅ uses three
224-pixel images, 200 language tokens, 50 action tokens, and 10 expert steps.
Each row carries call count, phase, source dtype, shape geometry, known FLOPs,
logical source bytes, and a pinned kernel-library coverage status. Unsupported
head dimensions and RMSNorm widths are named explicitly. Unknown work stays
`null`. The report is a **source-derived structural plan**, with no claim of
checkpoint weights, `torch.export` coverage, Atlas compilation, or device cycles.

[`shape_coverage_matrix.py`](shape_coverage_matrix.py) combines that plan with
the observed FX inventories and compiler sweeps into a compact model/family
matrix. It also lists the most repeated and largest GEMM shapes and identifies
which M/N/K, attention, and convolution size axes have actually been tested.
The current sweep covers source-derived model GEMM geometries, observed
attention-body geometries, and a few boundary cases. The companion
[`ablate_gemm_shapes.py`](ablate_gemm_shapes.py) and
[`ablate_attention_shapes.py`](ablate_attention_shapes.py) change M, N, or K
one at a time around repeated model shapes and report compiler acceptance,
program size, memory footprint per launch, and planned launches. Attention
cases compile only Q·Kᵀ matrix bodies; they exclude masks, softmax, softcap,
and the value product. These sweeps do not measure NPU cycles, RTL cycles,
host latency, or numerical accuracy. Source-plan counts include 32 Gemma decode
steps and 10 pi0.5 denoising steps, while the observed FX inventories describe
one exported graph each.
The companion MLIR inventory in
[`inventory_models.py`](../../../merlin/experiments/llm_kernel_vs_compiler_v0/scripts/inventory_models.py)
should replace source assumptions with observed operations once full captures
are available.

For a full 26-layer **source-operator inventory** without the gated checkpoint,
use the pinned Transformers 4.53.2 environment and run:

```sh
PYTHONPATH=../model2mlir python examples/atlas/whole-model/export_gemma_shapes.py \
  --model2mlir ../model2mlir --layers 26 --sequence 128 \
  --out "$TMPDIR/gemma-prefill-observed.json"
PYTHONPATH=../model2mlir python examples/atlas/whole-model/export_gemma_shapes.py \
  --model2mlir ../model2mlir --layers 26 --phase decode \
  --sequence 1 --capacity 160 --out "$TMPDIR/gemma-decode-observed.json"
```

The script also writes sibling Markdown tables with operator counts and grouped
GEMM and attention geometry. It invokes the pinned Gemma random-init loader on
Meta tensors and checks that all 26 attention-score softcaps and
the final-logit softcap remain in the export. This requires the loader's eager
attention setting: Transformers 4.53.2's generic SDPA path drops Gemma's
attention softcap argument. Decode uses the functional fixed-capacity cache;
its 4.53.2 compatibility path has been checked against a small real-tensor
Gemma sequence. The report has no real weights, measured DRAM
traffic, Atlas execution, or numerical accuracy claim. The native 4 KV heads
are expanded to 8 before the exported attention matmuls.

After generating `shape-demand.json`, the diagnostic GEMM sweep, and the
attention/conv sweep, run the one-axis ablations with the same pinned native
snapshot and Atlas binaries:

```sh
PYTHONPATH=src:../atlas-mlir/python python \
  examples/atlas/whole-model/ablate_gemm_shapes.py \
  --demand "$TMPDIR/atlas-shape-demand/shape-demand.json" \
  --snapshot "$TMPDIR/shape-sweep/snapshot" \
  --atlas-source ../atlas-mlir --atlas-bin "$ATLAS_MLIR_BIN" \
  --out "$TMPDIR/gemm-ablation"
PYTHONPATH=src:../atlas-mlir/python python \
  examples/atlas/whole-model/ablate_attention_shapes.py \
  --observed-sweep "$TMPDIR/attention-conv-sweep/sweep.json" \
  --snapshot "$TMPDIR/shape-sweep/snapshot" \
  --atlas-source ../atlas-mlir --atlas-bin "$ATLAS_MLIR_BIN" \
  --out "$TMPDIR/attention-ablation"
```

## pi0.5 observed prefix and expert step

[`export_pi05_shapes.py`](export_pi05_shapes.py) uses the pinned official openpi
source at `215abfb` and its PyTorch 2.7.1 / Transformers 4.53.2 stack. Place the
source archive and a CPU environment inside the managed task's `$TMPDIR`:

```sh
curl -L --fail https://github.com/Physical-Intelligence/openpi/archive/215abfb217dbac7d5f1273282331b9b1866c0479.tar.gz \
  -o "$TMPDIR/openpi-215abfb.tar.gz"
mkdir -p "$TMPDIR/openpi_source"
tar -xzf "$TMPDIR/openpi-215abfb.tar.gz" -C "$TMPDIR/openpi_source" --strip-components=1
uv venv --python 3.12 "$TMPDIR/pi05-venv"
uv pip install --python "$TMPDIR/pi05-venv/bin/python" 'torch==2.7.1+cpu' \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$TMPDIR/pi05-venv/bin/python" \
  'transformers==4.53.2' 'numpy==1.26.4' 'jax[cpu]==0.5.3' \
  'flax==0.10.2' 'orbax-checkpoint==0.11.13' 'beartype==0.19.0' \
  'jaxtyping==0.2.36' 'chex==0.1.90' 'ml_collections==1.0.0' \
  'xdsl==0.74.0' 'structlog==25.5.0' safetensors \
  augmax einops pillow equinox opencv-python-headless
```

The pinned openpi PyTorch implementation replaces three Transformers model
files. Install those copies into this disposable environment as openpi requires:

```sh
OPENPI_SOURCE="$TMPDIR/openpi_source" "$TMPDIR/pi05-venv/bin/python" - <<'PY'
from pathlib import Path
from importlib.util import find_spec
import os
import shutil

source = Path(os.environ["OPENPI_SOURCE"]) / "src/openpi/models_pytorch/transformers_replace/models"
target = Path(find_spec("transformers").origin).parent / "models"
for model in ("gemma", "siglip", "paligemma"):
    for path in (source / model).iterdir():
        if path.is_file():
            shutil.copy2(path, target / model / path.name)
PY
```

Then run the metadata-only export from the Merlin worktree:

```sh
PYTHONPATH="$TMPDIR/openpi_source/src:../model2mlir" \
  "$TMPDIR/pi05-venv/bin/python" examples/atlas/whole-model/export_pi05_shapes.py \
  --model2mlir ../model2mlir --openpi-source "$TMPDIR/openpi_source" \
  --out "$TMPDIR/pi05-observed.json"
```

The script verifies relevant openpi source files, installed Transformers
replacements, and model2MLIR bytes against the shape contract. Its JSON and
Markdown reports separate the one-time vision/language prefix from one
denoising step, with the planned ten-step workload counts shown separately.
The report also checks GEMM and attention shapes/counts and patch convolution
counts against the source-derived plan. It uses Meta tensors with no checkpoint
values, so the FLOP/byte estimates are structural, and host preprocessing stays
outside the captured graph.

## Public pi0.5 checkpoint bytes

[`pi05_checkpoint_manifest.json`](pi05_checkpoint_manifest.json) pins the
official `pi05_base/params` Orbax objects by GCS generation, size, and CRC32C
(and MD5 where the object supplies it). The 20 objects total 12,441,721,931
bytes. [`fetch_pi05_checkpoint.py`](fetch_pi05_checkpoint.py) downloads into a
task-local directory, verifies each object, and writes a receipt. Interrupted
downloads can resume from their `.partial` files. Install `google-crc32c` in
the task's pi0.5 environment, then run:

```sh
uv pip install --python "$TMPDIR/pi05-venv/bin/python" google-crc32c
"$TMPDIR/pi05-venv/bin/python" \
  examples/atlas/whole-model/fetch_pi05_checkpoint.py \
  --destination "$TMPDIR/pi05_base/params" \
  --receipt "$TMPDIR/pi05-checkpoint-receipt.json"
```

This verifies the checkpoint transport only. The pinned openpi source provides
`examples/convert_jax_model_to_pytorch.py` for Orbax restoration and PyTorch
mapping. A deployment calibration must check that conversion and use actual
representative observations before fixing Atlas FP8 scales or model layer error.

[`probe_pi05_expert_checkpoint.py`](probe_pi05_expert_checkpoint.py) applies
that pinned conversion to all 11 parameters of expert decoder layer 0, checks
the seven projection layouts against independent JAX einsums, and executes
the pinned PyTorch layer with real checkpoint weights. The hidden state,
conditioning, prefix KV, and mask are reproducible seeded synthetic inputs.
Its [receipt](evidence/pi05-expert-checkpoint-source-v1.json) records weight,
input, and output hashes. On this synthetic input, attention scores range from
−23.05 to 13.78. A BF16 score-rounding proxy changes softmax probabilities by
up to 0.00914 absolute; this proxy does not execute Atlas softmax. The run
supplies a source reference for the next Atlas comparison; it does not measure
Atlas latency, layer error, or model accuracy.

The same run uses pinned `npu_model` RTL FP8 pack/unpack to sweep independent
E8M0 activation and weight exponents by −2 through +2 for Q, K, V, O, and
gate/up/down. With ideal float matrix multiplication after unpack, baseline
projection RMS errors range from 0.55% to 3.67% of each source projection's
RMS on these synthetic activations; none has a baseline saturation candidate.
The generated meeting package includes a seven-projection figure and
`pi05_expert_checkpoint_scale_sweep.csv`.
These are format-only errors, not Atlas device or composed-layer errors.

The [generated softmax host preparation probe](evidence/pi05-expert-softmax-prepare-v3.json)
reconstructs the source expert layer's 407,200 attention scores from staged
Q/K outputs and prefix keys, checks them against the pinned source statistics,
and calls the actual generated `region_117` C admission and BF16 packing
functions. The source mask has only `0x00000000` and `0xff333332` values and
534 allowed columns per row. The C accepts the source values and rejects an
invalid mask code, a fully excluded row, and a NaN score. This validates the
host input path for one softmax region. The [real softmax device result](REAL_EXPERT_SOFTMAX.md)
runs the compiled region on those exact source-derived bytes. Two cold model
runs take 7,073,477 cycles and produce the same output. The independent check
finds output probability row sums of 1.015–1.072 versus about 1.0 in the
source. This is a numerical qualification issue, with no complete-layer or
RTL timing claim.

```sh
PYTHONPATH="$TMPDIR/openpi_source/src" "$TMPDIR/pi05-venv/bin/python" \
  examples/atlas/whole-model/probe_pi05_expert_checkpoint.py \
  --checkpoint "$TMPDIR/pi05_base" \
  --checkpoint-receipt "$TMPDIR/pi05_checkpoint_full_receipt-v1.json" \
  --openpi-source "$TMPDIR/openpi_source" \
  --npu-model-source "$TMPDIR/npu_model_source" \
  --out "$TMPDIR/pi05-expert-checkpoint-source.json"
```

To bind the source run to the conditional one-layer compiler artifact, add
`--application-c <artifact>/application-c.json` and
`--fixture-out "$TMPDIR/pi05-expert-application-inputs"`. The probe checks all 18 ordered
input types and writes their exact bytes plus the source output under the
task's `.tmp/`. The [input manifest](evidence/pi05-expert-application-input-fixture-v1.json)
pins 96,792,288 input bytes and the
[compiled C ABI](evidence/pi05-expert-application-c-v1.json). The bulk binary
fixture remains task-local and can be regenerated from the verified checkpoint
and seed. Staging is not execution of the generated Atlas application.

The staged fixture also feeds a measured **expert layer 0 Q projection**.
[`prepare_pi05_expert_projection_operands.py`](prepare_pi05_expert_projection_operands.py)
reconstructs the exact source activation, checks its hash, and packs it and
the public checkpoint Q weight with pinned E4M3/E8M0 arithmetic. The
`region_041` program of the conditional one-layer application runs the
complete `(50,2048,1024)` projection on the pinned device model. Its
[profile and independent verification](REAL_EXPERT_Q_DIAGNOSTIC.md) record
model cycles, physical DMA bytes, numerical error, and exact reproduction
commands. This measures one projection; the composed source layer has still
not run on Atlas. A separate hand-scheduled MXU1 diagnostic covers all 128
output tiles with identical physical E4M3 operands and a full-output
comparison; it is not a selected semantic compiler lowering.

The [seven-projection measurement table](REAL_EXPERT_PROJECTIONS.md) extends
that check to K, V, O, gate, up, and down at their full source shapes. Each
uses its own checkpoint weight and source-derived activation. The meeting
package retains the seven receipts, raw output bytes, independent checks, and
the per-projection latency, DMA, utilization, and error comparison. The
projections are independent measurements; no composed layer has run.

[`probe_pi05_weight_quant.py`](probe_pi05_weight_quant.py) restores the verified
Orbax params and selects the real `action_in_proj` weight and bias. It probes
the pinned `npu_model` RTL FP8Pack/E8M0 and BF16 format on a seeded synthetic
activation, then reports weight saturation, flushed values, and isolated
projection error. This is a format and source-weight check; its one tensor-wide
scale choice and ideal output rescale are not a calibrated compiled layer.

```sh
"$TMPDIR/pi05-venv/bin/python" \
  examples/atlas/whole-model/probe_pi05_weight_quant.py \
  --checkpoint "$TMPDIR/pi05_base" \
  --checkpoint-receipt "$TMPDIR/pi05-checkpoint-receipt.json" \
  --openpi-source "$TMPDIR/openpi_source" \
  --npu-model-source "$TMPDIR/npu_model_source" \
  --scale-ablation \
  --out "$TMPDIR/pi05-real-weight-quant.json"
```

`--scale-ablation` shifts the activation and weight E8M0 exponents independently
by −2, −1, 0, +1, and +2. It records saturation candidates, nonzero values
flushed to zero, and output error after pinned RTL FP8 pack/unpack with ideal
float arithmetic. The action activation is synthetic, so this is format
sensitivity rather than calibration.

[`pi05_public_observation.json`](pi05_public_observation.json) pins row zero of
OpenPI's public ALOHA dataset at revision `e82d8b4`, including the three
camera hashes, 14-state vector, and official `trossen` normalization asset.
[`fetch_pi05_observation.py`](fetch_pi05_observation.py) verifies the dataset
revision and downloads the pinned bytes. Dataset-server image URLs have expiring
signatures; the manifest stores stable cache paths and content hashes.

```sh
"$TMPDIR/pi05-venv/bin/python" \
  examples/atlas/whole-model/fetch_pi05_observation.py \
  --destination "$TMPDIR/pi05-public-observation" \
  --receipt "$TMPDIR/pi05-public-observation-receipt.json"
```

[`probe_pi05_vision_patch.py`](probe_pi05_vision_patch.py) combines the public
`cam_high` image with real patch-embedding weights. It applies the pinned
OpenPI resize/pad and image normalization, then measures BF16 input rounding
and E4M3/E8M0 format error for the observed `14×14` stride-14 convolution.
This one image does not establish a representative calibration range, and the
format-only convolution does not simulate the complete Atlas convolution
datapath.

```sh
"$TMPDIR/pi05-venv/bin/python" \
  examples/atlas/whole-model/probe_pi05_vision_patch.py \
  --checkpoint "$TMPDIR/pi05_base" \
  --checkpoint-receipt "$TMPDIR/pi05-checkpoint-receipt.json" \
  --observation "$TMPDIR/pi05-public-observation" \
  --observation-receipt "$TMPDIR/pi05-public-observation-receipt.json" \
  --openpi-source "$TMPDIR/openpi_source" \
  --npu-model-source "$TMPDIR/npu_model_source" \
  --scale-ablation \
  --out "$TMPDIR/pi05-vision-patch-quant.json"
```

The vision scale sweep uses one public camera image and real pi0.5 patch
weights. Its output comparison uses ideal float convolution after unpacking;
the source patch convolution is not compiled by Atlas yet.

## Full frontend and semantic source probes

[`probe_full_frontend.py`](probe_full_frontend.py) reuses the pinned Meta
exports above, runs model2MLIR's normal export decomposition preparation, and
attempts full-graph FX-to-Linalg lowering. It emits a diagnostic MLIR file and
JSON report, or an explicit refusal. Gemma prefill and decode currently have
zero opaque calls; pi0.5 has one floating `aten.cumsum` call whose decomposition
requires CPU value and device evidence that a Meta export cannot supply. These
are source-float, random-init graphs without real parameter bytes.

```sh
PYTHONPATH="../model2mlir:src" "$TMPDIR/export-venv/bin/python" \
  examples/atlas/whole-model/probe_full_frontend.py --model gemma-prefill \
  --model2mlir ../model2mlir --out "$TMPDIR/gemma-prefill-frontend.json"
PYTHONPATH="../model2mlir:src" "$TMPDIR/export-venv/bin/python" \
  examples/atlas/whole-model/probe_full_frontend.py --model gemma-decode \
  --model2mlir ../model2mlir --out "$TMPDIR/gemma-decode-frontend.json"
PYTHONPATH="../model2mlir:src:$TMPDIR/openpi_source/src" \
  "$TMPDIR/pi05-venv/bin/python" examples/atlas/whole-model/probe_full_frontend.py \
  --model pi05 --model2mlir ../model2mlir \
  --openpi-source "$TMPDIR/openpi_source" --out "$TMPDIR/pi05-frontend.json"
```

[`probe_semantic_admission.py`](probe_semantic_admission.py) tries each emitted
`*.mlir` through Merlin's semantic source translator and records the first
precise refusal with its MLIR hash. This is a source-admission check, not an
application or device compile. The application path still requires a staged
capture with real weights, a precision policy, and a memory budget.

[`probe_atlas_application.py`](probe_atlas_application.py) then attempts the
full Gemma application compiler using a v20 diagnostic policy. Its zero FP8
scale exponents and placeholder math archive digest are deliberately
uncalibrated; the generated report records these limits. Give it a snapshot
from the GEMM sweep and a fresh artifact and report path:

```sh
ATLAS_OOT_BIN_DIR="$TMPDIR/atlas-build/bin" PYTHONPATH="src:../atlas-mlir/python" \
  "$TMPDIR/venv/bin/python" examples/atlas/whole-model/probe_atlas_application.py \
  --linalg "$TMPDIR/gemma-prefill-frontend.mlir" \
  --snapshot "$TMPDIR/atlas-shape-sweep/snapshot" --atlas-source ../atlas-mlir \
  --artifact "$TMPDIR/gemma-prefill-application-attempt" \
  --out "$TMPDIR/gemma-prefill-application-status.json"
```

The probe calls the same source preparation and application compiler used by
the native path. A refusal identifies the next target route to implement. An
emitted artifact would still require real weights, calibrated scales, and
numerical checks before it could represent the named model.

Run the same probe on the Gemma decode and pi0.5 MLIR files with fresh output
paths. [`readiness_checkpoint.py`](readiness_checkpoint.py) combines those
application reports with the observed graphs, frontend and semantic reports,
the GEMM and attention/convolution sweeps, and individual pinned `npu_model`
profiles. Pass a JSON object through `--inputs` whose keys are `demand`,
`gemm_sweep`, `attention_sweep`, each of `gemma_prefill`, `gemma_decode`, and
`pi05` suffixed by `_observed`, `_frontend`, `_semantic`, and `_application`,
plus `npu_profiles` as a list of JSON report paths. All paths may be absolute.
The input map also requires `pi05_checkpoint_receipt`, `pi05_weight_probe`,
`pi05_observation_receipt`, and `pi05_vision_probe` for the verified real-weight
and public-input evidence.
The checkpoint verifies the source contract, paired MLIR hashes, and simulator
revision before writing JSON and Markdown to fresh `--out` paths. The report
keeps diagnostic compilation, individual model cycles, and full application
status distinct. It does not infer calibration or model execution from the
synthetic diagnostic probes.

[`sweep_shapes.py`](sweep_shapes.py) compiles every distinct GEMM geometry in
that report through Merlin's native Atlas binding. It also compiles two
independent tile-boundary cases. Set `MLIR_DIR` to the selected LLVM/MLIR 23
installation and run from the Merlin worktree:

```sh
export TMPDIR="$(cd .. && pwd)/.tmp"
cmake -S ../atlas-mlir -B "$TMPDIR/atlas-build" -G Ninja \
  -DMLIR_DIR="$MLIR_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$TMPDIR/atlas-build" --parallel 2 --target atlas-opt atlas-emit
PYTHONPATH="$PWD/src:$PWD/../atlas-mlir/python" python \
  examples/atlas/whole-model/sweep_shapes.py \
  --demand "$TMPDIR/atlas-shape-demand/shape-demand.json" \
  --atlas-source ../atlas-mlir --atlas-bin "$TMPDIR/atlas-build/bin" \
  --out "$TMPDIR/atlas-shape-sweep"
```

The sweep builds a source-bound Merlin native snapshot and writes `sweep.json`,
`sweep.md`, and each emitted case artifact. Case paths use portable `@sweep/`
references rooted at the output directory; their binary hashes remain in the
report. Compile time is per distinct shape,
not multiplied by its model occurrence count. Per-launch device footprint and
full logical source tensor extent are separate fields. A successful diagnostic
compile includes the Atlas machine-stream check, but carries
`numeric_status: not_run` and no model cycles until an individual kernel is
executed on the pinned simulator. The current sweep covers GEMM only; full
attention, vision convolution, norm and fusion remain separate compiler work.

For observed attention geometry and the pi0.5 patch convolution, use the three
FX export reports and the snapshot from the GEMM sweep:

```sh
PYTHONPATH="$PWD/src:$PWD/../atlas-mlir/python" python \
  examples/atlas/whole-model/sweep_attention_conv.py \
  --gemma-prefill "$TMPDIR/gemma-prefill-observed.json" \
  --gemma-decode "$TMPDIR/gemma-decode-observed.json" \
  --pi05 "$TMPDIR/pi05-observed.json" \
  --snapshot "$TMPDIR/atlas-shape-sweep/snapshot" \
  --atlas-source ../atlas-mlir --atlas-bin "$TMPDIR/atlas-build/bin" \
  --out "$TMPDIR/atlas-attention-conv-sweep"
```

This compiles independent FP8 matrix bodies for QK and probability–value
geometry and selected unmasked BF16 row-softmax bodies. The attention score
scaling, masks, Gemma softcap, and required BF16-to-FP8 conversion are outside
these diagnostic requests. The convolution probe submits the observed
float32 image, weight, bias, stride, valid padding, and output geometry; any
refusal is recorded with its compiler status and reason. `sweep.json` separates
these body results from a full attention or vision-layer result.

Whole-model inspection and accelerator deployment are different operations.
Start with an existing [model2MLIR capture](../../../docs/guides/model2mlir.md)
and its real weights/manifest, then follow the shared
[lowering and tensor-inspection guide](../../../docs/guides/model_lowering.md).
`merlin lower` consumes that capture and writes invocation-owned IR stages and
audit records beneath a fresh configured output destination. It invokes native
lowering tools; it does not by itself run or certify an accelerator compiler.

The [accelerator workflow](../../../docs/guides/whole_model_on_accelerator.md)
has separate provider, toolchain, model and execution prerequisites. Select the
exact [target descriptor](../target/descriptor.yaml) and independently qualified
compiler/support inputs; do not substitute another target's historical result.
A Phase 1 capsule certificate is not whole-model numerical or timing evidence.

Keep captures, weights, binary tensor payloads, lowered programs and execution
receipts outside examples. Preserve capture hashes and link each new result to
the exact compiler and target evidence. Compact IR views are inspection artifacts,
not executable replacements. No independently qualified Atlas whole-model
deployment is supplied here.

To inspect the actual generated Atlas package on a held-out capture, install
the experiments package and use its deterministic evaluator:

```sh
python -m merlin_experiments.model_qualification \
  --bundle /absolute/held-out-capture \
  --package /absolute/generated-atlas-compiler \
  --target atlas \
  --evidence-bundle /absolute/saved-phase0-evidence \
  --lower-native \
  --out /configured/out/artifacts/model-qualification/atlas-inspection-001
```

The fresh, read-only output binds exact compiler, capture, weights, session and
target-evidence bytes. Check actual emitted IR and command-buffer contents, not
just a zero exit code: a pass-through graph, empty buffer or explicit decline
does not establish target lowering. `status: completed` only means the diagnostic
observation completed. It never grants a compiler or whole-model certificate.

`--lower-native` audits every complete declared program through the shared LLVM IR
route and binds its weight sidecars. `full_native_lowering_verified` is independent
of Atlas offload or numerical execution: read the OOT compiler decisions separately.
The generated `README.md` links each program's lowering index. Preserve all stages
of TinyLlama prefill/decode and SmolVLA prefix/denoising/action decode; a single
diagnostic stage cannot stand in for the whole workflow.

See the [evaluation walkthrough](../../gemmini/whole-model/README.md#evaluate-a-generated-compiler-without-tuning-on-validation-models)
for receipt fields, resource limits, optional single-forward `--execute`, host
fallbacks and the current multi-program execution limitation. Full TinyLlama,
SmolVLA and ResNet-50 are held-out validation workloads, never capsule derivation
or tuning inputs. Partial checkpoints, synthetic data and one denoising stage
remain explicitly diagnostic. The evaluator uses the selected OOT compiler and
saved facts; it does not download a model or silently select a reference backend.

The [unchanged quantized FX route](unchanged_fx/README.md) preserves original TinyLlama parameter bytes through regional compilation, execution, and cache phases.

Follow the [layer-0 and whole-model run guide](unchanged_fx/README.md#live-capture-and-the-standard-application-compiler) for source regeneration, adapter setup, phase-specific compiler flags, and test entry points.

## Pinned SmolVLA quantized action measurement

[`smolvla_quantized_full_seed0_workload.json`](smolvla_quantized_full_seed0_workload.json)
is derived from the full pretrained model2MLIR three-stage session captured
with the Atlas TorchAO E8M0/FP8 policy. It declares one prefix, ten flow
steps, and one action decode, all timed. The synthetic input and
`source_paper_ready: false` status are preserved. The `complete` phase names
are required coverage slots, not claims that a complete stage fits or has run
on Atlas. One attention head, expert MLP, or gate projection may be compared
as a diagnostic but cannot fill those slots. Diagnostic manifests use
`workload_scope: "diagnostic"` and never emit `full_chunk_*` totals, even
when every diagnostic phase passes.

The policy ID is
`d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6`.
Its source plan, numerical receipt, and M50×N128×K720 gate fixture are in the
sibling model2MLIR task's `workloads/smolvla/fixtures/full_session_seed0`.
The three-stage source capture is 705 MiB of packed weights per neural stage,
and its source prefix KV cache is 4,628,480 bytes. The physical no-DRAM board
must therefore use compiler-generated streamed phases with explicit state
and transfer accounting. The [measurement contract](MEASUREMENT_CONTRACT.md)
keeps those board receipts separate from DDR3 FireSim timing and refuses
whole-chunk totals until every declared phase has qualified receipts.

## Native application work census

`profile_application_work.py` binds dense source contractions to the
compiler-selected output buffers and verifies their machine program hashes
and MXU unit fields. It handles batch broadcasting and RHS orientation,
excludes dead source nodes, and leaves mixed-unit or hidden fused work
unassigned rather than inventing a split. Source op ordinals must not be
used as region IDs: constant folding and fusion change that correspondence.

```sh
python examples/atlas/whole-model/profile_application_work.py \
  --application "$APPLICATION_DIR" --stage flow_denoise --invocation 0 \
  --out "$TMPDIR/flow0-static-work.json"
```

This is static accounting, not an execution receipt. `execution_qualified`
is false and runtime cycles/utilization stay null. The per-operation shape
census is not a universal VPU lane count: dtype conversion, reductions,
masking and compiler decomposition need the operation-class rules in
[`UTILIZATION_METHOD.md`](UTILIZATION_METHOD.md). Only measured execution
can fill the stage/invocation coverage slots above.
