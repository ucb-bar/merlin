# Complete diagnostic projection profiles

This experiment runs the **whole source shape** of two repeated projections:
Gemma 2 2B decode gate `(1,9216,2304)` and π₀.₅ expert gate
`(50,4096,1024)`. It executes each compiled M/N panel on one persistent
`npu_model.Core` per projection. The Gemma plan has 144 panels of
`(1,64,2304)`; π₀.₅ has 26 panels of `(50,160,1024)`, with a short final
N panel. Each panel contains its complete K reduction. The runner stages
the admitted FP8 inputs, restarts only the hostStart instruction control,
preserves device and DMA backend state across launches, and checks every
output and all adjacent DRAM bytes after every launch. It assembles and checks
all source output tiles, including panel coverage and the short final panel.

The operands are deterministic **synthetic timing witnesses**: E4M3 `+1`
or `+2` in A's first and last K positions, E4M3 alternating `+1/-1` in
the corresponding W positions, and positive zero elsewhere. Effective input
scales are one; these raw bit-pattern requests have no dynamic scale operand.
The independent reference is the exact scalar dot product encoded as BF16
and packed in Atlas's pair-half output layout. These checks establish the
compiled projection's result for these admitted operands. They do not establish
model quantization accuracy, checkpoint fidelity, or full-layer semantics.

## Reproduce

From the managed `atlas-full-model-integration` task directory, after
building the two compiled cases and preparing the pinned `npu_model` source
tree and Python environment:

```sh
.tmp/npu-venv/bin/python -u \
  merlin/examples/atlas/whole-model/profile_complete_projection.py \
  --compiled .tmp/shape-sweep-postfrontend-v4/cases/case-011 \
  --out .tmp/gemma-decode-complete.json \
  --fixture-name gemma_decode_gate \
  --atlas-mlir-root atlas-mlir --merlin-root merlin \
  --model-root .tmp/npu_model_source \
  --model-git-dir .tmp/npu-model-objects.git --repetitions 2
.tmp/npu-venv/bin/python -u \
  merlin/examples/atlas/whole-model/profile_complete_projection.py \
  --compiled .tmp/shape-sweep-postfrontend-v4/cases/case-007 \
  --out .tmp/pi05-expert-complete.json \
  --fixture-name pi05_expert_gate \
  --atlas-mlir-root atlas-mlir --merlin-root merlin \
  --model-root .tmp/npu_model_source \
  --model-git-dir .tmp/npu-model-objects.git --repetitions 2
```

Use fresh `--out` names for each run. Each JSON receipt records the full
source and body geometry, every panel's cycles, actual DMA bytes by operand,
the compiled binary and execution-plan hashes, model revision and source
tree, calibrated curve digest and hardware memory parameters. The separate
fixture directory beside each JSON contains the **same binary and first
panel input bytes** and an independently calculated expected output. Validate
the complete receipts and fixture bytes with:

```sh
python merlin/examples/atlas/whole-model/verify_complete_projection_receipt.py \
  --receipt .tmp/gemma-decode-complete.json \
  --compiled .tmp/shape-sweep-postfrontend-v4/cases/case-011 \
  --fixture .tmp/gemma-decode-complete-rtl-fixture
python merlin/examples/atlas/whole-model/verify_complete_projection_receipt.py \
  --receipt .tmp/pi05-expert-complete.json \
  --compiled .tmp/shape-sweep-postfrontend-v4/cases/case-007 \
  --fixture .tmp/pi05-expert-complete-rtl-fixture
```

The verifier recomputes the full quantized output and first-panel fixture
bytes independently, checks every launch and DMA sum, and requires two
complete samples within a relative cycle spread of `1e-5`. The Atlas RTL
runner's `fixture_identity()` adds its own fixture schema validation.

The full-shape device cycles sum measured panel executions; they are not a
single-body extrapolation. Useful work is `2MNK` FLOPs. Useful MXU0 peak
fraction divides `2MNK / cycles` by 2,048 FLOPs/model cycle, the pinned
MXU0's 32×32×32 contraction per 32 cycles. DMA throughput divides actual
transferred bytes by measured model cycles. The resource-bound denominator is
the same measured model cycles; its numerator is the sum over serialized
panels of each panel's largest schedule-independent DRAM, MXU, VPU, XLU,
LSU, or S1 charge using the pinned model's roofline definitions. The receipt
records cold source validation/binary decode/Core setup wall time and per-sample execution
cycles separately. It excludes CPU dispatch, checkpoint preprocessing,
model accuracy, and RTL/board time.

The RTL fixture is prepared for the pinned standalone `AtlasCore` target
`0079c0541111197741a231c002e3843fa6f545b2`. The managed task currently
lacks that RTL checkout and a `verilator` executable; the AtlasCore fixture
runner also needs its Scala/Chisel classpaths and compiler inputs. `vcs` is
installed, but it does not satisfy that runner's Verilator interface. Until
those dependencies are supplied and the fixture is executed, RTL status is
**unverified**.
