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

## Measured results

These are complete source-shape runs on one persistent `npu_model.Core` per
projection. Both samples passed the independent
[receipt verifier](verify_complete_projection_receipt.py), including every
launch, the whole output, adjacent DRAM, and exact fixture bytes. The second
sample follows the first on the same Core and is the warm device figure in the
rate columns.

| Projection | M lane fill | Launches/sample | Device cycles: first / warm | DMA load + store bytes/sample | Useful FLOPs/cycle (warm) | Useful MXU0 peak fraction (warm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Gemma decode gate](evidence/gemma-decode-complete-v4.json) `(1,9216,2304)` | 1/32 = 3.125% | 144 | 37,046,619 / **37,046,592** | 42,467,328 + 589,824 | 1.1463 | 0.0560% |
| [π₀.₅ expert gate](evidence/pi05-expert-complete-v4.json) `(50,4096,1024)` | 50/64 = 78.125% | 26 | 15,076,907 / **15,076,880** | 17,039,360 + 532,480 | 27.8194 | 1.3584% |

| Projection | Actual DMA bytes/model cycle (warm) | Resource-bound cycles / measured cycles (warm) | Cold validation, decode, and Core setup wall time | Complete-run driver wall time: first / warm |
| --- | ---: | ---: | ---: | ---: |
| Gemma decode gate | 1.1622 | 29,148,768 / 37,046,592 = 78.68% | 0.167 s | 1,886 / 1,703 s |
| π₀.₅ expert gate | 1.1655 | 11,896,430 / 15,076,880 = 78.91% | 0.142 s | 791 / 774 s |

The first and warm complete-shape samples differ by 27 cycles for each
projection, a relative spread below `2e-6`. Every panel's largest
schedule-independent resource charge is DRAM in the pinned model. The warm
π₀.₅ projection processes 9.88× as many useful FLOPs as Gemma decode in
2.46× fewer modeled cycles, yielding 24.27× useful FLOPs/cycle. Its observed
useful work per actual DMA byte is 23.87 versus Gemma's 0.986 FLOPs/byte.
Gemma's load bytes split evenly between activation and weight at 21,233,664
each; π₀.₅'s split evenly at 8,519,680 each. These are observed DMA requests,
including repeated tile loads, rather than logical source tensor bytes.
Gemma's one active M row and π₀.₅'s 50 rows show a sharp fill difference;
these measurements do not isolate an individual cause of the timing gap.

The driver wall times include input packing, DRAM staging, model execution,
and bytewise verification. They are experiment runtimes, not chip latency.
The model-cycle figures exclude host ISA dispatch and checkpoint data paths.
The resource-bound percentage uses the measured model cycles as its explicit
denominator; it is a roofline lower-bound fraction, not measured MXU or DRAM
occupancy. RTL and board latency remain unverified.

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
