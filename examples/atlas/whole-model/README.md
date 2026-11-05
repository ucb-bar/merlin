# Atlas: whole-model entrypoints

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
`ee28618`, openpi `215abfb`, and Transformers 4.53.2. Gemma uses the loader's
128-token prefill and 32-step static-cache decode defaults; π₀.₅ uses three
224-pixel images, 200 language tokens, 50 action tokens, and 10 expert steps.
Each row carries call count, phase, source dtype, shape geometry, known FLOPs,
logical source bytes, and a pinned kernel-library coverage status. Unsupported
head dimensions and RMSNorm widths are named explicitly. Unknown work stays
`null`. The report is a **source-derived structural plan**, with no claim of
checkpoint weights, `torch.export` coverage, Atlas compilation, or device cycles.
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
executed on the pinned simulator. The current sweep covers GEMM only; the
attention, vision convolution, norm and fusion rows still need compiler probes.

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
