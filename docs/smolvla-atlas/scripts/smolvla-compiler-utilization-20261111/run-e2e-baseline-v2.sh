#!/bin/bash
cd /scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111
until [ -s .tmp/compile-prefix-v12-status.json ]; do sleep 300; done
grep -q "\"status\": \"emitted\"" .tmp/compile-prefix-v12-status.json || { echo prefix-v12-not-emitted; exit 1; }
# Step-5 e2e baseline v2: prefix v12 -> flow v14 x10 -> decode v1, npu_model functional.
cd /scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp PYTHONPATH=/scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/npu-model:/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-atlas-4072ebe:/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-atlas-4072ebe/python:/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-atlas-4072ebe/adapter:/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/merlin/src
exec /scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/model-venv/bin/python .tmp/execute_e2e.py \
  --prefix .tmp/compile-prefix-v12 --flow .tmp/compile-flow-v14 --decode .tmp/compile-decode-v1 \
  --prefix-inputs .tmp/worker-prefix-native-v5/inputs.npz \
  --prefix-specializations .tmp/prefix-mask-specialization-v5d-image_mask.json .tmp/prefix-mask-specialization-v5d-lang_masks.json \
  --flow-specializations .tmp/flow-prefix-mask-specialization-bf16-v2.json \
  --flow-inputs .tmp/worker-flow-attention-bias-split-bf16-v2/inputs.npz --golden /scratch/agustin/merlin/tasks/smolvla-pretrained-capture/.tmp/pretrained-session/stages/flow_denoise/session_goldens.npz \
  --runner .tmp/execute_native_application_v3.py --flow-session .tmp/execute_flow_session_v2.py \
  --output .tmp/e2e-baseline-v2 \
  --runner-args --model-root /scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/npu-model --atlas-root /scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-atlas-4072ebe --backend functional --max-instructions 2000000000
