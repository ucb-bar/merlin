#!/bin/bash
# After the baseline: optimized chain prefix-opt-v1 -> opt-v2 preamble -> opt-v3 step x10 -> decode-opt-v1.
cd /scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111
while pgrep -f "[r]un-e2e-baseline-v1.sh" >/dev/null || pgrep -f "[c]ompile-prefix-opt-v1 " >/dev/null || [ ! -s .tmp/compile-prefix-opt-v1-status.json ]; do sleep 300; done
grep -q '"status": "emitted"' .tmp/compile-prefix-opt-v1-status.json || { echo "prefix-opt-v1 not emitted"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp PYTHONPATH=/scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/npu-model:/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-atlas-f1e45f7:/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-atlas-f1e45f7/python:/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-atlas-f1e45f7/adapter:/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/merlin/src
exec /scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/model-venv/bin/python .tmp/execute_e2e.py \
  --prefix .tmp/compile-prefix-opt-v1 --flow .tmp/compile-flow-opt-v3-step --flow-preamble .tmp/compile-flow-opt-v2-preamble \
  --decode .tmp/compile-decode-opt-v1 --prefix-inputs .tmp/worker-prefix-native-v5/inputs.npz \
  --prefix-specializations .tmp/prefix-mask-specialization-v5d-image_mask.json .tmp/prefix-mask-specialization-v5d-lang_masks.json \
  --flow-specializations .tmp/flow-prefix-mask-specialization-bf16-v2.json \
  --flow-inputs .tmp/worker-flow-attention-bias-split-bf16-v2/inputs.npz --golden /scratch/agustin/merlin/tasks/smolvla-pretrained-capture/.tmp/pretrained-session/stages/flow_denoise/session_goldens.npz \
  --runner .tmp/execute_native_application_v3.py --flow-session .tmp/execute_flow_session_v2.py \
  --output .tmp/e2e-opt-v1 \
  --runner-args --model-root /scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/npu-model --atlas-root /scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-atlas-f1e45f7 --backend functional --max-instructions 2000000000
