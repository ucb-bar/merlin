#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TASK_ROOT=$(cd "$HERE/../../../.." && pwd)
PRIMARY_TASK=${PRIMARY_TASK:-/scratch/agustin/merlin/tasks/smolvla-atlas-layers}
MODEL_ROOT=${MODEL_ROOT:-/scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/npu-clean}
PYTHON_BIN=${PYTHON_BIN:-$PRIMARY_TASK/.tmp/atlas-venv/bin/python}
ATLAS_BIN=${ATLAS_BIN:-$PRIMARY_TASK/.tmp/atlas-build/bin}
ATLAS_SOURCE=${ATLAS_SOURCE:-$PRIMARY_TASK/atlas-mlir}
HEAD_CAPTURE=${HEAD_CAPTURE:-$HERE/fixtures/attention_all_v/full_head}
OUT_DIR=${OUT_DIR:-$TASK_ROOT/.tmp}
mkdir -p "$OUT_DIR"
board_package_args=()
if [[ -n "${BOARD_PACKAGE_DIR:-}" ]]; then
  board_package_args=(--board-package-dir "$BOARD_PACKAGE_DIR")
fi

PYTHONPATH="$MODEL_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" "$HERE/profile_head0_all_queries_connected.py" \
  --v-fixture "$HERE/v_projection_prefix32_fixture.npz" \
  --v-receipt "$HERE/v_projection_prefix32_source_receipt.json" \
  --q-fixture "$HERE/q_projection_prefix32_fixture.npz" \
  --q-receipt "$HERE/q_projection_prefix32_source_receipt.json" \
  --k-fixture "$HERE/k_projection_prefix32_fixture.npz" \
  --k-receipt "$HERE/k_projection_prefix32_source_receipt.json" \
  --k-next-fixture "$HERE/k_projection_prefix_next32_fixture.npz" \
  --k-next-receipt "$HERE/k_projection_prefix_next32_source_receipt.json" \
  --all-k-fixture "$HERE/fixtures/attention_all_k_remaining/source.npz" \
  --all-k-receipt "$HERE/fixtures/attention_all_k_remaining/source_receipt.json" \
  --all-k-virtual-dir "$HERE/fixtures/attention_all_k_remaining" \
  --all-v-fixture "$HERE/fixtures/attention_all_v/source.npz" \
  --all-v-receipt "$HERE/fixtures/attention_all_v/source_receipt.json" \
  --all-v-virtual-dir "$HERE/fixtures/attention_all_v" \
  --head-fixture "$HEAD_CAPTURE/full_head.npz" \
  --head-receipt "$HEAD_CAPTURE/receipt.json" \
  --q-tail-fixture "$HERE/q_projection_tail18_fixture.npz" \
  --q-tail-receipt "$HERE/q_projection_tail18_source_receipt.json" \
  --atlas-bin "$ATLAS_BIN" \
  --atlas-source "$ATLAS_SOURCE" \
  --model-root "$MODEL_ROOT" \
  --v-transpose xlu \
  "${board_package_args[@]}" \
  --target "$OUT_DIR/head0_all_queries_target.bin" \
  --out "$OUT_DIR/head0_all_queries_receipt.json"
