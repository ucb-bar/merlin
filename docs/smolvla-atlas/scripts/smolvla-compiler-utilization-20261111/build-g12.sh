#!/bin/bash
# Prefix v12: frozen Merlin b31fc8e22 (+ root softmax clamped tail 4e3c4a3ca), frozen Atlas 4072ebe (+ 6164cfc/51b5fb0, e2bfdc8, 91f144c), snapshot v34.
# tools .tmp/atlas-tools-4072ebe (C++ identical to 85ed7cb).
# usage: build-v14.sh <out-name> <stage> [extra native-compile args...]
cd /scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111
OUT=$1; STAGE=$2; shift 2
MERLIN_RUNTIME_DIR=/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-merlin-b31fc8e22/merlin/runtime ATLAS_NATIVE_PIPELINE=optimized ATLAS_OOT_BIN_DIR=/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/atlas-tools-4072ebe ATLAS_OOT_TOOL_TIMEOUT_SECONDS=120 \
MERLIN_CONSTANT_MATH_HELPER=/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/native-math-build-flow/constant_math-3bd1c034e95ecaf408d4746338c7fdae5c50f008c3477ca26743ad8f79f35a02.so \
PYTHONDONTWRITEBYTECODE=1 TMPDIR=/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp PYTHONPATH=/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/native-py312:/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-merlin-b31fc8e22/src:/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-atlas-4072ebe/python:/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-atlas-4072ebe/adapter \
exec timeout 28800 /scratch/agustin/merlin/tasks/smolvla-pretrained-capture/.tmp/venv/bin/python -m merlin.targetgen.cli native-compile \
  --engine merlin_native --support atlas --snapshot .tmp/native-snapshot-flow-v34 --compile-inputs $STAGE \
  --application --already-quantized --application-parameters external-reachable --application-memory-bytes 1610612736 \
  --materialization-cache --region-materialization-cache --io-memory-bytes 67108864 --abi auto --target-source /scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-atlas-4072ebe \
  --mode diagnostic "$@" --out .tmp/$OUT --status-file .tmp/$OUT-status.json > .tmp/$OUT.log 2>&1
