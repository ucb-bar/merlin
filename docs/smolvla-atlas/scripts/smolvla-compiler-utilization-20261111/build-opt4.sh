#!/bin/bash
# Step-6 builds v4 (= opt3 + optimization 4836a71 address-proof memo, tools atlas-tools-6ab32fb): frozen Merlin 00777bfe9 (+ session hoisting, concat sinking), frozen Atlas f1e45f7 (+ root session_inputs 5258cff + layout session operands 10cfab9), snapshot v33, ATLAS_POINTWISE_QUANTIZE_CHAIN=1.
# tools .tmp/atlas-tools-6ab32fb (C++ identical to 85ed7cb).
# usage: build-v14.sh <out-name> <stage> [extra native-compile args...]
cd /scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111
OUT=$1; STAGE=$2; shift 2
ATLAS_POINTWISE_QUANTIZE_CHAIN=1 MERLIN_RUNTIME_DIR=/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-merlin-00777bfe9/merlin/runtime ATLAS_NATIVE_PIPELINE=optimized ATLAS_OOT_BIN_DIR=/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/atlas-tools-6ab32fb ATLAS_OOT_TOOL_TIMEOUT_SECONDS=120 \
MERLIN_CONSTANT_MATH_HELPER=/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/native-math-build-flow/constant_math-3bd1c034e95ecaf408d4746338c7fdae5c50f008c3477ca26743ad8f79f35a02.so \
PYTHONDONTWRITEBYTECODE=1 TMPDIR=/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp PYTHONPATH=/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/native-py312:/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-merlin-00777bfe9/src:/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-atlas-6ab32fb/python:/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-atlas-6ab32fb/adapter \
exec timeout 28800 /scratch/agustin/merlin/tasks/smolvla-pretrained-capture/.tmp/venv/bin/python -m merlin.targetgen.cli native-compile \
  --engine merlin_native --support atlas --snapshot .tmp/native-snapshot-flow-v33 --compile-inputs $STAGE \
  --application --already-quantized --application-parameters external-reachable --application-memory-bytes 1610612736 \
  --materialization-cache --region-materialization-cache --io-memory-bytes 67108864 --abi auto --target-source /scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/frozen-atlas-6ab32fb \
  --mode diagnostic "$@" --out .tmp/$OUT --status-file .tmp/$OUT-status.json > .tmp/$OUT.log 2>&1
