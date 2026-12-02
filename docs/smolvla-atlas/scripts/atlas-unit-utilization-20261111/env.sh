T=/scratch/agustin/merlin/tasks/atlas-unit-utilization-20261111
export TMPDIR=$T/.tmp
export PY=/scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/model-venv/bin/python
export PYTHONPATH=/scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/npu-model:$T/atlas-mlir/python:$T/atlas-mlir:$T/merlin/src
export ATLAS_OOT_BIN_DIR=$T/.tmp/atlas-build/bin
export BIN=$T/.tmp/atlas-build/bin
export ATLAS_NPU_MODEL_ROOT=/scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/npu-model
export PYTHONPATH=$PYTHONPATH:$T/merlin
export T
