# Compiler-task flow build interpreter (read-only use) with this task's Merlin/Atlas-MLIR trees.
T=/scratch/agustin/merlin/tasks/atlas-unit-utilization-20261111
C=/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111
export TMPDIR=$T/.tmp
export FPY=/scratch/agustin/merlin/tasks/smolvla-pretrained-capture/.tmp/venv/bin/python
export PYTHONPATH=$C/.tmp/native-py312:$T/merlin/src:$T/atlas-mlir/python:$T/atlas-mlir:$T/merlin
export ATLAS_OOT_BIN_DIR=$C/.tmp/atlas-tools-13b501c ATLAS_NATIVE_PIPELINE=optimized ATLAS_OOT_TOOL_TIMEOUT_SECONDS=120
export MERLIN_RUNTIME_DIR=$T/merlin/runtime PYTHONDONTWRITEBYTECODE=1
