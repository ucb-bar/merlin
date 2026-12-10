#!/usr/bin/env bash
# Runs the top-end product sweep (and upstream's bottom-end MxFp8WrapSweep as a control) with mxgen's own
# mill + chiseltest build, keeping every cache on /scratch/grammy. Usage: ./run-sweep.sh [testOnly specs...]
# (default: mxgen.MxFp8TopWrapSweep mxgen.MxFp8WrapSweep)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export CONDA_ELAB=/scratch/grammy/miniforge3/envs/chipyard-elab
export JAVA_HOME=$CONDA_ELAB
export PATH=$HERE/bin:$CONDA_ELAB/bin:/scratch/grammy/miniforge3/envs/verilator/bin:$PATH   # bin/make caps chiseltest's unbounded make -j at 4
export HOME=$HERE/home
export XDG_CACHE_HOME=/scratch/grammy/.cache
export COURSIER_CACHE=/scratch/grammy/.cache/coursier
export COURSIER_ARCHIVE_CACHE=/scratch/grammy/.cache/coursier-arc
export JAVA_TOOL_OPTIONS="-Xmx4G -Xss8M -Djava.io.tmpdir=/scratch/grammy/.cache/java_tmp"
cd "$HERE/mxgen"
if [ $# -eq 0 ]; then set -- mxgen.MxFp8TopWrapSweep mxgen.MxFp8WrapSweep; fi
exec nice -n 10 ./mill --no-daemon -j 4 test.testOnly "$@"
