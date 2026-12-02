#!/usr/bin/env bash
export JAVA_HOME=/scratch/copparihollmann/tasks/u250-indexer-as3-validation/dim16-env
export PATH="$JAVA_HOME/bin:$JAVA_HOME/riscv-tools/bin:/ecad/tools/xilinx/Vivado/2023.1/bin:$PATH"
export RISCV="$JAVA_HOME/riscv-tools"
export TMPDIR=/scratch/copparihollmann/tasks/atlas-firesim-u250/.tmp
export JAVA_TOOL_OPTIONS="-Xmx32G -Xss8M -Djava.io.tmpdir=$TMPDIR"
export FIRESIM_ENV_SOURCED=1
