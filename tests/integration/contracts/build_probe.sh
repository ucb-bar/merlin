#!/usr/bin/env bash
# Called in a fresh scratch directory containing the digest-checked source bodies.
set -euo pipefail
here=$(realpath "$1")
entry=$2
shift 2
mkdir classes
jvm=("${JAVA:-java}" -XX:-UsePerfData "-Djava.io.tmpdir=${TMPDIR:?}" -XX:ActiveProcessorCount=3 -Xmx2g)
"${jvm[@]}" -cp "${SCALA_COMPILER:?}:${CHIPYARD_CLASSPATH:?}" scala.tools.nsc.Main \
    -cp "$CHIPYARD_CLASSPATH" "-Xplugin:${CHISEL_PLUGIN:?}" -language:reflectiveCalls \
    -d classes ./*.scala
"${jvm[@]}" -cp "classes:$CHIPYARD_CLASSPATH" "$entry"
for module in "$@"; do
    "${MERLIN_FIRTOOL:-firtool}" "$module.fir" -o "$module.sv" --disable-all-randomization --strip-debug-info
    verilator -j 3 --cc --exe --build --assert --x-initial 0 --top-module "$module" -Wno-fatal \
        --Mdir "obj$module" "$module.sv" "$here/$module.cpp"
done
