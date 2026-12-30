#!/usr/bin/env bash
# Usage: bash emit.sh <clean pinned MX checkout> <empty output directory>
# Needs Chipyard 1.14, Scala 2.13.16, Chisel 6.7, and firtool 1.75.
set -euo pipefail
src=$(realpath "$1")
here=$(dirname "$(realpath "$0")")
mkdir -p "$2"
cd "$2"
mkdir classes
test "$(git -C "$src" rev-parse HEAD)" = 6ef699bafad985ae0bdb07ed1e527b7ad94403bc
test "$(git -C "$src/mxgen" rev-parse HEAD)" = 0fe52bc659d42352cd3893b389cae33bd44af662
for repo in "$src" "$src/mxgen"; do
    test -z "$(git -C "$repo" status --porcelain -- src/main)"
done
mapfile -t sources < <(find "$src/src/main/scala" "$src/mxgen/src/main/scala" -name '*.scala' | sort)
jvm=("${JAVA:-java}" -XX:-UsePerfData "-Djava.io.tmpdir=${TMPDIR:?}" -XX:ActiveProcessorCount=3 -Xmx3g)
"${jvm[@]}" -cp "${SCALA_COMPILER:?}:${CHIPYARD_CLASSPATH:?}" scala.tools.nsc.Main \
    -cp "$CHIPYARD_CLASSPATH" "-Xplugin:${CHISEL_PLUGIN:?}" -language:reflectiveCalls \
    -Ymacro-annotations -d classes "${sources[@]}" "$here/Emit.scala" "$here/Quant.scala"
cp="classes:$src/mxgen/src/main/resources:$CHIPYARD_CLASSPATH"
"${jvm[@]}" -cp "$cp" Emit 128
"${jvm[@]}" -cp "$cp" gemmini.EmitQ
for module in SpadRequant128 MxRequantizer; do
    "${MERLIN_FIRTOOL:-firtool}" "$module.fir" -o "$module.sv" --disable-all-randomization --strip-debug-info
    sha256sum "$module.sv"
done
