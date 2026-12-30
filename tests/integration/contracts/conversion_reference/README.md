# Isolated conversion checks

The command observer consumes accepted handshakes from SpadRequant and
MxRequantizer. The wrapper uses the exclusive path in Controller.scala
(lines 293–306 and 1491–1524). The testbench models scratchpad banks,
read latencies, backpressure, and an outstanding scale acknowledgment.
It checks the code bytes, scale byte enables, scale payloads on both ports,
and release of busy. The Spike check links the pinned arithmetic header
and provides its own block iteration. See test_native_extensions.py for
execution through the command dispatcher.

To regenerate the modules, point CHIPYARD_CLASSPATH at the Chipyard 1.14
classpath with its Scala runtime, SCALA_COMPILER at the 2.13.16 compiler
jar, CHISEL_PLUGIN at the 6.7.0 compiler plugin jar, and MERLIN_FIRTOOL at
firtool 1.75.0. Set JAVA for a nonstandard Java installation. Use a clean
MX checkout with the mxgen and software submodules pinned as recorded in
examples/designs/mx_gemmini/provenance/sources.json.

```sh
export MERLIN_TEST_REQUANT_RTL=$(mktemp -d "$TMPDIR/convert.XXXXXXXX")
export MERLIN_TEST_MX_MODEL="$MX/software"
bash tests/integration/contracts/conversion_reference/emit.sh "$MX" "$MERLIN_TEST_REQUANT_RTL"
pytest -q tests/integration/contracts/test_native_conversion.py
```

The tests check source digests before running. The BF16 sweep uses three
partitions of all 65,536 words and a pair of alternating E3M2 books.
Other books and partitions can behave differently. The controller test
uses disjoint addresses, one mesh size, no competing producers, and a
synthetic memory service. It cannot establish platform coherence, legal
aliasing, full-chip performance or contention with the accumulator.
