# Variables for undistributed test inputs

Many **integration tests** compare Merlin with something the repository cannot ship: the RTL of a design, a vendor simulator, a trained model, a recorded trace. Each of these tests reads the location of its input from a variable and skips when the variable is unset. After this page you can find the variable a skipped test wants and what to put there.

## Find what a skipped test wants

```console
$ pytest -q -rs tests/integration/contracts/test_matrix_words.py
SKIPPED [1] tests/integration/contracts/test_native_streams.py:32: set MERLIN_TEST_IRIS_DECODER to the pinned source directory
SKIPPED [1] tests/integration/contracts/test_native_streams.py:32: set MERLIN_TEST_KODIAK_DECODER to the pinned source directory
2 skipped in 0.16s
```

Each reason names the variable. Export it and run the test again; these variables are read from the environment only. Where a design pins the input, in `examples/designs/<design>/provenance/sources.json`, the test compares the digests of the files you supply and fails on a mismatch.

## Where each variable is explained

| Variables | Explained in |
| --- | --- |
| Inputs of the tests of the tools, the runtime and the bundled designs: `ATLAS_<NAME>`, `MERLIN_ATLAS_<NAME>`, `MERLIN_GEMMINI_<NAME>`, `MERLIN_MX_<NAME>`, `MERLIN_CCA_<NAME>`, `MERLIN_<DESIGN>_FIR`, `MERLIN_<DESIGN>_SOURCE_ROOT`, `MERLIN_TEST_BUNDLES` and others | [the table in the tests guide](../../tests/integration/README.md#variables) |
| `MERLIN_TEST_<DESIGN>_SRC`, `MERLIN_TEST_<DESIGN>_DECODER`, `MERLIN_TEST_AP_INCLUDE`, `MERLIN_TEST_LLD`, `MERLIN_TEST_RV32_SPIKE` | [External references of the bundled designs](../03-check-a-design-against-hardware/external-references-of-the-bundled-designs.md) |
| `MERLIN_TEST_ISSUER_SRC`, `MERLIN_TEST_MAILBOX_<NAME>`, `CHIPYARD_CLASSPATH`, `CHISEL_PLUGIN`, `SCALA_COMPILER` | [Check commands against a system](../03-check-a-design-against-hardware/check-commands-against-a-system.md) |
| `MERLIN_TEST_CONTROLLER_RTL`, `MERLIN_TEST_LOOP_BANKS` | [Check consecutive starts of a sequencer](../03-check-a-design-against-hardware/check-consecutive-starts-of-a-sequencer.md) |
| `MERLIN_TEST_KODIAK_<NAME>`, `MERLIN_TEST_TILE_BACKEND`, `MERLIN_TEST_TILE_SPIKE_<NAME>`, `MERLIN_RISCV_GCC` | [Check operands held in vector registers](../03-check-a-design-against-hardware/check-operands-held-in-vector-registers.md) |
| `MERLIN_TEST_VORTEX_MEMORY` | [Check memory shared between hardware threads](../03-check-a-design-against-hardware/check-memory-shared-between-hardware-threads.md) |
| `MERLIN_TEST_MXQ_PACKAGE`, `MERLIN_TEST_PROJECTION`, `MERLIN_TEST_QUERY_BOUNDARY`, `MERLIN_TEST_SECTION_BUNDLE` | [Check rounding when sums are split](../03-check-a-design-against-hardware/check-rounding-when-sums-are-split.md) |
| `MERLIN_TEST_READOUT`, `MERLIN_TEST_READOUT_BUNDLE` | [Check binaries against their placed programs](../03-check-a-design-against-hardware/check-binaries-against-their-placed-programs.md) |
| `MERLIN_TEST_ACTION_<NAME>`, `MERLIN_TEST_CACHE_REPLAY`, `MERLIN_TEST_ROW_RTL`, `MERLIN_TEST_WORD_<NAME>` | [Check a design with whole models](../03-check-a-design-against-hardware/check-a-design-with-whole-models.md) |
| `MERLIN_TEST_CYCLE_REPLAYS`, `MERLIN_TEST_DMA_SOURCE`, `MERLIN_TEST_PREDICTIONS`, `MERLIN_TEST_WIDEN_PANEL` | [Measure whether a schedule change pays](../09-common-compute-abstraction/measure-whether-a-schedule-change-pays.md) |
| `MERLIN_TEST_REORDER_PANEL`, `MERLIN_TEST_REORDER_RTL` | [Decide when to measure a rewrite](../09-common-compute-abstraction/decide-when-to-measure-a-rewrite.md) |

## Variables explained only here

| Variable | Set it to |
| --- | --- |
| `MERLIN_LEAN` | The `lean` executable of the pinned Lean release. Two unit tests then run its kernel on generated proofs. |
| `MERLIN_TEST_MATRIX_SPIKE`, `MERLIN_TEST_MATRIX_ROCKET` | The pinned `riscv-isa-sim` and `rocket-chip` checkouts, for the instruction words of the matrix extension. |
| `MERLIN_TEST_GEMMINI_MODEL` | The pinned source of the Gemmini functional model. |
| `MERLIN_TEST_MX_MODEL`, `MERLIN_TEST_REQUANT_RTL` | The software folder of the pinned MX-Gemmini checkout, and a folder of RTL emitted from it. The [conversion reference](../../tests/integration/contracts/conversion_reference/README.md) shows both. |
| `MERLIN_TEST_CONTROLLER_CORPUS` | A folder of `conv*.json` files with recorded input words of a controller. |
| `MERLIN_TEST_IRIS_FRAME` | The pinned checkout with archived integer tiles of the iris design. |
| `MERLIN_TEST_TILE_CAPTURE`, `MERLIN_TEST_TILE_IMAGES` | Captured tiles and the compiled images that belong to them. The test also needs `MERLIN_IMAGE_RUNNER`. |
| `MERLIN_TEST_TILE_PACKAGE` | Optional. A package folder used in place of `MERLIN_TEST_KODIAK_SRC`. |
| `MERLIN_TEST_VECTOR_SPIKE`, `MERLIN_TEST_VECTOR_SIM` | The Spike and the RTL simulator executables that the `rvv` and `saturn` designs pin by digest. |
| `MERLIN_GEMMINI_DONOR_FACTS` | A `facts.json` from an earlier extraction of the Gemmini RTL, compared with the facts under `MERLIN_CIRCT_FACTS`. |
| `MERLIN_HISTORICAL_REPLAY` | The archive of a generated replay suite, when it has moved from the place the suite recorded. |

Next: [Variables internal to the test suite](variables-internal-to-the-test-suite.md)
