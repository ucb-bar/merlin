# Probes and stubs of the contract tests

The folders `*_reference/` hold small test drivers, testbenches, build scripts and stub headers. They are written for the tests in this folder.

Several files carry the name of an upstream header or type, for example `packet_reference/hls_stream.h`, `tile_reference/processor.h` or the structs in `lane_reference/warp.rs`. They imitate that interface by name only, so that upstream code compiles against them, and implement just what the probe calls.

Upstream code itself is not stored here. A test brings it in at run time from your own checkout:

- A variable names the checkout, for example `MERLIN_TEST_VTA_SRC`, `MERLIN_TEST_VORTEX_SRC`, `MERLIN_TEST_CYCLOTRON_SRC`, `MERLIN_TEST_KODIAK_SRC`, `MERLIN_TEST_MAILBOX_MATRIX` or `MERLIN_EXT_MX_GEMMINI`. Without it the test skips and names the variable.
- The test compares each file it uses with the SHA-256 pinned in `examples/designs/<design>/provenance/sources.json`.
- A template (`*.in`, lines `// include <file> <first>-<last>`) or a build script copies the pinned line ranges into a scratch directory, or the compiler reads the checkout's headers through an include path.

[External references of the bundled designs](../../../docs/03-check-a-design-against-hardware/external-references-of-the-bundled-designs.md) lists the variables and what each comparison covers. [`conversion_reference/`](conversion_reference/README.md) has its own page.
