# Check loads into memory in use

A **transfer** can fetch the next tensor before the last reader has finished.
The checker therefore distinguishes three observations. A destination
claim reserves a bank, the final write makes the data available and a
reader release permits reuse. A configuration that selects a different
bank need not release the previous one.

```text
host rows    base + r × pitch + c
local bytes  destination + r × width + c      0 ≤ c < width
```

[PlaneTransfer](../../src/merlin/contracts/isa/plane_transfer.py) evaluates
these addresses for the command checker, the system gateway and CCA.
For example, two 16-byte rows at pitch 8 read 24 distinct host bytes
but write 32 contiguous local bytes. A resident input skips its transfer
and still claims the selected bank. The replay API takes a claim through
`begin_plane`, a completed transfer through `complete_plane` and an
observed reader release through `release_plane`. Without evidence of
release it declines to certify a second producer.

## Reproduce the observations

Use the [Chisel build environment](check-commands-against-a-system.md) and point each
variable at a repository containing its pinned revision. Both variables
are required to run both halves of the test.

```sh
MERLIN_TEST_MAILBOX_MATRIX="$CLUSTER_MATRIX_REPO" \
MERLIN_EXT_MX_GEMMINI="$STANDALONE_MATRIX_REPO" \
pytest -q -rs tests/integration/contracts/test_plane_loader.py tests/unit/contracts/test_ordered_probes.py
```

The [probe](../../tests/integration/contracts/plane_reference/PlaneProbe.scala.in)
uses the two controllers and their configuration readiness logic. It
supplies a 16-byte link with a 32-byte request limit, returns address
markers with reordered responses and varies backpressure. Mesh use,
selection, and other eligibility inputs are driven by the harness.
The archived FP8 and FP4 packet shapes use synthetic host addresses.

| Check per revision | Observation |
| --- | --- |
| 8 FP8 and 16 FP4 requests | All 8,192 bytes in each case matched in order, including destination offsets. |
| 12 combinations of width and pitch | All 1,584 bytes matched, including overlapping rows and nonzero starting lanes. |
| 40 configuration times | The first accepted configuration followed the final weight write. |
| A second producer for the resident activation bank | Neither revision wrote while the original bank stayed selected and held. |

The cluster revision `266c593` stalls the next request until deselection.
The standalone revision `6ef699b` can prefetch but must wait for the held
bank to drain. Its supplied same-bank demand signal can also trigger
release after drain. Requiring a fresh fetch after every release would
reject a valid execution on the second revision.

A zero-length request illustrates why idle cannot substitute for completion.
In 25 follow-up samples neither controller transferred data. Both were idle
at the end. Only the standalone revision reported the selected half done.
Merlin rejects zero length. These checks cover the isolated loaders and
supplied reader events. They do not establish whole-system completion.

Next: [Check memory ranges of a sequencer](check-memory-ranges-of-a-sequencer.md)
