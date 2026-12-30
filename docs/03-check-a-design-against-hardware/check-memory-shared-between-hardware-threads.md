# Check memory shared between hardware threads

A barrier can release every participant while the consumer still reads old
data. Check three events separately. Did every participant arrive? Did the
producer's bytes reach the shared backing? Can the consumer reuse an older
private copy?

```text
writer    post store ── release ── arrive ─┐
                       ↑                  ├── unlock
backing             published             │       │
reader    optional warm read ───── arrive ─┘       └── acquire ── read
```

## Inspect the generated cases

```sh
merlin design system examples/designs/vortex/spec --qualify > "$OUT/visibility.json"
python - "$OUT/visibility.json" <<'PY'
import json, sys
profile = json.load(open(sys.argv[1]))["systems"]["vortex"]["qualification"]
core = profile["components"]["core/simt"]
for variant in core["warp_visibility"]["global"]["variants"]:
    print(variant["release"], variant["acquire"], variant["fresh"])
PY
```

The generator pairs an ordinary **load and store** of equal width and byte
order. It exercises one active lane with a cold or warm reader, and a
prompt or delayed external write. The report gives the words and each
predicted value. Its scope is `hypothetical_private_views`. An absent
release or acquire leaves a partial report. A missing peer, address map,
or hardware ordering guarantee still needs separate evidence. The same
data appears in `warp_visibility.json` during support generation.

A private view retains only observed bytes and forwards local writes.
Publication can reorder disjoint stores. An overlapping younger write
must wait. Completion of a release requires the earlier stores in its
scope to have reached the backing. An acquire drops clean copies.
Unmodeled evictions, speculative access and coherence can change these
outcomes. Ordinary completed-memory replay remains available without
private views.

## Compare with pinned logic

```sh
export MERLIN_TEST_VORTEX_MEMORY="$repos/vortex"
export MERLIN_TEST_MAILBOX_SIMT="$repos/radiance"
python -m pytest -q -rs tests/integration/contracts/{test_cache_visibility,test_sync_hardware}.py
```

Use the [Vortex source revision](../../examples/designs/vortex/provenance/sources.json)
and the [Radiance build environment](check-commands-against-a-system.md#row-guards-on-isolated-rtl).

The [two-cache probe](../../tests/integration/contracts/test_cache_visibility.py)
compares all 256 canonical RV32 fence masks with the SimX and **RTL**
decoder fragments. They select 28 releases, 16 acquires, 196 combined
operations and 16 I/O-only cases. These are implementation effects for
this revision. Other RISC-V cores can implement different behavior.

| Writer before arrival | Reader after unlock | Fresh reads in four conditions |
|---|---|---:|
| None | None | 1 |
| Release | None | 2 |
| None | Acquire | 2 |
| Release | Acquire | 4 |

The table held for both the generated pair and explicit `fence rw,w` /
`fence r,rw`. Two full-fence controls also passed with a warm reader and
900 cycles of writer backpressure. The probe drives LSU requests and
decoded barrier fields on two single-core sockets. Each uses a private L1.
The backing is one synthetic word. This configuration does not change
the design's single-core profile or measure kernel latency.

The [synchronizer and cache tests](../../tests/integration/contracts/test_sync_hardware.py)
check separate parts of the Radiance path. The 16 physical counters
released on the final arrival for all 16 participant counts over two
phases. Of 4,352 arrivals, 2,176 use task slots 0–7 exposed by the
selected encoding. The others exercise the hardware counter interface.
Two coalesced data requests covered warp masks `0x03` and `0x1c`.
Accepting a request during a sweep cannot give it credit for that sweep.

In 30 trials the isolated Muon L0 data-cache controller visited 2,880
metadata entries, invalidated 1,062 valid lines and waited for 486 dirty
write acknowledgements. The wrapper supplies metadata, readiness and
responses. The sweep uses Rocket's coherence transitions. It tests the
64-set, one-way hardware configuration with four release IDs. The
Cyclotron memory replacement acknowledges after one cycle and supplies
no evidence about these transitions. The [mailbox check](check-commands-against-a-system.md)
requires explicit drain, writeback and acquisition observations.
Its synthetic frames do not certify an end-to-end hardware transfer.

Next: [Check loads into memory in use](check-loads-into-memory-in-use.md)
