# Independent checks of the bundled designs

After this page you can run the checks that compare each bundled design with something Merlin did not write.

```text
config.py + isa_encoding.py       widths, storage and wire fields
          isa.py + nums.py        state updates and arithmetic
           sw.py                  ports, resources and completion
             ├── app.py           requested workloads and observations
             └── sys.py           instances, extensions and peer connections
        generated cases and refusals
      independent reference or trace
```

Each layer is checked against the one above. Outside evidence enters at the last line: a simulator, an **RTL** fragment or a reference model.

```sh
python -m pytest -q -rs tests/integration/contracts
```

Each test compares one design with one reference, pinned in that design's `provenance/sources.json`. Use `-rs`: a skip names a missing input, and a skipped comparison is outstanding, not passed. [External references of the bundled designs](external-references-of-the-bundled-designs.md) lists the environment variables and what each reference covers.

The generated suites are a second source:

```sh
merlin design support "$SPEC" --out "$OUT/support" || echo "generation returned $?"
MERLIN_DESIGN_SPEC="$PWD/$SPEC" python -m pytest -q -rs "$OUT/support/tests/test_support.py"
```

Keep the two results apart: the generator can return nonzero for an incomplete mapping while the suite it wrote passes.

See [consecutive hardware launches](check-consecutive-starts-of-a-sequencer.md) for the difference between slot selection and stage-local storage.
See [bank occupancy and completion](check-the-timing-of-memory-loads.md) for the evidence behind a software issue conflict and a wrong-operand control.

## Connected application checks

```sh
python -m merlin.testgen.qualification.connected_capture "$BUNDLE" "$OUT/session" > "$OUT/session.json"
```

The second argument must be a directory that does not exist yet. Where the capture records a feedback edge, that phase runs a second time with the updated inputs and is compared with the interpreter.

The [session example](../../src/merlin/testgen/qualification/connected_capture.py) compiles each phase of a captured FP32 model for the local CPU, feeds every phase the real results of the one before and checks every output against the capture. Integers must match exactly. Floating outputs need cosine similarity of at least 0.9999 and relative L2 error of at most 0.001. This exercises the host frontend and the state handoffs. It says nothing about placement, latency or model quality.

## Measured compiler comparison

Use the [paired timing procedure](../09-common-compute-abstraction/measure-whether-a-schedule-change-pays.md) to replay the
frozen decisions, including the cases where the optimizer abstained.
A complete comparison needs the workloads, both compiler grades and
the timed executables from the same simulator build.

Next: [External references of the bundled designs](external-references-of-the-bundled-designs.md)
