# Check handoffs across control flow

After this page you can test whether a scheduled program completes every handoff a system declares, on each path through its branches and loops.

A [system](../01-describe-a-design/describe-a-system.md) can declare the steps of a handoff between two of its units. The bundled Radiance system has two, in [`sys.py`](../../examples/designs/radiance/spec/sys.py):

```python
        handoffs=(
            Handoff("matrix", "simt", ("readout_to_smem", "wait", "smem_fence", "barrier", "launch")),
            Handoff("simt", "matrix", ("launch", "barrier", "smem_fence", "use")),
        ),
```

The matrix unit writes a result to shared memory, the host waits, a fence makes the bytes visible and a barrier gathers the threads before they launch. The way back mirrors it.

## Check a program

Give the checker scheduled MLIR that carries the name and digest of the profile it was scheduled for. `$SCHEDULED` stands for your file:

```sh
$ merlin design system examples/designs/radiance/spec --handoff-mlir "$SCHEDULED" --out "$OUT/handoffs.json"
$ jq -c '.handoffs | {sites, checked_sequences, buffer_identity_verified, device_executed}' "$OUT/handoffs.json"
{"sites":[{"cores":2,"function":"exchange","participants":8,"site":"score","warps_per_core":4}],
 "checked_sequences":1,"buffer_identity_verified":false,"device_executed":false}
```

Two cores that run four groups of threads each make eight participants, and both barriers of the exchange must count all eight. A program that says sixteen is refused:

```text
design: expected 8 participating warps
```

The checker also compares the profile, the site of the readout and of the wait, the order of the steps, the barrier slot and the number of groups a launch may occupy. [`test_collective_handoffs.py`](../../tests/unit/contracts/test_collective_handoffs.py) changes each of these in turn.

## Branches and loops

The checker follows branches, switches and nested `scf.if` and `scf.for` regions.

| Program | Result |
|---|---|
| Both arms of a branch wait | Accepted, two sequences checked |
| Only one arm waits | Refused: a wait in one arm cannot finish the work of the other |
| A loop repeats a whole exchange | Accepted |
| A loop leaves work outstanding, or control can skip a step | Refused |

**Control flow** the checker does not understand is refused too, and so are handoff operations no path reaches.

## What a pass leaves open

A pass is structural. It does not show that a branch can be taken, that all threads take it together or that the hardware makes progress. `buffer_identity_verified` and `device_executed` stay false: the result does not tie the buffers to those the callback receives, and nothing ran.

Next: [Check when written data becomes readable](check-when-written-data-becomes-readable.md)
