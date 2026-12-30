# Run the phases of a bundle

A session executes the **phases of a bundle** in order and connects their ports. After this page you can run one and feed it your own inputs.

## Bindings

The [INT8 session fixture](../../tests/fixtures/frontend/session-int8/bundle.json) has three programs and three bindings:

```json
[{"from": {"program": "encode", "result": 0}, "to": {"program": "step", "input": 0}},
 {"from": {"program": "step", "result": 0}, "to": {"program": "step", "input": 1}},
 {"from": {"program": "step", "result": 0}, "to": {"program": "head", "input": 0}}]
```

The second binding leads from `step` back to `step`. An edge within one phase is feedback: it carries [state](carry-state-between-program-calls.md) from one call to the next.

## Run it

```sh
merlin runtime run-oot "$OOT" tests/fixtures/frontend/session-int8 \
  --design examples/designs/gemmini/spec --engine spike-timing \
  --repeat step=2 --out out/scratch/runtime/session
```

```text
encode ───────────┬───────────────┐
                  ▼               ▼
initial state ──► step 0 ───────► step 1 ──► head ──► outputs.npz
```

`OOT` is a compiler for the design. Both calls of `step` read the same encoded tensor, and the second reads the result of the first as its state. The first uses the captured value of the state unless you override it.

In the output directory, `phase-*/` holds the input of each compilation and the code it returned, and `session.json` records the engine, placements and repeat counts. Compare `outputs.npz` with reference outputs yourself. The modeled cycles cover the whole session, so you cannot assign them to single phases.

## Supply your own inputs

Pass NumPy files by phase and zero-based input number. A sequence supplies one slice per repeated call:

```sh
merlin runtime run-oot "$OOT" "$BUNDLE" --engine spike-timing --out "$RUN" \
  --input "prefill:0=$PROMPT_NPY" --repeat decode=32 --input-sequence "decode:0=$DECODE_NPY"
```

The first dimension of the decode array must equal the repeat count. `merlin runtime run-host` takes the same options and runs every phase on the CPU.

Next: [Carry state between program calls](carry-state-between-program-calls.md)
