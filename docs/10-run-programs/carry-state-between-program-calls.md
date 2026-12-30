# Carry state between program calls

A phase that runs several times usually reads its own previous result, such as the **hidden state** of a decoder. After this page you can declare such an edge, avoid the copy it costs and control where large constants are placed.

## Declare the edge

A bundle lists its edges in `bundle.json` under two keys. `bindings` holds any edge from a result to an input of the same or a later program. `feedback_bindings` holds only edges that stay within one phase, and Merlin refuses any other edge there. The [INT8 session fixture](../../tests/fixtures/frontend/session-int8/bundle.json) declares its state edge under `bindings`:

```json
{"from": {"program": "step", "result": 0}, "to": {"program": "step", "input": 1}}
```

Under either key the two ports must agree in element type and shape ([bundle.py](../../src/merlin/compiler/frontend/bundle.py)).

## Rotate instead of copying

By default the session copies each result into its input buffer before the next call. `--rotate-feedback` alternates two disjoint buffers instead: the call reads one and writes the other, and the roles swap.

```sh
merlin runtime run-oot "$OOT" tests/fixtures/frontend/session-int8 \
  --design examples/designs/gemmini/spec --engine spike-timing \
  --repeat step=2 --rotate-feedback --out out/scratch/runtime/rotated
```

Merlin rotates an edge only when the phase repeats and the result feeds exactly that one input. Every other edge keeps its copy. `session.json` lists the rotated edges under `feedback_rotations` with their `eliminated_copies`, so read it before you credit a speedup to rotation.

## Argument layouts

The built-in RV64 runtime embeds constant tensors in the image. In the layout `near` the code addresses them directly. In `far` it reaches them through a pointer table, which works beyond the direct address range of the code. The switch is one constant in [native_session.py](../../src/merlin/runtime/native_session.py):

```python
RV64_NEAR_IMAGE_BUDGET = (1 << 31) - (1 << 28)
```

With `--argument-layout auto`, the default, Merlin selects `far` once the embedded tensors and the mutable buffers together reach that many bytes. Pass `near` or `far` to reproduce a layout. `session.json` records the one a run used as `argument_layout`. A custom toolchain supports `near` only. Check the address range of your simulator against the segments in [rv64_session.ld](../../src/merlin/runtime/rv64_session.ld).

Next: [Compile and link host code](compile-and-link-host-code.md)
