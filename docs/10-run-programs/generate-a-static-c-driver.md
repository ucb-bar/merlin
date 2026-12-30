# Generate a static C driver

A **static driver** is one C function that runs a linked graph of host regions and device calls without a heap. After this page you can generate one and give it buffers it accepts.

## Generate it

[static_driver](../../src/merlin/runtime/static.py) takes a linked graph and returns the C text and the number of workspace bytes it needs. The fixture [emit_static_session.py](../../tests/fixtures/runtime/emit_static_session.py) links three calls with `link_calls` and ends with:

```python
return static_driver(graph, inputs=inputs, returns=returns, types=types, entries=entries)
```

The generated function has a fixed signature. The caller owns every buffer:

```c
static int merlin_forward(void *context, const void *const *inputs, void *const *outputs,
                          void *workspace, size_t capacity) {
```

All temporaries live in `workspace`, and a slot is reused after its last reader.

## Pointer lists

A host region with the convention `merlin.c` takes one C argument per pointer. For large regions, pass `pointer_lists=True`: each host region then takes a single list of the same pointers and uses the convention `merlin.c.list`. Linking refuses an object built for the other convention. The entry of an OOT compiler keeps `merlin.c`.

The lists of all calls share one place in the workspace, and their tables hold 32-bit offsets. A workspace of 4 GiB or more is therefore refused when the driver is generated.

## Aliasing

The driver changes the caller's outputs only once no call can fail any more. By default it copies every result at the end, one after another, so a state and its update may share one buffer.

With `results_in_place=True`, a host region after the last device call writes its results straight into the outputs and the copy disappears. The driver then checks each such output against the workspace and against every input that is still read:

```c
if ((uintptr_t)outputs[0] < (uintptr_t)workspace + 4096u &&
    (uintptr_t)workspace < (uintptr_t)outputs[0] + 256u) return -1;
```

The sizes stand for those of your graph. The driver also returns `-1` for a null pointer and for a workspace that is too small or misaligned. It does not look for two outputs that overlap each other, so keep them disjoint yourself.

Next: [Complete device calls asynchronously](complete-device-calls-asynchronously.md)
