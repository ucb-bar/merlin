# Declare applications

After this page you can write `app.py`: the programs a design is meant to run and what counts as correct.

The application view is a request for coverage: models, their phases, the outputs to observe and the tolerances. It does not claim the device runs them. The smallest form declares nothing, as in [a design with one transfer](example-design-with-one-transfer.md#apppy). A real model, shortened from the bundled Gemmini design's [`app.py`](../../examples/designs/gemmini/spec/app.py):

```python
    prefill = Phase("prefill", inputs=(tokens,), outputs=outputs)
    decode = Phase("decode", inputs=(token, kv, positions), outputs=outputs, invocations=32)
    return Model(
        "tiny_llama",
        phases=(prefill, decode),
        dependencies=prefill.initializes(decode, kv, positions, label="KV and position"),
        calibration=Calibration(count=1024, ...),
        quality=quality(...),
    )
```

`initializes` declares a recurrent dependency: the first phase supplies the state, and each decode step must produce the state for the next.

For the standard probes, give the reason acceptance remains open.
[RVV](../../examples/designs/rvv/spec/app.py) requests the common model
captures with this declaration.

```python
def application() -> Application:
    return Capture.unqualified("rvv", "Only integer vector slices have framework probes.")
```

While the checkpoint, dataset or **acceptance criteria** are open, use `unqualified_model` or one of the shared presets `Capture.resnet50()`, `Capture.tiny_llama()` and `Capture.smolvla()`. A capture exercises the compiler. It cannot establish model quality.

Next: [Describe a system](describe-a-system.md)
