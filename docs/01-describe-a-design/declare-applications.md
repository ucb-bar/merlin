# Declare applications

Use `app.py` to name the workloads you want to run, the values to observe
and the errors you can accept. A declaration alone gives no evidence of
execution. A design that has no workload yet can start with
[an empty application](example-design-with-one-transfer.md#apppy).

## A model with state

[Gemmini](../../examples/designs/gemmini/spec/app.py) feeds a prompt to
TinyLlama once. Then it decodes one token at a time for 32 steps.

```python
outputs = (logits, kv, positions)
prefill = Phase("prefill", inputs=(tokens,), outputs=outputs)
decode = Phase("decode", inputs=(token, kv, positions), outputs=outputs, invocations=32)
```

The model connects the two phases through the key and value cache and
the current positions. Each decode step returns the state for the next one.

```python
phases=(prefill, decode),
dependencies=prefill.initializes(decode, kv, positions, label="KV and position"),
```

Both phases also return logits. The mean KL divergence must stay at or
below 0.075 and the most likely tokens must agree at least 90% of the
time. Perplexity is reported separately.

```python
quality=quality(
    "next_token_distribution", outputs=(prefill.observe(logits), decode.observe(logits)),
    admission=(Metric("kl_mean", max=0.075), Metric("top1_agree", min=0.9)),
    reporting={"perplexity": perplexity},
),
```

## Choose a comparison

A model can assign different formats to attention, the cache, the router
and the experts. [MX-Gemmini](../../examples/designs/mx_gemmini/spec/app.py)
uses `evaluation=STUDY.record(DOT)` to select among the formats of its
dot product and shift the FP4 weight exponent by two. Changing this
choice leaves the machine description unchanged.

For the standard probes, give the reason acceptance remains open.
[RVV](../../examples/designs/rvv/spec/app.py) requests the common model
captures with this declaration.

```python
def application() -> Application:
    return Capture.unqualified("rvv", "Only integer vector slices have framework probes.")
```

While the checkpoint, dataset or **acceptance criteria** are open, use `unqualified_model` or one of the shared presets `Capture.resnet50()`, `Capture.tiny_llama()` and `Capture.smolvla()`. A capture exercises the compiler. It cannot establish model quality.

Next → [Describe a system](describe-a-system.md)
