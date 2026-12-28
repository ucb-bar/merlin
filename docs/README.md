# Merlin

```text
specification ──► dialect and tests ──┐
                                      ▼
PyTorch ──► MLIR ──► placement ──► target compiler ──► executable
                          │           ▲                    │
                          └─ schedule ┘                    ▼
expert binary ──► CCA ──► proposed rule             outputs and trace
```

Start with the [tutorial notebooks](../examples/tutorials/) for executed examples or the [experiment guide](experiments.md) for the four compiler treatments.

| Task | Guides |
|---|---|
| Describe hardware | [Specification](design-format.md) · [Six-file example](design-walkthrough.md) · [Controller effects](mx-controller-effects.md) |
| Generate tests and dialects | [Derivation](design-derivation.md) · [Capsules](derivation-capsules.md) · [PyTorch tests](../src/merlin/testgen/README.md) |
| Follow a model | [Quantization and fusion](fusion-dispatch-quantization.md) · [Lowering](lowering.md) · [Dispatch selection](dispatch-selection.md) |
| Build a compiler | [Repository layout](oot-repository-format.md) · [SoC composition](oot-composition.md) |
| Match hardware equations to PyTorch and MLIR | [Indexed computation, test generation and dispatch extraction](indexed-compute.md) |
| Check an optimization | [Scheduling](compiler-optimization.md) · [Transformations](library.md) · [Equivalence](semantic-equivalence.md) · [Lean replay](equality-saturation.md) |
| Analyze an implementation | [Expert lifting](cca.md) · [Schedule inspection](cca-schedule.md) |
| Run and inspect | [Runtime](runtime.md) · [Output paths](out-layout.md) · [Cache](cache.md) · [CPU pool](cpu-pool.md) |
| Rebuild the illustrations | [Vector figures](figures/README.md) |
