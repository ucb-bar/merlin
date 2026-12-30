---
title: Merlin documentation
template: home.html
hide: [navigation, toc, path, footer]
---

<div class="manual" markdown="1">
<div class="masthead" markdown="1">

![Merlin (MLIR-in) — ML Compiler Infrastructure for UCB-BAR](../assets/merlin_transparent.png)

# Merlin documentation

UC Berkeley<br>
Architecture Research

</div>

Merlin builds and evaluates compilers for machine learning accelerators. It matches operations in a captured model to a **hardware description** and checks the resulting program against an **independent reference**.

<div class="start-links" markdown="1">

[CPU quickstart](../get-started.md) [Try in Colab](https://colab.research.google.com/github/ucb-bar/merlin/blob/main/examples/tutorials/00-placement.ipynb) [Notebooks](../../examples/tutorials/README.md) [All guides](../README.md) [Command reference](../commands.md)

</div>

## Model compilation

<div class="pipeline" markdown="1">
<div class="stages" markdown="1">

[PyTorch](../../examples/tutorials/01-pytorch-to-placed-mlir.ipynb)<br>
Model and inputs

[TorchAO](../../examples/tutorials/01a-nums-to-torchao.ipynb)<br>
Optional quantization

[model2MLIR](../how-merlin-works.md#what-comes-from-the-model)<br>
Captured program

[Merlin](../05-lower-a-program/README.md)<br>
Rewrites and placement

</div>
<div class="branches" markdown="1">
<div markdown="1">

[Host program](../10-run-programs/compile-and-link-host-code.md)

[Host LLVM lowering](../10-run-programs/configure-the-host-code-build.md)

</div>
<div markdown="1">

[Device dispatches](../06-select-dispatches/README.md)

[Target compiler](../07-out-of-tree-compilers/README.md)

</div>
</div>

[Link executable](../10-run-programs/README.md)

</div>

[Inspect a placed program](../05-lower-a-program/README.md#read-the-placed-program) to see how the host calls each device dispatch as a private MLIR function.

## Guides

**Hardware**<br>
[Describe a design](../01-describe-a-design/README.md) · [Compare with RTL](../03-check-a-design-against-hardware/compare-a-design-with-elaborated-rtl.md) · [Bundled designs](../../examples/designs/README.md)

**Compiler development**<br>
[Inspect placement](../05-lower-a-program/README.md#read-why) · [Add a pass](../07-out-of-tree-compilers/add-an-oot-compiler-pass.md) · [Test a compiler](../07-out-of-tree-compilers/check-and-run-an-oot-compiler.md)

**Scheduling**<br>
[Count transfers](../08-compiler-optimizations/count-the-transfers-of-a-dispatch.md) · [Compare kernels](../09-common-compute-abstraction/compare-a-binary-with-expert-code.md) · [Measure a change](../09-common-compute-abstraction/measure-whether-a-schedule-change-pays.md)

**Experiments**<br>
[Compare authoring tools](../11-run-experiments/README.md#experiment-levels) · [Set up a study](../11-run-experiments/write-and-launch-a-study.md) · [Read results](../11-run-experiments/read-the-results-of-a-study.md)

**Reference**<br>
[Glossary](../README.md#glossary) · [Environment variables](../13-environment-variables/README.md) · [Outputs and cache](../12-output-directories-and-cache/README.md) · [Compiler tests](../../tests/README.md)

</div>
