# How Merlin turns a model into device calls

Why does the [CPU quickstart](get-started.md) produce MLIR functions when the goal is to run on an accelerator? Each function gives the compiler author a precise computation to implement. Merlin can check that computation before the first device instruction exists.

## What comes from the hardware

A [design](01-describe-a-design/README.md) describes the operations the device can perform, where data can live and how results are rounded. A **mapping** connects a computation to the instructions and storage that implement it.

Those facts constrain the compiler. For example, if an instruction rounds after each update, a compiler that splits a sum must preserve the required rounding. A schedule that fits in memory can still give the wrong answer. See [rounding when sums are split](03-check-a-design-against-hardware/check-rounding-when-sums-are-split.md).

## What comes from the model

[model2MLIR](https://github.com/ucb-bar/model2MLIR) exports a captured model as a **bundle**. Each phase has a program. The quickstart bundle has just one phase, `forward`. Merlin looks for regions in that program whose computations match a mapping.

Consider the **convolution** at the first site in the quickstart. The design can support both a matrix product and a larger region that includes the convolution. The host can also compute the operation. These are three legal alternatives for one site.

## What the compiler chooses

[Placement](05-lower-a-program/README.md#read-why) chooses one alternative. The default plan in the quickstart picks the largest legal region on the first preferred unit. The selected device work becomes a **dispatch**. Merlin outlines it as a private MLIR function and labels it with the chosen unit and mapping.

The [out-of-tree compiler](07-out-of-tree-compilers/README.md) decides how to implement the dispatch. It can tile the computation, arrange transfers, schedule instructions and emit device code. The [runtime](10-run-programs/README.md) connects the host steps to those calls.

## What the evidence tells you

| Question | Where to look |
| --- | --- |
| Why did Merlin choose this region? | The `alternatives` and `why` entries in [placement.json](05-lower-a-program/README.md#read-why) |
| Did placing it change the answer on these inputs? | The interpreter comparison in [lowering.json](05-lower-a-program/check-a-placed-program.md#the-numerical-check) |
| Did the backend implement it correctly? | The results of [running a compiled program](07-out-of-tree-compilers/check-and-run-an-oot-compiler.md) against a reference |
| Is one legal placement faster? | [Whole-program comparisons](06-select-dispatches/measure-dispatch-candidates.md) on the same engine with the same [invocation protocol](10-run-programs/README.md#first-and-warm-calls) |

A larger region can save a **transfer** but cost more in packing or synchronization. That's why Merlin keeps the placement decision and the performance measurement separate.

To follow the example further, [inspect the three dispatches](05-lower-a-program/README.md#read-the-placed-program) or [list their alternatives](06-select-dispatches/README.md#list-the-choices).
