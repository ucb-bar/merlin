# Command reference

Use **`merlin --help`** to see the commands in your checkout. For a command that takes a subcommand, add `--help` at either level. These examples list options without running a compilation.

```sh
merlin design --help
merlin design inspect --help
merlin lower --help
```

## Hardware and model inputs

| Command | Purpose | Related guide |
| --- | --- | --- |
| `merlin design` | Inspect or lint a design and generate tests from its declarations. | [Inspect a design](01-describe-a-design/lint-and-inspect-a-design.md) |
| `merlin circt` | Extract facts from RTL and compare them with a design. | [Compare with elaborated RTL](03-check-a-design-against-hardware/compare-a-design-with-elaborated-rtl.md) |
| `merlin frontend` | Inspect, prepare and verify captured model bundles. | [Model capture notebooks](../examples/tutorials/README.md) |
| `merlin verify` | Check a model bundle against an independent numerical reference. | [Verify a study input](11-run-experiments/read-the-results-of-a-study.md) |

## Compilation and execution

| Command | Purpose | Related guide |
| --- | --- | --- |
| `merlin lower` | Turn a bundle into placed MLIR and check its outputs. | [CPU quickstart](get-started.md) |
| `merlin lib` | List shared transformations and select optimization guidance. | [Transformation library](08-compiler-optimizations/library-of-reusable-compiler-parts.md) |
| `merlin schedule` | Inspect and verify device schedules. | [Analyze the commands of a dispatch](08-compiler-optimizations/optimize-the-commands-of-one-dispatch.md) |
| `merlin oot` | Create, check and evaluate an out-of-tree compiler. | [Compiler setup](07-out-of-tree-compilers/README.md) |
| `merlin runtime` | Compile host code, link programs and run binaries. | [Run programs](10-run-programs/README.md) |
| `merlin cca` | Recover commands from a binary and compare kernels. | [Compare with expert code](09-common-compute-abstraction/compare-a-binary-with-expert-code.md) |

## Experiments and local setup

| Command | Purpose | Related guide |
| --- | --- | --- |
| `merlin agent` | Preview a study, run compiler authors and inspect their progress. | [Write and launch a study](11-run-experiments/write-and-launch-a-study.md) |
| `merlin setup` | Set up a checkout or preview the changes with `--dry-run`. | [Checkout settings](13-environment-variables/variables-for-output-and-checkout-setup.md) |
| `merlin out` | List generated artifacts and manage run archives. | [Output directories](12-output-directories-and-cache/README.md) |
| `merlin cache` | Locate the shared cache, check its size and manage entries. | [Cache shared between runs](12-output-directories-and-cache/cache-shared-between-runs.md) |
