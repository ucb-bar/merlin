# Notebook support

The notebooks call Merlin and the target backends directly. They write generated files under `out/tutorials/`.

| File | Why it lives here |
| --- | --- |
| `artifacts.py` | Creates a run directory, records command logs, and displays artifact links, source excerpts, tables, and IR diffs. |
| `experiment_prep/run.py` | Opens a saved prep run and connects the notebook to its frontend kernel and checked source captures. |
| `experiment_prep/rtl_controls.py` | Deliberately changes the bank partition in a copy of the extracted facts. The notebook verifies that Merlin rejects the inconsistent copy. |

Notebook 02 calls `merlin design corpus` with a [workload selection](../../workloads.toml). The manifest names the design specs, chosen applications, and packaged test builders. [PyTorch fixtures](../../../src/merlin/testgen/workload/fixtures.py) and [case assembly](../../../src/merlin/testgen/workload/corpus_cases.py) live in Merlin's test generator. `merlin design contraction-case` takes explicit site, mapping, and panel arguments. Atlas MXU1 and MX-Gemmini packed format capture run in their own backend packages, alongside their independent numerical references.

`merlin circt extract --design` uses each target's `circt.json`. [CCA](../../../src/merlin/tools/cca/sources.py) handles pinned source export and `merlin cca assemble` runs the selected assembler. The [OOT dispatch catalog](../../../src/merlin/oot/repository/dispatch_catalog.py) publishes and replays explicit choices. Its [interface verifier](../../../src/merlin/oot/grading/interface_cases.py) compares against the stored CPU goldens.

The [study preparation manifest](../../designs/gemmini/experiments/compiler/preparation.json) declares the recipe variants and which artifacts are required or optional. The `merlin agent qualify` command compares the CPU exports against FP32 and checks the lowered interface against deployed PyTorch separately. Notebook 02c accepts the held-out cohort paths explicitly. Notebook 02a runs the adapted MX upstream replay and records its scale arithmetic alongside the exact-word results.
