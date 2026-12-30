# Support files for the tutorials

The notebooks call Merlin and the backends directly and write their files under `out/tutorials/`. This folder holds only what a notebook needs to show results.

| File | What it does |
| --- | --- |
| `artifacts.py` | Creates a run directory, records command logs, and displays links to files, source excerpts, tables and IR diffs |
| `experiment_prep/run.py` | Opens a preparation run on disk and connects the notebook to its frontend kernel and its checked source captures |
| `experiment_prep/rtl_controls.py` | Changes the bank partition in a copy of the extracted facts. The notebook checks that Merlin rejects the inconsistent copy |

## Where the work happens

No step of a tutorial is implemented here. Each one calls a Merlin command or module.

| Step | Command or module |
| --- | --- |
| Build the PyTorch test programs | `merlin design corpus` with one development design and more through `--include`. Each `spec/app.py` supplies its workloads. The [PyTorch fixtures](../../../src/merlin/testgen/workload/fixtures.py) and the [case assembly](../../../src/merlin/testgen/workload/corpus_cases.py) live in the test generator of Merlin |
| Build one contraction case | `merlin design contraction-case` with an explicit program, mapping and panel |
| Extract RTL facts | `merlin circt extract --design` reads the `config.py` of each design |
| Export and assemble expert sources | [CCA](../../../src/merlin/tools/cca/sources.py) exports the pinned sources and `merlin cca assemble` runs the selected assembler |
| Choose dispatches | The [dispatch catalog](../../../src/merlin/oot/repository/dispatch_catalog.py) publishes and replays explicit choices. Its [interface verifier](../../../src/merlin/oot/grading/interface_cases.py) compares them with stored CPU references |
| Prepare a study | The [preparation manifest](../preparation.json) declares the recipe variants and which files are required. `merlin agent qualify` compares the CPU exports with FP32 and, separately, the lowered interface with deployed PyTorch |

The numerical references of Atlas MXU1 and of the packed MX-Gemmini formats run in their own backend packages.
