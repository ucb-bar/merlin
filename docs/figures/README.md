# Vector figures

Follow the **hardware description** through validation, trace a dispatch or inspect the authoring loop. Select a diagram to open it at full size. The guides embed the same SVGs generated from these LaTeX sources.

| Source | Shows | Explained in |
|---|---|---|
| [Diagram](../assets/figures/design.svg) · [design.tex](design.tex) | The files of a design and what is derived from them | [Design format](../01-describe-a-design/README.md) |
| [Diagram](../assets/figures/scheduling.svg) · [scheduling.tex](scheduling.tex) | A placed program, the checked commands of one dispatch and the linked run | [Lowering](../05-lower-a-program/README.md), [checking an optimization](../08-compiler-optimizations/README.md) |
| [Diagram](../assets/figures/agent-workflow.svg) · [agent-workflow.tex](agent-workflow.tex) | Study preparation, the authoring loop, the freeze and the held-out evaluation | [Experiments](../11-run-experiments/README.md) |

Build from the repository root with pdfLaTeX, TikZ, the `standalone` class, `mathpazo` and Latin Modern. The previews and SVGs need Poppler. After changing a figure, regenerate and commit the SVG alongside its source.

```sh
make -C docs/figures           # out/figures/<name>.pdf
make -C docs/figures web       # docs/assets/figures/<name>.svg
make -C docs/figures preview   # also <name>.png and the combined out/figures/merlin.pdf
```

Add `OUT=DIR` to write somewhere else. [common.tex](common.tex) defines the styles: grey for an input, dark blue for a step Merlin runs, dark red for work of the compiler author, dashed for a generated artifact.
