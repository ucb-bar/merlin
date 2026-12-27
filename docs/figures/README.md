# Vector figures

Run `make -C docs/figures preview` from the repository root. The build writes individual PDFs, PNG previews and a combined PDF under `out/figures/`. It uses pdfLaTeX, TikZ, standalone, Latin Modern, mathpazo and Poppler.

| Source | Read from |
|---|---|
| [Design](design.tex) | [Specification files](../design-format.md) to generated artifacts |
| [Scheduling](scheduling.tex) | [Placed program](../lowering.md) to checked commands and execution |
| [Agent workflow](agent-workflow.tex) | [Study inputs](../experiments.md) to a frozen compiler and held-out evaluation |

Use `\includegraphics[width=\linewidth]{design.pdf}` in LaTeX. Adjust colors and spacing in [common.tex](common.tex).
