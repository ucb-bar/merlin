# Merlin figures

Build the vector PDFs from the repository root with `make -C docs/figures`.
Use `make -C docs/figures preview` for a combined PDF and PNG previews.
The sources require pdfLaTeX, TikZ, standalone, Latin Modern and mathpazo. Preview uses
Poppler. The default output directory is `out/figures/`.

Use individual PDFs in LaTeX with `\includegraphics[width=\linewidth]{design.pdf}`.
Each file has a tight bounding box and selectable text. Edit the diagrams in
the named sources and adjust shared styles in [common.tex](common.tex).

## Suggested captions

**[Design declarations](design.tex).** Gemmini's operand widths determine the
size of a memory row. Geometry constrains the instruction fields, and command
semantics constrain software mappings. Merlin checks these declarations with
the application's observable results. The validated design supplies the
dialect, tests, scheduler and optional expert analysis.

Arrows show data dependencies. They omit transitive imports. Validation checks
internal consistency. A separate [RTL test](../../src/merlin/oot/spec_test.py)
compares predicted and observed memory contents. See the
[authoring guide](../design-format.md#authoring) and
[Gemmini sources](../../examples/designs/gemmini/spec/).

**[Scheduling a whole program](scheduling.tex).** Program scheduling preserves
the host control flow and ordered values crossing the device boundary. Within
a placed contraction, the target policy selects a candidate and Merlin checks
the counted commands against storage and lifetime constraints. The linked
executable provides the outputs and trace used for comparison.

This is the checked signed contraction path in the
[scheduling walkthrough](../compiler-optimization.md#schedule-a-device-region-and-check-what-ran).
Other operations can have different backend paths.

**[Compiler development and evaluation](agent-workflow.tex).** The lead
combines compiler edits from isolated authors. Public checks identify repairs
and determine when a family is eligible for tuning. The evaluator checks each
combined snapshot before scoring it. Only the frozen compiler reaches private
evaluation.

The [workflow](../../src/merlin/agent/README.md) shown enables early tuning.
Family eligibility can precede overall success. Private results have no return
edge to development. This diagram describes the protocol and makes no claim
about elapsed time or speedup.

## Visual key

Navy denotes a Merlin operation, slate an input or external evaluation, and
mauve the author or compiler code the author controls. Dashed borders mark
generated material. White boxes with solid outlines represent program forms
and results. The diagrams share a scale of approximately 15.6 cm.
