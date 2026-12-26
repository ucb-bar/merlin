"""Merlin and its library name no target: what a design is belongs in ``examples/designs/<target>/``.

``REMAINING`` lists the lines that still do. It may only shrink: a new line fails, and so does a count left too high.
"""

import re
from collections import Counter
from pathlib import Path

from merlin.contracts import load_design

ROOT = Path(__file__).resolve().parents[2]
DESIGNS = sorted(path.parent for path in (ROOT / "examples/designs").glob("*/spec"))

#: Reproduces the original paper's figures, which are measurements of one target.
PAPER = {
    "src/merlin/oot/grading/measurement.py": 1,
    "src/merlin/oot/grading/panel.py": 1,
    "src/merlin/oot/grading/paper.py": 1,
    "src/merlin/oot/grading/paper_figures.py": 7,
    "src/merlin/oot/grading/paper_libraries.py": 5,
    "src/merlin/oot/cli.py": 2,
}
#: Imports a target's own reference package, or authors test programs for one target.
REFERENCES = {
    "src/merlin/compiler/quantization/torchao.py": 2,
    "src/merlin/oot/repository/torchao_adapter.py": 4,
    "src/merlin/testgen/workload/contraction_case.py": 14,
    "src/merlin/testgen/workload/corpus.py": 1,
    "src/merlin/testgen/workload/corpus_cases.py": 13,
    "src/merlin/testgen/workload/fixtures.py": 2,
    "src/merlin/testgen/workload/study_quantization.py": 9,
    "src/merlin/testgen/workload/tile_references.py": 3,
}
#: Reads one target's files, or its command and field names. The library catalog names tests by target.
OTHER = {
    "src/merlin/testgen/workload/families.py": 1,
    "lib/transformations/catalog.json": 2,
    "src/merlin/oot/repository/aten_witnesses.py": 2,
    "src/merlin/oot/repository/prepared_kernels.py": 4,
    "src/merlin/runtime/graph.py": 1,
}
#: Cycle analysis that knows one target's compiler receipts, commands or image format.
ANALYSIS = {
    "src/merlin/agent/architect.py": 1,
    "src/merlin/agent/nodes/tools/cca.py": 1,
    "src/merlin/tools/cca/analysis.py": 5,
    "src/merlin/tools/cca/api.py": 16,
    "src/merlin/tools/cca/atlas.py": 56,
    "src/merlin/tools/cca/cli.py": 10,
    "src/merlin/tools/cca/compiler.py": 1,
    "src/merlin/tools/cca/convolution.py": 6,
    "src/merlin/tools/cca/gemmini.py": 8,
    "src/merlin/tools/cca/graph.py": 4,
    "src/merlin/tools/cca/inverse.py": 6,
    "src/merlin/tools/cca/mx.py": 25,
    "src/merlin/tools/cca/mx_compiler.py": 10,
    "src/merlin/tools/cca/paired.py": 8,
    "src/merlin/tools/cca/timeline.py": 8,
}
REMAINING = PAPER | REFERENCES | OTHER | ANALYSIS


#: Command names that are everyday words. Plain RISC-V instructions, which Merlin's own decoder names, are not a target's.
ORDINARY = {"CONFIG", "FENCE", "FLUSH", "PRELOAD"}
RISCV = {name.upper() for name in re.findall(r'"([a-z]+)"', (ROOT / "src/merlin/tools/cca/riscv.py").read_text())}


#: Field names that Merlin's own schedules and models use too.
SHARED = {"block_stride", "entry_bits", "host_address", "input_rows", "out_columns", "out_rows", "output_rows", "row_bytes",
          "scale_bits", "transpose_output"}


def words():
    """Every design's name, and every command and field name of theirs that is not ordinary."""
    names = {part for design in DESIGNS for part in (design.name, design.name.replace("_", "-"))}
    rows = [row for design in DESIGNS for row in load_design(design / "spec").isa["instructions"]]
    fields = {field["name"] for row in rows for form in row.get("payloads", ()) for register in form.get("registers", ())
              for field in register["fields"] if "_" in field["name"]}
    return names, {row["id"] for row in rows} - ORDINARY - RISCV, fields - SHARED


def found():
    names, commands, fields = words()
    name = re.compile("|".join(sorted(names)), re.IGNORECASE)
    either = "|".join(sorted(commands))
    command = re.compile(rf"\b(?:{either})\b|[\"'](?:{either.lower()}|{'|'.join(sorted(fields))})[\"']")
    counts = Counter()
    for folder in ("src/merlin", "lib"):
        for path in sorted(p for p in (ROOT / folder).rglob("*") if p.suffix in (".py", ".json", ".lean")):
            for line in path.read_text().splitlines():
                if name.search(line) or command.search(line):
                    counts[str(path.relative_to(ROOT))] += 1
                    print(path.relative_to(ROOT), line.strip()[:150])
    return dict(counts)


def test_no_new_target_names():
    assert found() == REMAINING
