"""No accelerator selectors or private ISA literals in shared implementation code."""
import gzip
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

from merlin.contracts import load_design

ROOT = Path(__file__).resolve().parents[2]
DESIGNS = sorted(path.parent for path in (ROOT / "examples/designs").glob("*/spec"))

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
    name = re.compile("|".join(map(re.escape, sorted(names))), re.IGNORECASE)
    either = "|".join(map(re.escape, sorted(commands)))
    command = re.compile(rf"\b(?:{either})\b|[\"'](?:{either.lower()}|{'|'.join(sorted(fields))})[\"']")
    counts = Counter()
    extensions = {".py", ".json", ".lean", ".c", ".cpp", ".h", ".ld", ".smt2", ".sh", ".toml", ".yaml", ".yml"}
    for folder in ("src", "lib", "tools", "examples/tutorials/support"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.suffix not in extensions and not (path.suffix == ".md" and "prompts" in path.parts):
                continue
            for line in path.read_text().splitlines():
                # The ATen max_pool2d keyword collides with an ISA payload field.
                if path == ROOT / "src/merlin/testgen/workload/families.py":
                    line = line.replace('arg(1, "kernel_size", ())', 'arg(1, (), ())')
                if name.search(line) or command.search(line):
                    counts[str(path.relative_to(ROOT))] += 1
                    print(path.relative_to(ROOT), line.strip()[:150])
    return dict(counts)


def test_no_target_names():
    assert not found()


def test_design_files_have_one_owner():
    root = ROOT / "examples/designs"
    assert DESIGNS and set(DESIGNS) == {p for p in root.iterdir() if p.is_dir() and p.name != "__pycache__"}
    for design in DESIGNS:
        spec = design / "spec"
        assert not (design / "experiments").exists()
        assert not (design / "references").exists()
        assert not (design / "providers").exists()
        for name in ("experiments", "sims", "references", "study", "provenance", "kernels", "publication", "tiles", "providers"):
            assert not (spec / name).exists(), spec / name
        table_pins = {r["sha256"] for r in load_design(spec).numerics.get("elementwise", {}).values()
                      if r["rounding"] == "table"}
        for path in design.rglob("*"):
            assert not path.is_symlink(), path
            if path.suffix in {".py", ".c", ".h", ".cpp", ".sh", ".lean", ".S"}:
                assert path.relative_to(design).parts[0] in {
                    "spec", "sims"
                }, path
            if path.is_file() and path.parent == design / "provenance/tables":
                assert path.suffix == ".gz" and path.stem in table_pins, path
                with gzip.open(path) as stream:
                    data = stream.read(131073)
                assert len(data) == 131072 and sha256(data).hexdigest() == path.stem, path
                continue
            if path.is_file() and "provenance" in path.relative_to(design).parts:
                assert path.suffix == ".json" or "license" in str(path.relative_to(design)).lower(), path
