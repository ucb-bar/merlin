"""Execute the ordered-row equivalence on Atlas raw FP8 inputs, including an unsafe K permutation."""

import argparse
import json
from pathlib import Path
from random import Random

from merlin.contracts import load_design
from merlin.contracts.dialects.tile_runner import run
from merlin.contracts.dialects.virtual import virtual_files, virtual_tile_signatures
from merlin.testgen.eqsat import generate


def verify(spec, directory, lean_project=None, lake="lake"):
    design = load_design(spec)
    supported = [name for name in virtual_tile_signatures(design)
                 if design.reduction_policy(name).get("model", {}).get("engine") == "finite_binary_reference"]
    if len(supported) != 1:
        raise ValueError("this reassociation example needs one per-step finite BF16 matrix mapping")
    mapping, = supported
    row = design.software["mappings"][mapping]
    m, n, k = row["tile"]
    directory.mkdir(parents=True, exist_ok=False)
    rng = Random(51)
    palette = [raw for raw in range(256) if ((raw >> 3) & 15) != 15]
    for filename, length in (("a0.bin", m*k), ("a1.bin", m*k), ("weight.bin", n*k)):
        (directory / filename).write_bytes(bytes(rng.choices(palette, k=length)))
    result = generate(design, directory / "rows", mapping=mapping, rule="tile-rows", inputs=directory,
                      lean_project=lean_project, lake=lake)
    files = virtual_files(design)
    tile = Path(f"tests/tile/{mapping}.mlir")
    for path in (tile, Path("dialect/tile/tile.py")):
        output = directory / path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(files[path.as_posix()])

    def first_word(order):
        lhs, rhs = bytearray(m*k), bytearray(k*n)
        for i, term in enumerate(order):
            lhs[i] = (0x58, 0x38, 0xd8)[term]
            rhs[i if row["transpose_weights"] else i*n] = (0x58, 0x38, 0x58)[term]
        output = run(directory, directory / tile, mapping, bytes(lhs), bytes(rhs))
        return int.from_bytes(output[:2], "little")

    sequential, reordered = first_word([0, 1, 2]), first_word([0, 2, 1])
    if (sequential, reordered) != (0, 0x3f80):
        raise ValueError("expected a change from zero to one on BF16 reassociation")
    report = {"candidate": "rows/report.json", "checked_bf16_words": result["exact_output_elements"],
              "products": [256, 1, -256], "sequential_bf16": hex(sequential), "reordered_bf16": hex(reordered)}
    (directory / "experiment.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--lean-project", type=Path)
    cli.add_argument("--lake", default="lake")
    args = cli.parse_args()
    verify(Path(__file__).resolve().parents[4] / "examples/designs/atlas" / "spec", args.output, args.lean_project, args.lake)
