"""Assemble only the trusted six Python blocks from the checked-in compute guide."""

import re
import sys
from pathlib import Path

from merlin.contracts import write_design
from merlin.contracts.authored import _load_bundled
from merlin.contracts.structure import ENTRY_POINTS


def example(directory: Path) -> Path:
    guide = Path(__file__).resolve().parents[2] / "docs/01-describe-a-design/example-design-with-one-computation.md"
    modules = re.findall(r"### (\w+\.py)\n\n```python\n(.*?)```", guide.read_text(), re.DOTALL)
    if sorted(name for name, _ in modules) != sorted(ENTRY_POINTS):
        raise ValueError("expected one source block per spec view")
    root = directory / "crest/spec"
    root.mkdir(parents=True)
    for name, code in modules:
        (root / name).write_text(code)
    return root


if __name__ == "__main__":
    output = Path(sys.argv[1])
    output.mkdir(parents=True)
    design = _load_bundled(example(output))
    print(write_design(design, output / "snapshot"))
