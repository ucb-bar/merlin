"""Read an archive of compiled applications and check every binary and interface file against its recorded hash."""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_file
from merlin.contracts.views import Record


@dataclass(frozen=True)
class Image:
    binary: Path
    digest: str
    abi: str
    inputs: list[Record]
    outputs: list[Record]

    @property
    def signature(self) -> str:
        return canonical_sha256({"inputs": self.inputs, "outputs": self.outputs})


def _checked(root: Path, file: Path, digest: str) -> Record:
    if not file.resolve().is_relative_to(root) or sha256_file(file) != digest:
        raise ValueError(f"missing or changed receipt {file}")
    value = json.loads(file.read_bytes())
    if not isinstance(value, dict):
        raise TypeError(f"expected a receipt object at {file}")
    return value


def inventory(root: Path, index_sha256: str) -> tuple[dict[str, Image], Record]:
    """Check every occurrence before grouping identical binaries across applications."""
    root = root.resolve()
    index = _checked(root, root / "index.json", index_sha256)
    images: dict[str, Image] = {}
    models: Record = {}

    @cache
    def resolve(directory: str, digest: str, abi_digest: str) -> Image:
        # The archive can be relocated. Only the original path beneath compiled/ is portable.
        parts = Path(directory).parts
        if "compiled" not in parts:
            raise ValueError(f"expected an archived image directory at {directory}")
        base = root.joinpath(*parts[parts.index("compiled"):]).resolve()
        folder = root / "compiled"
        binary = (base / "program.bin").resolve()
        if not binary.is_relative_to(folder) or sha256_file(binary) != digest:
            raise ValueError(f"missing or changed program {binary}")
        abi = _checked(folder, base / "abi.json", abi_digest)
        compiler = (base / "compile.json").resolve()
        if not compiler.is_relative_to(folder) or json.loads(compiler.read_bytes())["device_image"]["sha256"] != digest:
            raise ValueError(f"compiler receipt disagrees on {binary}")
        return Image(binary, digest, abi_digest, abi["inputs"], abi["outputs"])

    for model, record in index["models"].items():
        path = root / record["receipt"]
        result = _checked(root, path, record["receipt_sha256"])
        if "execution_sha256" in result:
            result = _checked(root, path.with_name("execution.json"), result["execution_sha256"])
        execution = result.get("execution", result.get("executor", result))
        if not isinstance(execution, dict):
            raise TypeError(f"{model}: invalid execution receipt")
        launches: Counter[str] = Counter()
        instructions = 0
        bindings: list[Record] = []
        for call in execution["calls"]:
            for directory, row in zip(call["image_directories"], call["programs"], strict=True):
                key = row["program_sha256"]
                item = resolve(directory, key, row["abi_sha256"])
                if key in images and item.signature != images[key].signature:
                    raise ValueError(f"{key} has different input or output contracts")
                images[key] = item
                n, words = row["launches"], row["words"]
                if (type(n) is not int or n < 1 or type(words) is not int or words < 1
                        or item.binary.stat().st_size != words * 4 or row["instructions_executed"] != words * n):
                    raise ValueError(f"invalid straight-line instruction count for {key}")
                launches[key] += n
                instructions += words * n
                bindings.append({"program": key, "abi": item.abi, "launches": n})
        machine = record["machine"]
        if (not launches or sorted(launches) != sorted(machine["image_sha256"])
                or launches.total() != machine["image_launches"] or instructions != machine["physical_instructions"]):
            raise ValueError(f"{model}: inconsistent image inventory")
        models[model] = {"receipt_sha256": record["receipt_sha256"], "calls": len(execution["calls"]),
                         "launches": dict(launches), "instructions": instructions,
                         "ordered_bindings_sha256": canonical_sha256(bindings)}
    if not models:
        raise ValueError("no archived applications")
    return images, {"index": index_sha256, "models": models,
                    "ports": {key: item.signature for key, item in images.items()}}


if __name__ == "__main__":
    _, report = inventory(Path(sys.argv[1]), sys.argv[2])
    print(json.dumps(report, indent=2))
