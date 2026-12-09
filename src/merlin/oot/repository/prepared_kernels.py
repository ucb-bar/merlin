"""Collect the exact inputs and lift results used by CCA."""

import json
from pathlib import Path

from merlin.common.cache import place
from merlin.common.digest import sha256_file, write_pretty_json


KERNEL_FIXTURE_POLICY = (
    "Merlin populates `kernels/` during CCA preparation. Each fixture contains a recorded lift, "
    "which may be partial, and the source and machine input used to produce it. "
    "Compiler agents must leave this directory untouched and must never use its contents as compiler implementations. "
    "Implement reusable lowering and code generation in `conversion/` and `global-opt/`."
)


def _fixture(source, destination, expected=None):
    digest = sha256_file(source)
    if expected is not None and digest != expected:
        raise ValueError(f"CCA input differs from its recorded digest: {source}")
    place(source, destination)
    return {"path": destination.name, "sha256": digest}


def publish_kernels(repository, target, run):
    """Store fixture source, machine input and lift together by kernel name."""
    directory = repository / "kernels"
    directory.mkdir(parents=True, exist_ok=True)
    if target == "gemmini":
        rows = [
            {"name": name, "source": run / "two_products.S", "input": run / name / "two_products.o",
             "lift": run / name / "lifted.json"}
            for name in ("reload", "reuse")
        ]
    else:
        suite = run / "batch" / ("mx-gemmini" if target == "mx_gemmini" else target)
        rows = json.loads((suite / "index.json").read_text())
        for row in rows:
            binary = Path(row["input"])
            if target == "atlas":
                row["source"] = suite / "assembly" / binary.with_suffix(".S").name
                row["input"] = suite / "words" / binary.name
            else:
                source = run / "mx-gemmini/npu-exploration/baremetal/mxgemmini"
                row["source"] = source / "src" / f"{binary.name}.c"
                row["data"] = source / "data" / f"mx_ladder_{binary.name}.h"
                row["input"] = run / "mx-gemmini/build/mx_rocket" / binary.name
            row["lift"] = suite / row["lift"]

    result = {}
    text = ["# Lifted kernel fixtures", "", KERNEL_FIXTURE_POLICY, "",
            "| Kernel | Source | Fixture data | CCA input | Lift |",
            "| --- | --- | --- | --- | --- |"]
    for row in rows:
        name = Path(row["name"]).stem
        if name in ("", ".", "..") or name in result:
            raise ValueError(f"invalid or duplicate CCA fixture: {name!r}")
        folder = directory / name
        folder.mkdir(exist_ok=True)
        files = {}
        links = []
        for key in ("source", "data", "input", "lift"):
            source = row.get(key)
            if source is None or (key == "data" and not source.is_file()):
                links.append("—")
                continue
            path = folder / source.name
            expected = row.get("input_sha256") if key == "input" else None
            pin = _fixture(source, path, expected)
            files[key] = {**pin, "path": f"{name}/{pin['path']}"}
            links.append(f"[{source.name}]({name}/{source.name})")
        result[name] = {"files": files, **{key: row[key] for key in ("complete", "stop", "spec_sha256") if key in row}}
        text.append("| " + " | ".join([name, *links]) + " |")
    write_pretty_json(directory / "index.json", {"target": target, "kernels": result})
    (directory / "README.md").write_text("\n".join(text) + "\n")
    return directory / "README.md"
