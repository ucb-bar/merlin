"""Collect the exact inputs and lift results used by CCA."""

import json
import stat
from pathlib import Path

from merlin.common import cache
from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json


KERNEL_FIXTURE_POLICY = (
    "Merlin populates `kernels/` during CCA preparation. Each fixture contains a recorded lift, "
    "which may be partial, and the source and machine input used to produce it. "
    "Compiler agents must leave this directory untouched. Put development captures and measurements under `experiment/`. "
    "Implement reusable lowering and code generation in `conversion/` and `dialect/transforms/`."
)


def inventory(repository: Path) -> dict[str, dict]:
    """Verify the compiler's lifted fixture inventory and every indexed file."""
    root = repository / "kernels"
    files = {}
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ValueError("kernels/ must be a regular directory")
    with cache.batched():
        for path in sorted(root.rglob("*")):
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                continue
            if not stat.S_ISREG(mode):
                raise ValueError("kernels/ must contain regular fixture files")
            files[path.relative_to(root).as_posix()] = {"sha256": cache.sha256(path), "executable": bool(mode & 0o111)}
    if not files:
        return files
    try:
        index = json.loads((root / "index.json").read_text())
        kernels = index["kernels"]
        if not isinstance(kernels, dict) or not kernels:
            raise ValueError("empty lifted kernel inventory")
        captured = {"README.md", "index.json"}
        for name, record in kernels.items():
            items = record["files"]
            if not isinstance(items, dict) or not {"source", "input", "lift"} <= items.keys():
                raise ValueError("each lifted kernel needs source, machine input and a lift")
            for item in items.values():
                path = item["path"]
                if Path(path).parts != (name, Path(path).name) or path in captured:
                    raise ValueError("duplicate or invalid lifted fixture path")
                if files[path]["sha256"] != item["sha256"]:
                    raise ValueError(f"fixture bytes differ from the inventory: {path}")
                captured.add(path)
        if captured != files.keys():
            raise ValueError("added or missing files in the lifted kernel inventory")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"kernels/ only accepts the fixtures recorded by CCA preparation: {exc}") from exc
    return files


def fingerprint(repository: Path) -> str:
    return canonical_sha256(inventory(repository))


def _fixture(source, destination, expected=None):
    digest = sha256_file(source)
    if expected is not None and digest != expected:
        raise ValueError(f"CCA input differs from its recorded digest: {source}")
    cache.place(source, destination)
    return {"path": destination.name, "sha256": digest}


def batch_index(run, target):
    """A pinned input manifest, separate from the batch execution report."""
    if not target.isidentifier():
        raise ValueError("invalid CCA target")
    return run / "batch" / target.replace("_", "-") / "fixtures.json"


def record_fixtures(run, target, source, objects):
    """Index a family assembled from one source, relative to its CCA run."""
    root = run.resolve(strict=True)
    if not objects or not source.is_file():
        raise ValueError("expected a source and at least one assembled object")
    return record_batch(root, target, {
        name: dict(source=source, input=obj, lift=obj.parent / "lifted.json") for name, obj in objects.items()
    })


def record_batch(run, target, fixtures):
    """Pin each file at creation time, leaving no path guessing for the OOT publisher."""
    root = run.resolve(strict=True)
    rows = []
    for name, files in fixtures.items():
        if (not name.isidentifier() or not {"input", "source", "lift"} <= files.keys()
                or files.keys() - {"input", "source", "lift", "data", "license"}):
            raise ValueError(f"invalid fixture {name!r}")
        row = {"name": name}
        for key, path in files.items():
            path = path.resolve(strict=True)
            row[key] = path.relative_to(root).as_posix()
            row[key + "_sha256"] = sha256_file(path)
        rows.append(row)
    if not rows:
        raise ValueError("cannot publish an empty CCA batch")
    index = batch_index(run, target)
    index.parent.mkdir(parents=True, exist_ok=True)
    write_pretty_json(index, {"target": target, "fixtures": rows})
    return index


def _fixture_rows(run, target):
    from merlin.tools.cca.api import completed_path

    index = batch_index(run, target)
    record = json.loads(index.read_text())
    if not isinstance(record, dict) or record.get("target") != target or not record["fixtures"]:
        raise ValueError("expected a nonempty CCA index for the selected target")
    root = run.resolve()
    for row in record["fixtures"]:
        for key in ("source", "input", "lift", "data", "license"):
            if key not in row and key in ("data", "license"):
                continue
            if not row.get(key + "_sha256"):
                raise ValueError(f"missing CCA fixture digest for {key}")
            path = Path(row[key])
            if path.is_absolute() or not (root / path).resolve(strict=True).is_relative_to(root):
                raise ValueError(f"CCA fixture {key} escapes the run")
            row[key] = root / path
        lift = json.loads(row["lift"].read_text())
        if not row["name"].isidentifier() or not row.get("source_sha256") or not row.get("lift_sha256"):
            raise ValueError("expected pinned CCA fixtures with valid names")
        spec = lift["target"].get("spec") or {}
        if spec.get("target", lift["target"].get("design")) != target:
            raise ValueError("CCA lift does not match the target")
        if reason := lift.get("status", {}).get("reason"):
            row.update(stop=reason, complete=completed_path(reason), spec_sha256=spec.get("sha256"))
        if row["input_sha256"] != lift["program"]["sha256"]:
            raise ValueError("CCA input differs from the lifted digest")
    return record["fixtures"]


def publish_kernels(repository, target, run):
    """Store fixture source, machine input and lift together by kernel name."""
    directory = repository / "kernels"
    directory.mkdir(parents=True, exist_ok=True)
    rows = _fixture_rows(run, target)

    result = {}
    text = ["# Lifted kernel fixtures", "", KERNEL_FIXTURE_POLICY, "",
            "| Kernel | Source | Fixture data | CCA input | Lift | License |",
            "| --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        name = Path(row["name"]).stem
        if name in ("", ".", "..") or name in result:
            raise ValueError(f"invalid or duplicate CCA fixture: {name!r}")
        folder = directory / name
        folder.mkdir(exist_ok=True)
        files = {}
        links = []
        for key in ("source", "data", "input", "lift", "license"):
            source = row.get(key)
            if source is None:
                links.append("—")
                continue
            path = folder / source.name
            expected = row.get(f"{key}_sha256")
            pin = _fixture(source, path, expected)
            files[key] = {**pin, "path": f"{name}/{pin['path']}"}
            links.append(f"[{source.name}]({name}/{source.name})")
        result[name] = {"files": files, **{key: row[key] for key in ("complete", "stop", "spec_sha256") if key in row}}
        text.append("| " + " | ".join([name, *links]) + " |")
    write_pretty_json(directory / "index.json", {"target": target, "kernels": result})
    (directory / "README.md").write_text("\n".join(text) + "\n")
    return directory / "README.md"
