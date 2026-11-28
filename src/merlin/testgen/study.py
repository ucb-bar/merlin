"""Capture the programs selected by an application using its installed model2MLIR."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from merlin.contracts.readout import recipe


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_workload(design, workload_id, mapping, producer, settings, dest):
    from merlin.api import prepare
    from merlin.compiler.global_opt import discover

    workload = next(
        (w for w in design.application["workloads"] if w["id"] == workload_id), None
    )
    if not workload or not workload.get("capture"):
        raise ValueError("application has no bound framework workload")
    selected = recipe(design, mapping, workload=workload_id)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("study output must be fresh")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Publish only the complete study. Input overrides are recorded separately
    # from the pinned release selection and do not confer quality qualification.
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".study-") as temporary:
        root = Path(temporary) / "study"
        root.mkdir()
        recipe_path = root / "recipe.json"
        recipe_path.write_text(json.dumps(selected, indent=2))
        bundle = root / "bundle"
        command = [
            os.fspath(producer),
            "-m",
            "m2m.cli",
            "capture",
            workload["capture"],
            "--format",
            "int8",
            "--recipe",
            str(recipe_path),
            "--out",
            str(bundle),
        ]
        assets = {}
        for item in settings:
            key, sep, value = item.partition("=")
            if not sep or not key:
                raise ValueError("capture overrides require key=value")
            command.extend(["--set", item])
            if Path(value).is_file():
                assets[key] = _sha(Path(value))
        subprocess.run(command, check=True)
        captures = json.loads((bundle / "bundle.json").read_text())
        declared = [
            workload.get("capture_phases", {}).get(p, p) for p in workload["phases"]
        ]
        if [p["name"] for p in captures["programs"]] != declared:
            raise ValueError("captured program roster differs from the application")
        report = {
            "schema": "merlin.workload_capture.v1",
            "design_sha256": design.sha256,
            "workload": workload_id,
            "recipe_sha256": selected["recipe_sha256"],
            "settings": settings,
            "input_files_sha256": assets,
            "bundle_sha256": _sha(bundle / "bundle.json"),
            "programs": {},
            "session_quality": "requires independent complete session outputs",
        }
        for program in prepare(bundle):
            path = root / program.name
            path.mkdir()
            (path / "prepared.mlir").write_text(program.prepared_text)
            candidates = discover(design, program.prepared_text)
            (path / "candidates.json").write_text(json.dumps(candidates))
            report["programs"][program.name] = {
                "prepared_sha256": program.prepared_sha256,
                "regions": len(candidates["regions"]),
            }
        (root / "study.json").write_text(json.dumps(report, indent=2))
        root.rename(dest)
    return dest
