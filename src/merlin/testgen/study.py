"""Capture the programs selected by an application using its installed model2MLIR."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from merlin.common import cache, disk
from merlin.common.digest import sha256_text
from merlin.common.paths import env as config_env
from merlin.contracts.readout import recipe


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _producer(python) -> dict:
    """Which model2MLIR captures: its interpreter and, when it is a checkout, its commit and changes."""
    found = {"python": os.fspath(Path(python).resolve()) if Path(python).exists() else os.fspath(python)}
    checkout = config_env("MERLIN_M2M_DIR") or config_env("MERLIN_MODEL2MLIR")
    if checkout:
        from merlin.oot.engines.declarations import git_state

        state = git_state(Path(checkout))
        if state is not None:
            head, changes = state
            # uncommitted changes make the commit alone meaningless: key on them as well
            found |= {"commit": head, "changes": sha256_text("\n".join(changes)) if changes else None}
    return found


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
    disk.guard(dest.parent, what="workload capture")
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
        # A capture is a pure function of these inputs: the first study captures and publishes the
        # bundle in the shared cache, later ones link the same files (no second copy of the weights).
        inputs = {"capture": workload["capture"], "format": "int8", "recipe_sha256": selected["recipe_sha256"],
                  "settings": settings, "input_files_sha256": assets, "producer": _producer(producer)}
        out = command.index("--out") + 1

        def capture(directory):
            command[out] = str(directory / "bundle")
            subprocess.run(command, check=True, env={**os.environ, **cache.env()})

        entry = cache.memo("bundles", f"{workload_id}-int8", inputs, capture)
        cache.materialize(entry / "bundle", bundle)
        captures = json.loads((bundle / "bundle.json").read_text())
        declared = [
            workload.get("capture_phases", {}).get(p, p) for p in workload["phases"]
        ]
        if [p["name"] for p in captures["programs"]] != declared:
            raise ValueError("captured program roster differs from the application")
        report = {
            "schema": "merlin.workload_capture",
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
