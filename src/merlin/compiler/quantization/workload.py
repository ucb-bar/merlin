"""Capture the programs selected by an application using its installed model2MLIR."""

import hashlib
import json
import os
import subprocess
import tempfile
import tomllib
from pathlib import Path

from merlin.common import cache, disk
from merlin.common.digest import sha256_text
from merlin.common.paths import model2mlir_dir
from merlin.compiler.quantization.capture import check_capture
from merlin.contracts.numerics.recipes import recipe


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _producer(python) -> dict:
    """Which model2MLIR captures: its interpreter and, when it is a checkout, its commit and changes."""
    found = {"python": os.fspath(Path(python).resolve()) if Path(python).exists() else os.fspath(python)}
    checkout = model2mlir_dir()
    if checkout:
        from merlin.oot.engines.declarations import git_state

        state = git_state(checkout)
        if state is not None:
            head, changes = state
            # uncommitted changes make the commit alone meaningless: key on them as well
            found |= {"commit": head, "changes": sha256_text("\n".join(changes)) if changes else None}
    return found


def capture_workload(design, workload_id, mapping, producer, settings, dest, *, quant_format=None,
                     observer="histogram", calibration_count=None, oot=None):
    from merlin.api import prepare
    from merlin.compiler.discovery.space import analyze_dispatch

    workload = next(
        (w for w in design.application["workloads"] if w["id"] == workload_id), None
    )
    if not workload or not workload.get("capture"):
        raise ValueError("application has no bound framework workload")
    selected = recipe(design, mapping, workload=workload_id, quant_format=quant_format,
                      observer=observer, calibration_count=calibration_count)
    if oot is not None:
        from merlin.oot.repository.hooks import admit_recipe, HookRefusal
        from merlin.oot.repository.quantization import schemes_for

        if problems := admit_recipe(schemes_for(oot, design), selected):
            raise HookRefusal(problems)
    config = Path(workload["capture"]) / "workload.toml"
    capture_name = tomllib.loads(config.read_text())["name"] if config.is_file() else workload["capture"]
    phases = [workload.get("capture_phases", {}).get(p, p) for p in workload["phases"]]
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
            check_capture(directory / "bundle", selected, workload=capture_name, phases=phases)

        entry = cache.memo("bundles", f"{workload_id}-int8", inputs, capture)
        cache.materialize(entry / "bundle", bundle)
        check_capture(bundle, selected, workload=capture_name, phases=phases)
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
            space = analyze_dispatch(design, program.prepared_text, program.program.record.get("deployed_aten_sites", ()))
            candidates = space["candidates"]
            (path / "placement.json").write_text(json.dumps(space))
            (path / "candidates.json").write_text(json.dumps(candidates))
            report["programs"][program.name] = {
                "prepared_sha256": program.prepared_sha256,
                "regions": len(candidates["regions"]),
            }
        (root / "study.json").write_text(json.dumps(report, indent=2))
        root.rename(dest)
    return dest
