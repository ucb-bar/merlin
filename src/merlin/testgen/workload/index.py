"""Index the verified PyTorch cases used as experiment inputs."""

import json
from pathlib import Path

from merlin.common.digest import sha256_file, write_pretty_json


def index_cases(out, packages):
    """Yield verified entries from (bundle manifest, lowering summary) pairs.

    Paths in each entry are relative to the supplied artifact root.
    """
    out = Path(out).resolve()

    checked = {}

    def verify_pin(path, expected):
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(out):
            raise ValueError(f"{path} is outside the artifact root")
        info = path.stat()
        key = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        if key not in checked:
            checked[key] = sha256_file(resolved)
        if checked[key] != expected:
            raise ValueError(f"{path} differs from its captured digest")

    resolved = {(Path(bundle).resolve(strict=True), Path(summary).resolve(strict=True))
                for bundle, summary in packages}
    for bundle, summary in sorted(resolved):
        bundle.relative_to(out)
        summary.relative_to(out)
        bundle_digest = sha256_file(bundle)
        programs = {item["name"]: item for item in json.loads(bundle.read_text())["programs"]}
        group = bundle.parent.relative_to(out).as_posix()
        for name, lowered in json.loads(summary.read_text())["programs"].items():
            program = programs[name]
            directory = bundle.parent / program["dir"]
            interface = summary.parent / name / "interface.mlir"
            if lowered["check"] is not True:
                raise ValueError(f"{interface} differs from the verified interface")
            golden, = set(program["files"]) & {"outputs.npz", "outputs.safetensors"}
            export = "program.pt2" if "program.pt2" in program["files"] else "source.pt2"
            files = {"pytorch": directory / export, "golden": directory / golden, "interface": interface}
            digests = {label: program["files"][files[label].name]["sha256"]
                       for label in ("pytorch", "golden")}
            source = "program.py"
            if source in program["files"]:
                # Pin the frontend input and export explicitly. A matching output on a
                # sample cannot establish that an unrelated interface came from this case.
                files.update(pytorch_source=directory / source, model=directory / "model.mlir",
                             lowering=interface.with_name("lowering.json"))
                receipt = json.loads(files["lowering"].read_text())
                captured = {key: program["files"][key]["sha256"] for key in (source, export, "model.mlir")}
                if (receipt.get("source") != captured or receipt["interface"]["sha256"] != lowered["interface"]["sha256"]
                        or receipt["program"] != name or not receipt["check"]["final"]["ok"]):
                    raise ValueError(f"{interface} was not verified against its captured PyTorch case")
                digests.update(pytorch_source=captured[source], model=captured["model.mlir"],
                               lowering=sha256_file(files["lowering"]))
            digests["interface"] = lowered["interface"]["sha256"]
            for label in digests:
                verify_pin(files[label], digests[label])
            yield {
                "group": group, "program": name,
                "bundle": bundle.relative_to(out).as_posix(),
                "verification": summary.relative_to(out).as_posix(),
                **{label: path.relative_to(out).as_posix() for label, path in files.items()},
                "sha256": {**digests, "bundle": bundle_digest},
            }


def write_case_index(out, packages, destination):
    """Publish a portable index of verified PyTorch, golden and interface files."""
    programs = list(index_cases(out, packages))
    write_pretty_json(destination, {"schema": "merlin.functional_corpus.v1", "programs": programs})
    return len(programs)
