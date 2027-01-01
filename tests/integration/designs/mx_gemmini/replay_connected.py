"""Re-execute trusted connected publications with the design's pinned functional model."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from shutil import copytree, ignore_patterns
import subprocess
from tempfile import TemporaryDirectory

from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.oot.engines import Job, select
from merlin.runtime.toolchain import Tools
from merlin.tools.cca import api

DESIGN = Path(__file__).resolve().parents[4] / "examples/designs/mx_gemmini"


def replay(source, dest, facts):
    """Preserve the original code, invocation, inputs and goldens. Publish only after CCA checks the new trace."""
    if dest.exists() or dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("choose a new output directory outside the publication")
    tools = Tools.find()
    engine = select(DESIGN.name, engine="spike-mx", design=DESIGN, tools=tools).engine
    binaries = engine.binaries(tools)
    pins = {key: sha256_file(binaries[role]) for key, role in (
        ("spike_sha256", "spike"), ("params_sha256", "gemmini-params"), ("extension_sha256", "extension"))}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temporary:
        root = Path(temporary) / "publication"
        copytree(source / "profiles", root / "profiles")
        for case in ("narrow", "square"):
            path = root / case
            copytree(source / case, path, ignore=ignore_patterns("cca-*", "*.log", "*.log.gz", "fast-checker*"))
            old = json.loads((path / "result.json").read_bytes())
            expected = json.loads((path / "checked-commands.json").read_bytes())
            elf = path / "declared-layout.elf"
            if sha256_file(elf) != expected["elf_sha256"] or expected["elf_sha256"] != old["checks"]["declared-layout"]["elf_sha256"]:
                raise ValueError(f"{case}: executable changed")
            command = engine.command(tools, elf.resolve())
            env = engine.env(Job(elf, path, DESIGN.name, None))
            with engine.hold():
                result = subprocess.run(command, env=env, cwd=path, capture_output=True, timeout=60, check=True)
                trace = subprocess.run([command[0], "--log-commits", *command[1:]], env=env, cwd=path,
                                       capture_output=True, timeout=60, check=True)
            log = result.stdout + result.stderr
            if b"C1 BF16 0, C1 0 codes 0 scales, C2 0 codes 0 scales" not in log.splitlines()[0]:
                raise ValueError(f"{case}: numerical mismatch")
            (path / "declared-layout.log").write_bytes(log)
            (path / "commit.log.gz").write_bytes(gzip.compress(trace.stderr, mtime=0))
            check = dict(elf_sha256=expected["elf_sha256"], passes=True, output=log.decode().splitlines(),
                         log="declared-layout.log")
            # Explicit observations of this historical evaluation harness. Never inferred by CCA.
            old["observed_outputs"] = {
                "c1_bf16_observed": dict(reference="c1_bf16", launch=0),
                "c1_scales": dict(reference="c1_scales_ref", launch=0),
                "c1_tiled": dict(reference="c1_codes_ref", launch=0),
                "c2_scales": dict(reference="c2_scales_ref", launch=1),
                "c2_tiled": dict(reference="c2_codes_ref", launch=1),
            }
            write_pretty_json(path / "result.json", old | pins | {"checks": {"declared-layout": check}})
            expected.pop("negative_checks", None)
            write_pretty_json(path / "checked-commands.json", expected | pins | {"trace_sha256": sha256_bytes(trace.stderr)})
            lift = api.lift(elf=elf, target=DESIGN, facts=facts, compile_dir=path,
                            entry="main", out=Path(temporary) / case, html=False, write_cursors_at_origin=True)
            print(case, len(lift["compiler"]["events"]), "events checked")
        root.rename(dest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "dest", "facts"):
        parser.add_argument(name, type=Path)
    replay(**vars(parser.parse_args()))
