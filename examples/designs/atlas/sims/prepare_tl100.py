"""Verify the shared TL100 archive and stage the pinned FireSim driver, smoke ELFs and PMU headers."""

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from merlin.common.digest import is_sha256

PROFILE = Path(__file__).with_name("fpga-sim.json")
PREFIX = "share-rpmu-tl100/"
CHUNK_BYTES = 4 << 20


def members(archive):
    found = {}
    for entry in archive:
        path = PurePosixPath(entry.name)
        if entry.isdir() and entry.name == PREFIX.rstrip("/"):
            continue
        if not entry.name.startswith(PREFIX) or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"unexpected archive path {entry.name!r}")
        if entry.isdir():
            continue
        name = entry.name.removeprefix(PREFIX)
        if not entry.isfile() or name in found:
            raise ValueError(f"non-regular or duplicate archive member {name!r}")
        found[name] = entry
    return found


def prepare(source, out, *, manager_driver=None):
    profile = next(row for row in json.loads(PROFILE.read_text())["options"] if row["name"] == "firesim-atlas-tl100")
    from merlin.oot.engines.declarations import configured

    for section in ("build", "run", "remote"):  # the host's image ids and launch command: MERLIN_EXT_ATLAS_TL100_*
        profile[section] = {key: configured(value, PROFILE.parent.parent, f"{PROFILE.name} {section}.{key}")
                            for key, value in profile[section].items()}
    build = profile["build"]
    pinned = build["bundle_sha256"]
    out = out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".tl100-") as scratch:
        staging = Path(scratch) / "verified"
        staging.mkdir()
        with tarfile.open(source, "r:*") as archive:
            entries = members(archive)
            with archive.extractfile(entries["SHA256SUMS"]) as manifest:
                listed = {}
                for line in manifest.read().decode().splitlines():
                    digest, name = line.split(maxsplit=1)
                    name = name.lstrip("*").removeprefix("./")
                    if not is_sha256(digest) or name in listed or name not in entries:
                        raise ValueError(f"invalid checksum entry {line!r}")
                    listed[name] = digest
            for name, digest in (listed | pinned).items():
                with archive.extractfile(entries[name]) as stream:
                    sha256 = hashlib.sha256()
                    for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
                        sha256.update(chunk)
                    actual = sha256.hexdigest()
                if actual != digest or name in listed and actual != listed[name]:
                    raise ValueError(f"checksum mismatch for {name}")
                if name in pinned:
                    destination = staging / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(entries[name]) as stream, destination.open("wb") as target:
                        shutil.copyfileobj(stream, target, CHUNK_BYTES)
        image, = json.loads((staging / "afi/AGFI_INFO").read_text())["FpgaImages"]
        expected = (build["afi"], profile["remote"]["agfi"], profile["remote"]["hw_config"])
        if tuple(image[key] for key in ("FpgaImageId", "FpgaImageGlobalId", "Name")) != expected:
            raise ValueError("image metadata does not match the pinned profile")
        hwdb = {expected[2]: {"agfi": expected[1], "deploy_quintuplet_override": build["deploy_quintuplet"],
                              "driver_tar": str(manager_driver or out / build["driver_tar"]),
                              "custom_runtime_config": None}}
        # JSON is valid YAML and avoids a dependency on the manager-side YAML library.
        (staging / "config_hwdb.yaml").write_text(json.dumps(hwdb, indent=2) + "\n")
        (staging / "platform.json").write_text(json.dumps(profile, indent=2) + "\n")
        (staging / "verified.json").write_text(json.dumps({"source": str(source.resolve()),
            "archive_checksums": len(listed), "stage_checksums": pinned}, indent=2) + "\n")
        os.rename(staging, out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--manager-driver", help="Path or URI for the verified driver on the manager")
    args = cli.parse_args()
    prepare(args.archive, args.out, manager_driver=args.manager_driver)


if __name__ == "__main__":
    main()
