#!/usr/bin/env python3
"""Fetch or verify the generation-pinned public pi0.5 Orbax checkpoint.

This fetches checkpoint bytes only. It does not restore JAX arrays, convert
weights to PyTorch, calibrate Atlas scales, or execute the model.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
from pathlib import Path
from urllib.parse import quote

MANIFEST = Path(__file__).with_name("pi05_checkpoint_manifest.json")
PREFIX = "checkpoints/pi05_base/params/"
MEDIA = "https://storage.googleapis.com/storage/v1/b/openpi-assets/o/"


def _check(path: Path, row: dict) -> None:
    import google_crc32c

    expected_size = int(row["size"])
    if path.stat().st_size != expected_size:
        raise ValueError(f"{path}: size differs from pinned checkpoint object")
    crc = google_crc32c.Checksum()
    md5 = hashlib.md5(usedforsecurity=False) if "md5Hash" in row else None
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            crc.update(chunk)
            if md5 is not None:
                md5.update(chunk)
    if base64.b64encode(crc.digest()).decode() != row["crc32c"]:
        raise ValueError(f"{path}: CRC32C differs from pinned checkpoint object")
    if md5 is not None and base64.b64encode(md5.digest()).decode() != row["md5Hash"]:
        raise ValueError(f"{path}: MD5 differs from pinned checkpoint object")


def fetch(manifest: dict, destination: Path, *, verify_only: bool, metadata_only: bool) -> dict:
    if manifest["schema"] != "merlin.atlas_public_checkpoint_objects.v1":
        raise ValueError("unsupported checkpoint object manifest")
    if manifest["source"] != "gs://openpi-assets/checkpoints/pi05_base/params":
        raise ValueError("checkpoint source differs from expected public bucket")
    rows = manifest["objects"]
    if len(rows) != 20 or len({row["name"] for row in rows}) != len(rows):
        raise ValueError("incomplete or duplicate checkpoint object manifest")
    selected = [row for row in rows if not metadata_only or "/d/" not in row["name"]]
    verified = []
    for row in selected:
        name = row["name"]
        if not name.startswith(PREFIX) or not name.removeprefix(PREFIX):
            raise ValueError(f"unexpected checkpoint object name: {name}")
        relative = Path(name.removeprefix(PREFIX))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe checkpoint object path: {name}")
        target = destination / relative
        if not target.exists():
            if verify_only:
                raise FileNotFoundError(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".partial")
            url = MEDIA + quote(name, safe="") + "?alt=media&generation=" + str(row["generation"])
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--retry",
                    "5",
                    "--retry-all-errors",
                    "--continue-at",
                    "-",
                    "--output",
                    str(partial),
                    url,
                ],
                check=True,
            )
            _check(partial, row)
            partial.rename(target)
        _check(target, row)
        verified.append(name)
        print(f"verified {name} ({row['size']} bytes)", flush=True)
    return {
        "schema": "merlin.atlas_public_checkpoint_verification.v1",
        "source_manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "verified_objects": verified,
        "verified_bytes": sum(int(row["size"]) for row in selected),
        "complete": not metadata_only,
        "weights_restored": False,
        "model_executed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if args.receipt.exists():
        parser.error("fresh receipt path required")
    manifest = json.loads(MANIFEST.read_text())
    receipt = fetch(
        manifest,
        args.destination.resolve(),
        verify_only=args.verify_only,
        metadata_only=args.metadata_only,
    )
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.receipt}")


if __name__ == "__main__":
    main()
