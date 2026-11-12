#!/usr/bin/env python3
"""Fetch or verify one revision-pinned public ALOHA observation for pi0.5."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

MANIFEST = Path(__file__).with_name("pi05_public_observation.json")
DATASET_API = "https://huggingface.co/api/datasets/"
ROWS_API = "https://datasets-server.huggingface.co/rows"
GCS_MEDIA = "https://storage.googleapis.com/storage/v1/b/openpi-assets/o/"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _get(url: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        return response.read()


def fetch(manifest: dict, destination: Path, *, verify_only: bool) -> dict:
    if manifest["schema"] != "merlin.atlas_pi05_public_observation.v1":
        raise ValueError("unsupported observation manifest")
    if manifest["dataset"] != "physical-intelligence/aloha_pen_uncap_diverse":
        raise ValueError("unexpected dataset")
    revision = manifest["dataset_revision"]
    if not verify_only:
        metadata = json.loads(_get(DATASET_API + manifest["dataset"]))
        if metadata["sha"] != revision:
            raise ValueError("public dataset main revision moved; pinned row must be fetched from its revision")
        url = (
            ROWS_API + "?dataset=physical-intelligence%2Faloha_pen_uncap_diverse"
            "&config=default&split=train&offset=0&length=1"
        )
        rows = json.loads(_get(url))["rows"]
        if len(rows) != 1 or rows[0]["row_idx"] != manifest["row_index"]:
            raise ValueError("public dataset row differs from pinned row index")
        row = rows[0]["row"]
        image_urls = {}
        for image in manifest["images"]:
            key = "observation.images." + image["camera"]
            image_urls[image["camera"]] = row[key]["src"]
            if row[key]["src"].split("?", 1)[0] != image["cache_path"]:
                raise ValueError("public image path differs from pinned dataset revision")
        for key, value in row.items():
            if key.startswith("observation.images."):
                value["src"] = value["src"].split("?", 1)[0]
        digest = _sha(json.dumps(row, sort_keys=True, separators=(",", ":")).encode())
        if digest != manifest["row_sha256"] or row["observation.state"] != manifest["state"]:
            raise ValueError("public dataset row differs from pinned row bytes")
    destination.mkdir(parents=True, exist_ok=True)
    verified = []
    for image in manifest["images"]:
        if revision not in image["cache_path"]:
            raise ValueError("image URL does not contain the pinned dataset revision")
        target = destination / f"{image['camera']}.image"
        if not target.exists():
            if verify_only:
                raise FileNotFoundError(target)
            target.write_bytes(_get(image_urls[image["camera"]]))
        blob = target.read_bytes()
        if len(blob) != image["size"] or _sha(blob) != image["sha256"]:
            raise ValueError(f"public image differs from pinned digest: {target}")
        verified.append(image["camera"])
    asset = manifest["normalization_asset"]
    if not asset["name"].startswith("checkpoints/pi05_base/assets/trossen/"):
        raise ValueError("normalization asset is not pi0.5 trossen")
    target = destination / "trossen_norm_stats.json"
    if not target.exists():
        if verify_only:
            raise FileNotFoundError(target)
        url = GCS_MEDIA + quote(asset["name"], safe="") + "?alt=media&generation=" + asset["generation"]
        target.write_bytes(_get(url))
    blob = target.read_bytes()
    import google_crc32c

    crc = base64.b64encode(google_crc32c.value(blob).to_bytes(4, "big")).decode()
    if len(blob) != asset["size"] or _sha(blob) != asset["sha256"] or crc != asset["crc32c"]:
        raise ValueError("normalization asset differs from pinned object")
    return {
        "schema": "merlin.atlas_pi05_public_observation_receipt.v1",
        "manifest_sha256": _sha(MANIFEST.read_bytes()),
        "dataset_revision": revision,
        "row_index": manifest["row_index"],
        "verified_cameras": verified,
        "normalization_asset_verified": True,
        "model_execution": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.receipt.exists():
        parser.error("fresh receipt path required")
    manifest = json.loads(MANIFEST.read_text())
    receipt = fetch(manifest, args.destination, verify_only=args.verify_only)
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.receipt}")


if __name__ == "__main__":
    main()
