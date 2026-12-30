"""A catalog must never silently accept an unpinned or mislocated binary."""
import hashlib
import json
import subprocess

import pytest

from merlin.tools.cca.experts import export_sources, prepare


def test_check_collection_before_lifting(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    elf = bundle / "test.elf"
    elf.write_bytes(b"pinned")
    row = {"elf": elf.name, "elf_sha256": hashlib.sha256(elf.read_bytes()).hexdigest()}
    pins = {"bundle": ".", "variants": {"projection": row}}

    def verify():
        return prepare(None, pins, bundle, None, tmp_path / "verified", [], verify_only=True)

    assert verify().is_file()
    elf.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest differs"):
        verify()
    row["elf"] = "../external.elf"
    with pytest.raises(ValueError, match="invalid collection path"):
        verify()


def test_local_paths_cannot_change_pins_or_escape_bundle(tmp_path):
    elf = tmp_path / "private.elf"
    elf.write_bytes(b"pinned")
    row = {"elf": "entry.elf", "elf_sha256": hashlib.sha256(elf.read_bytes()).hexdigest()}
    pins = {"bundle": ".", "variants": {"projection": row}}

    def verify(name):
        return prepare(None, pins, tmp_path, None, tmp_path / "verified", [],
                       verify_only=True, locations={"entry.elf": name})

    assert verify(elf.name).is_file()
    with pytest.raises(ValueError, match="invalid collection path"):
        verify("../private.elf")
    elf.write_bytes(b"different")
    with pytest.raises(ValueError, match="digest differs"):
        verify(elf.name)


def test_source_collection_reads_pinned_files_and_license(tmp_path):
    repo = tmp_path / "sources"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()

    git("init", "-q")
    (repo / "LICENSE").write_bytes(b"license")
    (repo / "src").mkdir()
    kernel = repo / "src/example.S"
    kernel.write_text("ret")
    (repo / "src/tiled").mkdir()
    (repo / "src/tiled/example.S").write_text("tiled")
    (repo / "src/tiled/compute-2.c").write_text("body")
    git("add", "src", "LICENSE")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "snapshot")
    kernel.write_text("uncommitted edit")
    pins = dict(schema="merlin.cca_sources.v1", revision=git("rev-parse", "HEAD"),
                source_directory="src", pattern="*.S", license_file="LICENSE",
                license_sha256=hashlib.sha256(b"license").hexdigest())
    manifest = tmp_path / "collection.json"
    manifest.write_text(json.dumps(pins))
    out = tmp_path / "inventory"
    export_sources(manifest, repo, out)
    assert (out / "example.S").read_text() == "ret"
    assert (out / "LICENSE").read_bytes() == b"license"
    manifest.write_text(json.dumps(dict(pins, license_sha256="0" * 64)))
    with pytest.raises(ValueError, match="license differs"):
        export_sources(manifest, repo, tmp_path / "invalid")

    pins.pop("pattern")
    pins.update(recursive=True, patterns=["*.S", "*.c"])
    manifest.write_text(json.dumps(pins))
    out = tmp_path / "nested"
    export_sources(manifest, repo, out)
    assert (out / "example.S").read_text() == "ret"
    assert (out / "tiled/example.S").read_text() == "tiled"
    assert (out / "tiled/compute-2.c").read_text() == "body"
    manifest.write_text(json.dumps({**pins, "patterns": ["../*.c"]}))
    with pytest.raises(ValueError, match="local file pattern"):
        export_sources(manifest, repo, tmp_path / "invalid")
