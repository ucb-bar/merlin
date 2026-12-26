"""A catalog must never silently accept an unpinned or mislocated binary."""
import hashlib

import pytest

from merlin.tools.cca.experts import prepare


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
