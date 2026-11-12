"""Portable, checksum-preserving paths from Nicolas's Atlas bringup receipts."""

import pytest

from merlin.capture.receipt_paths import decode, encode


def test_nested_roots_round_trip_keys_and_values(tmp_path):
    roots = {"data": tmp_path, "compiler": tmp_path / "compiler", "model": tmp_path / "model"}
    source = {
        str(tmp_path / "compiler" / "helper.py"): "a" * 64,
        "model_root": str(tmp_path / "model"),
        "launches": [{"record": str(tmp_path / "capture" / "record.json")}],
    }
    portable = encode(source, roots)
    assert portable["@compiler/helper.py"] == "a" * 64
    assert portable["model_root"] == "@model/."
    assert decode(portable, roots) == source


@pytest.mark.parametrize("member", ["@missing/file", "@data/../escape", "@data//absolute", "@data/a/./b", "@data/a\\b"])
def test_decode_refuses_unknown_or_unsafe_members(tmp_path, member):
    with pytest.raises(ValueError, match="receipt root or member"):
        decode({"pin": member}, {"data": tmp_path})


def test_legacy_relocation_does_not_change_digest(tmp_path):
    payload = {"/original/helper.py": "b" * 64}
    observed = decode(payload, {}, [("/original", tmp_path)])
    assert observed == {str(tmp_path / "helper.py"): "b" * 64}
    assert payload == {"/original/helper.py": "b" * 64}


def test_encoded_keys_refuse_collisions(tmp_path):
    with pytest.raises(ValueError, match="collides"):
        encode({str(tmp_path / "a"): 1, "@data/a": 2}, {"data": tmp_path})
    with pytest.raises(ValueError, match="collides"):
        decode({"@data/a": 1, str(tmp_path / "a"): 2}, {"data": tmp_path})


def test_roots_and_absolute_paths_refuse_parent_traversal(tmp_path):
    with pytest.raises(ValueError, match="root must be"):
        encode({}, {"data": tmp_path / ".." / "other"})
    with pytest.raises(ValueError, match="root must be"):
        decode({"/old/../secret": "x"}, {}, [("/old", tmp_path)])
