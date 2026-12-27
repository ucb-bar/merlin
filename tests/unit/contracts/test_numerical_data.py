"""Portable test of content-addressed numerical data, with no simulator dependency."""

from hashlib import sha256
from types import SimpleNamespace

import pytest

from merlin.contracts.numerics.declarations import unary_reference
from merlin.contracts.numerics.elementwise import import_numerics, reference_table


def test_unary_data_is_optional_until_evaluation_and_always_verified(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setenv("MERLIN_NUMERICS_DIR", str(cache / "numerics"))
    data = bytes(range(256)) * 512
    digest = sha256(data).hexdigest()
    rule = unary_reference("identity", digest)
    design = SimpleNamespace(numerics={"elementwise": {"identity": rule}})
    with pytest.raises(ValueError, match="missing unary reference"):
        reference_table(rule)
    (tmp_path / "identity.bin").write_bytes(bytes(len(data)))
    with pytest.raises(ValueError, match="missing or incorrect"):
        import_numerics(design, tmp_path)
    (tmp_path / "arbitrary-name").write_bytes(data)
    assert import_numerics(design, tmp_path) == 1
    assert reference_table(rule) == data
    (cache / "numerics" / digest).write_bytes(data[:-1] + b"x")
    with pytest.raises(ValueError, match="digest mismatch"):
        reference_table(rule)
