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


def test_sign_equivalence_is_checked_before_publication(tmp_path, monkeypatch):
    from merlin.contracts.numerics.declarations import BF16_LUT

    cache = tmp_path / "cache"
    monkeypatch.setenv("MERLIN_NUMERICS_DIR", str(cache))
    data = bytearray(2 << 16)
    data[-1] = 1
    digest = sha256(data).hexdigest()
    (tmp_path / "source").write_bytes(data)
    tables = BF16_LUT.references(sign_insensitive=("magnitude",), magnitude=digest)
    design = SimpleNamespace(numerics={"elementwise": tables})
    with pytest.raises(ValueError, match="sign bit"):
        import_numerics(design, tmp_path)
    assert not cache.exists()


def test_bundled_table_round_trip(tmp_path, monkeypatch):
    from merlin.contracts import authored
    from merlin.contracts.io import load_design

    monkeypatch.setenv("MERLIN_NUMERICS_DIR", str(tmp_path / "empty"))
    design = load_design("examples/designs/atlas/spec")
    rows = [r for r in design.numerics["elementwise"].values() if r["rounding"] == "table"]
    assert len(rows) == 10
    for row in rows:
        assert sha256(reference_table(row)).hexdigest() == row["sha256"]
    assert not (tmp_path / "empty").exists()

    root = tmp_path / "new_design"
    spec = root / "spec"
    spec.mkdir(parents=True)
    (spec / "isa_encoding.py").touch()
    monkeypatch.setattr(authored, "_DESIGNS", tmp_path)
    source = tmp_path / "raw"
    source.mkdir()
    data = bytes(range(256)) * 512
    (source / "input").write_bytes(data)
    rule = unary_reference("example", sha256(data).hexdigest())
    example = SimpleNamespace(numerics={"elementwise": {"example": rule}})
    bundle = root / "provenance/tables"
    assert import_numerics(example, source, bundle=bundle) == 1
    assert reference_table(rule) == data
    assert import_numerics(example, bundle) == 1
    path, = bundle.iterdir()
    path.write_bytes(path.read_bytes()[:-2])
    assert reference_table(rule) == data  # cache hit
    monkeypatch.setenv("MERLIN_NUMERICS_DIR", str(tmp_path / "fresh"))
    with pytest.raises(ValueError, match="compressed unary reference"):
        reference_table(rule)
