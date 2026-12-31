"""Publication is a data-only operation on explicitly chosen roots."""

import json
import struct
from pathlib import Path

import pytest

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.interface.tiles import tile_program
from merlin.compiler.lower.host_issue import HostIssue
from merlin.contracts import load_design
from merlin.contracts.isa.issue import NoCommand
from merlin.oot.artifacts import export
from merlin.runtime.program import flat_image
from merlin.tools.cca.placed import publish

from tests.fixtures.tiles import tile_mappings

ROOT = Path(__file__).resolve().parents[3]


def test_host_encoding_uses_physical_order_and_rejects_undeclared_effects():
    def port(name, offset):
        return dict(field=name, offset=offset, width=5, access="read", span=1, register_file="host_gpr")

    mode = dict(width=32, register_operands=[port("second", 20), port("first", 15)])
    assert HostIssue.bind(mode, 0x0b, ["second", "first"], [12, 13]).sources == (13, 12)
    with pytest.raises(NoCommand):
        HostIssue.bind(mode, 0x0b | (1 << 15), ["first", "second"], [0, 1])
    mode["register_operands"][0]["access"] = "write"
    with pytest.raises(NoCommand):
        HostIssue.bind(mode, 0x0b, ["first", "second"], [0, 1])


@pytest.mark.parametrize("wide", [True, False])
def test_program_preserves_gaps_and_bss(wide):
    base = 0x1000
    ident = b"\x7fELF" + bytes([2 if wide else 1, 1, 1])
    head = struct.pack("<16sHHIQQQIHHHHHH" if wide else "<16sHHIIIIIHHHHHH",
                       ident, 2, 243, 1, base, 64, 0, 0, 64, 56 if wide else 32, 2, 0, 0, 0)

    def segment(position, address):
        if wide:
            return struct.pack("<IIQQQQQQ", 1, 5, position, address, address, 2, 7, 1)
        return struct.pack("<IIIIIIII", 1, position, address, address, 2, 7, 5, 1)

    def elf(address):
        return (head.ljust(64, b"\0") + segment(200, base) + segment(202, address)).ljust(200, b"\0") + b"ABCD"

    code, mapping = flat_image(elf(base + 10))
    assert code == b"AB" + bytes(8) + b"CD"
    assert mapping["entry"] == base and mapping["segments"][1]["zero_fill"] == 5
    for invalid in (elf(base + 4), elf(base + (1 << 30)), elf(base + 10)[:-1], b"truncated"):
        with pytest.raises(ValueError):
            flat_image(invalid)


@pytest.mark.parametrize(("design", "mapping"), tuple(tile_mappings()))
def test_placed_program_and_artifacts(design, mapping, tmp_path):
    source = tmp_path / "input.mlir"
    source.write_text(tile_program(design, mapping, seeded=False, outlined=True))
    cca = tmp_path / "cca"
    record = publish(cca, source, [design])
    assert record["dispatches"][0]["mapping"] == mapping
    assert not record["physical_storage_checked"]
    out = tmp_path / "compilation"
    receipt = export(out, placed=source, cca=cca)
    stages = json.loads(receipt.read_text())["stages"]
    assert len(stages) == 13 and stages[9]["status"] == "present"
    assert stages[11]["status"] == "unavailable"
    for stage in stages:
        for row in stage["files"]:
            assert sha256_file(out / row["path"]) == row["sha256"]
    with pytest.raises(ValueError, match="fresh"):
        export(out, placed=source, cca=cca)
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="digest"):
        export(tmp_path / "wrong", placed=source, cca=cca)
    assert not (tmp_path / "wrong").exists()


def test_compile_record_cannot_publish_foreign_files(tmp_path):
    compile_dir = tmp_path / "build"
    compile_dir.mkdir()
    (tmp_path / "foreign").write_text("contents")
    (compile_dir / "escape").symlink_to(tmp_path / "foreign")
    for name in ("escape", "../foreign", str(tmp_path / "foreign")):
        write_pretty_json(compile_dir / "compile.json", dict(passes=[], stages=[dict(level="tile", ir=name)]))
        with pytest.raises(ValueError, match="inside"):
            export(tmp_path / "out", build=compile_dir)
        assert not (tmp_path / "out").exists()


def test_rv64_harness_binds_the_captured_weights_and_refuses_changed_layouts(tmp_path):
    import numpy as np

    from merlin.api import load_bundle
    from merlin.compiler.pipeline import lower, write
    from merlin.oot.grading.run import _interface_inputs
    from merlin.oot.repository.manifest import PLACED, parse
    from merlin.oot.repository.scaffold import manifest_for
    from merlin.verification.numerical import load_program

    capture = load_bundle(ROOT / "tests/fixtures/frontend/int8")
    design = load_design(ROOT / "examples/designs/gemmini/spec")
    backend = parse(manifest_for("gemmini", "xdsl", ["tile", "isa"], input=PLACED))
    result, = lower(capture, [design])
    write([result], tmp_path)
    path = tmp_path / result.name / "interface.mlir"
    source = load_program(capture.path, result.name, io_only=True).arguments
    actual = _interface_inputs(capture, result.name, path, path.read_text(), source, design, backend)
    receipt = path.with_name("lowering.json")
    lowering = json.loads(receipt.read_bytes())
    layout = lowering["normalized"]["weight_layouts"][0]
    index = layout["argument"]
    np.testing.assert_array_equal(actual[index], source[index].transpose(layout["permutation"]))
    layout["permutation"].reverse()
    write_pretty_json(receipt, lowering)
    with pytest.raises(ValueError, match="weight layouts"):
        _interface_inputs(capture, result.name, path, path.read_text(), source, design, backend)


def test_changed_program_or_unrelated_measurement_cannot_be_published(tmp_path):
    from merlin.oot.artifacts import Snapshots

    source = tmp_path / "run"
    source.mkdir()
    elf, numerical = source / "program.elf", source / "verification.json"
    elf.write_bytes(b"example")
    publication = Snapshots(tmp_path)
    write_pretty_json(numerical, {"elf_sha256": "0" * 64})
    with pytest.raises(ValueError, match="does not refer"):
        publication.verify(elf, dict(numerical=numerical, reconciliation=None))
    (source / "executed-command-schedule.json").write_text('{"exact_match":false}')
    with pytest.raises(ValueError, match="command match"):
        publication.executed(source, sha256_file(elf), None)


def test_flat_reset_contains_no_loadable_payload_and_rejects_invalid_ranges():
    from merlin.runtime.flat import _mailboxes, _validate

    base = 0x400000
    symbols = {"tohost": base + 8, "fromhost": base + 16}
    layout = dict(base=base, bits=64, machine=243, entry=base, htif=symbols, segments=[
        dict(address=base, offset=0, bytes=4, zero_fill=0, flags=5),
        dict(address=base + 8, offset=8, bytes=8, zero_fill=8, flags=6)])
    data = b"CODE" + bytes(12)
    assert _validate(data, layout) == base + 24
    reset = _mailboxes(base, symbols)
    assert struct.unpack_from("<H", reset, 56)[0] == 0
    for fields in ({"entry": base + 8}, {"htif": {}}, {"bits": 32},
                   {"htif": dict(symbols, fromhost=base + 24)}):
        with pytest.raises(ValueError):
            _validate(data, layout | fields)
    with pytest.raises(ValueError, match="padding"):
        _validate(b"CODEoops" + bytes(8), layout)


def test_run_flat_refuses_changed_bytes_before_loading_an_engine(tmp_path):
    from merlin.runtime.flat import replay
    from merlin.runtime.program import SCHEMA

    abi = tmp_path / "abi.json"
    abi.write_text("{}")
    write_pretty_json(tmp_path / "program.json", dict(schema=SCHEMA, execution="host", format="flat",
                      abi_sha256=sha256_file(abi), load_map_sha256=sha256_file(abi), binary_sha256="0" * 64))
    (tmp_path / "load-map.json").write_text("{}")
    (tmp_path / "program.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed program.bin"):
        replay(tmp_path, "other", tmp_path / "replay")
    assert not (tmp_path / "replay").exists()
