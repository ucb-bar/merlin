import json

from tests.assertions import raises

from merlin.compiler.semantic.target_binding import verify_native_publication
from merlin.infra.artifacts import file_sha256


def test_native_publication_binds_source_and_compiled_bytes(tmp_path):
    program = tmp_path / "program.bin"
    program.write_bytes(b"compiled instructions")
    plan = tmp_path / "execution_plan.json"
    plan.write_text('{"entry":0}\n')
    source = tmp_path / "lowered.mlir"
    source.write_text("builtin.module {}\n")
    identity = {
        "engine": "test",
        "request_digest": "source",
        "target_identity": "device",
    }
    manifest = {
        **identity,
        "artifact_kind": "program",
        "binary_sha256": file_sha256(program),
        "execution_plan_sha256": file_sha256(plan),
        "stage_artifacts": {source.name: file_sha256(source)},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    verify_native_publication(tmp_path, manifest, **identity)

    with raises(ValueError, contains="artifact identity differs"):
        verify_native_publication(
            tmp_path, manifest, **(identity | {"request_digest": "other"})
        )
    program.write_bytes(b"changed instructions")
    with raises(ValueError, contains="binary differs"):
        verify_native_publication(tmp_path, manifest, **identity)

    source.rename(tmp_path / "original.mlir")
    source.symlink_to(tmp_path / "original.mlir")
    with raises(ValueError, contains="artifact changed"):
        verify_native_publication(tmp_path, manifest, **identity)
