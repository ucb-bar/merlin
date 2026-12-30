import json
import shutil
from pathlib import Path

import pytest

from merlin.infra.artifacts import file_sha256

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "frontend"


@pytest.fixture
def bundle_copy(tmp_path):
    """A writable copy of a fixture bundle, and a helper that edits a program file in place
    and records its new hash (so the edit is admitted by hashing and must fail a rule)."""

    def make(fmt: str):
        root = tmp_path / fmt
        shutil.copytree(FIXTURES / fmt, root)

        def rewrite(file: str, change, *, rehash: bool = True) -> None:
            path = root / "programs" / "forward" / file
            path.write_text(change(path.read_text()))
            if rehash:
                manifest = json.loads((root / "bundle.json").read_text())
                manifest["programs"][0]["files"][file]["sha256"] = file_sha256(path)
                (root / "bundle.json").write_text(json.dumps(manifest))

        return root, rewrite

    return make
