"""Execute the worked static session with a live, position-checked cache update."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_live_state_between_native_phases(tmp_path):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C11 compiler required")
    example = Path(__file__).resolve().parents[3] / "examples/compilation/static_state_session.py"
    source = tmp_path / "session.c"
    with source.open("w") as stream:
        subprocess.run([sys.executable, example], stdout=stream, check=True)
    # Two 16-byte prefill buffers and a 32-byte updated cache. Decode can reuse
    # the prefill storage for its score after the update consumes both buffers.
    assert "#define WORKSPACE_BYTES 64\n" in source.read_text()
    executable = tmp_path / "session"
    subprocess.run([cc, "-std=c11", "-O2", "-Wall", "-Werror", source, "-o", executable], check=True)
    subprocess.run([executable], check=True)
