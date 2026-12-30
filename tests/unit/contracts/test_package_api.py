"""The installed contract API is also used by standalone out-of-tree consumers."""

import subprocess
import sys
from importlib import import_module


def test_the_isa_package_exports_the_encoder():
    assert import_module("merlin.contracts.isa").encode is import_module("merlin.contracts.isa.encoding").encode


def test_reading_contracts_does_not_load_optional_dependencies():
    subprocess.run([sys.executable, "-c", """
import sys
from merlin.contracts import Design, load_design
from merlin.contracts.dialects.machine import isa_digest
assert not {'xdsl', 'numpy', 'torch', 'merlin.compiler'} & sys.modules.keys()
"""], check=True)
