"""The installed contract API is also used by standalone out-of-tree consumers."""

import subprocess
import sys
from importlib import import_module

import pytest


@pytest.mark.parametrize("old,new,symbol", [
    ("arithmetic", "numerics.arithmetic", "ScalarEvaluator"),
    ("equivalence", "numerics.equivalence", "prove_equation"),
    ("readout", "numerics.readout", "recipe"),
    ("quant_formats", "numerics.formats", "mapping_formats"),
    ("quant_proof", "numerics.proof", "floating_recipe"),
    ("isa", "isa.encoding", "encode"),
    ("forbidden", "isa.policy", "ForbiddenInstruction"),
    ("stream", "isa.stream", "verify_stream"),
    ("hardware_facts", "hardware.facts", "FactDisagreement"),
    ("traits", "hardware.traits", "Traits"),
    ("machine", "dialects.machine", "generate_machine"),
    ("machine_check", "dialects.machine_check", "check"),
    ("tile_runner", "dialects.tile_runner", "run"),
    ("virtual", "dialects.virtual", "VirtualTileSignature"),
])
def test_flat_import_reexports_the_same_object(old, new, symbol):
    legacy = import_module(f"merlin.contracts.{old}")
    canonical = import_module(f"merlin.contracts.{new}")
    assert getattr(legacy, symbol) is getattr(canonical, symbol)


def test_reading_contracts_does_not_load_optional_dependencies():
    subprocess.run([sys.executable, "-c", """
import sys
from merlin.contracts import Design, load_design
from merlin.contracts.machine import isa_digest
assert not {'xdsl', 'numpy', 'torch', 'merlin.compiler'} & sys.modules.keys()
"""], check=True)
