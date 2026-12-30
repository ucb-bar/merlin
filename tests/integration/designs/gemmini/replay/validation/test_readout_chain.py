"""Capture an observed scale, lower through model2MLIR, and replay the concrete ISA binding."""

import copy
import os
from pathlib import Path

import pytest

from merlin.compiler.discovery import discover
from merlin.compiler.discovery.certificate import PROOFS, check_certificate
from merlin.compiler.discovery.readout_chain import (
    readout_graph,
    readout_terms,
    readout_witness,
)
from merlin.contracts import load_design
from tests.assertions import raises


@pytest.fixture(scope="module")
def capture():
    torch = pytest.importorskip("torch")
    m2m = pytest.importorskip("m2m.api")
    observer = pytest.importorskip("torchao.quantization.pt2e.observer").MinMaxObserver(
        dtype=torch.qint8, qscheme=torch.per_tensor_symmetric)
    observer(torch.tensor([-0.61, 1.22]))
    scale, _ = observer.calculate_qparams()
    literal = scale.item()

    class Exit(torch.nn.Module):
        def forward(self, x, y):
            acc = torch.mm(x.int(), y.int()).relu()
            return (acc.float() * literal).round().clamp(-128, 127).to(torch.int8)

    values = torch.arange(12, dtype=torch.int8).reshape(3, 4)
    args = (values, values.T.contiguous())
    program = m2m.convert(torch.export.export(Exit(), args), args)
    design = load_design(Path(__file__).resolve().parents[6] / "examples/designs/gemmini/spec")
    region = next(r for r in discover(design, program.mlir_text)["regions"] if "relu" in r["parameters"])
    witness = readout_witness(design, region)
    assert witness["scale"] == literal
    return design, region, witness


def test_capture_compares_pre_relu_with_encoded_post_relu(capture):
    design, region, witness = capture
    assert witness["scale_field"]["registers"] == witness["relu_field"]["registers"]
    assert witness["source_stages"][0]["op"] == "rne"
    graph = readout_graph(witness)
    graph.verify()
    instructions = [op.name for op in graph.walk()]
    assert instructions.count("arith.maxsi") == 2
    assert instructions.count("arith.sitofp") == instructions.count("arith.fptosi") == 2
    assert "arith.bitcast" in instructions and "equivalence.class" in instructions
    negative = copy.deepcopy(region)
    negative["parameters"]["scale"] *= -1
    with raises(ValueError, contains="nonnegative scale"):
        readout_witness(design, negative)
    replaced = copy.deepcopy(region)
    stages = replaced["derivation"]["readout"]["source_stages"]
    stages[:] = [("arith.maximumf", -128.0), ("round_even", None), ("arith.minimumf", 127.0),
                 ("arith.maximumf", -127.75)]
    with raises(ValueError, contains="signed-byte saturation"):
        readout_witness(design, replaced)


def test_lean_matches_framework_bytes_and_rejects_changed_command(capture, tmp_path):
    project = os.environ.get("MERLIN_LEAN_PROJECT")
    if not project:
        pytest.skip("set MERLIN_LEAN_PROJECT and optionally MERLIN_LAKE for Lean kernel replay")
    torch = pytest.importorskip("torch")
    _, _, witness = capture
    scale = witness["scale"]
    accs = torch.tensor([-(2**31), -2**24 - 1, -20000, -53, -1, 0, 1, 53,
                         20000, 2**24 + 1, 2**31 - 1], dtype=torch.int32)
    expected = (accs.float() * scale).round().clamp(-128, 127).to(torch.int8)
    terms = readout_terms(witness, "calibrated")
    fn = witness["scale_field"]
    ctrl = witness["control_field"]
    args = (fn["registers"][fn["register"]], fn["offset"], ctrl["registers"][ctrl["register"]],
            ctrl["offset"], ctrl["width"], ctrl["value"])
    machine = "Merlin.EqSat.ReadoutChain.machine"
    for i, (acc, byte) in enumerate(zip(accs.tolist(), expected.tolist(), strict=True)):
        terms += (f"\ntheorem framework{i} : {machine} (BitVec.ofInt 32 ({acc})) "
                  f"{' '.join(map(str, args))} = some (BitVec.ofInt 8 ({byte})) := by decide\n"
                  f"#print axioms framework{i}")
    prefix = (PROOFS / "MerlinEqSat.lean").read_text() + (PROOFS / "ReadoutChain.lean").read_text().removeprefix(
        "import MerlinEqSat")
    path = tmp_path / "Certificate.lean"
    path.write_text(prefix + "\nnamespace Merlin.Replay\n" + terms + "\nend Merlin.Replay\n")
    lake = os.environ.get("MERLIN_LAKE", "lake")
    assert check_certificate(path, Path(project), lake)["status"] == "kernel_checked"
    changed = copy.deepcopy(witness)
    fld = changed["scale_field"]
    fld["registers"][fld["register"]] ^= 1 << fld["offset"]
    path.write_text(prefix + "\nnamespace Merlin.Replay\n" + readout_terms(changed, "mutated") + "\nend Merlin.Replay\n")
    with raises(ValueError, alternatives=('unexpected Lean axioms', 'certificate failed')):
        check_certificate(path, Path(project), lake)
