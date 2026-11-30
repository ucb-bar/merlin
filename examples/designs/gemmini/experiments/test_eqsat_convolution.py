from pathlib import Path

import pytest

pytest.importorskip("m2m")
from eqsat_convolution import capture
from merlin.compiler.global_opt.padded_dot import transform
from merlin.contracts import load_design


def test_negative_convolution_domains(tmp_path):
    capture(tmp_path)
    design = load_design(Path(__file__).resolve().parents[1] / "spec")
    text = (tmp_path / "program.mlir").read_text()
    mapping, = design.software["mappings"]
    assert len(transform(design, text, mapping)[1]) == 1
    wrong = text.replace("arith.extsi", "arith.extui")
    assert wrong != text and not transform(design, wrong, mapping)[1]
