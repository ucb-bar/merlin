"""Layout passes leave every value unchanged on normalized fixture programs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from merlin.compiler.frontend import ir, open_bundle, prepare
from merlin.compiler.global_opt.layout import propagation
from merlin.compiler.normalize import normalize
from merlin.compiler.normalize.check import _arguments
from merlin.verification import reference

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "frontend"


def _propagate(module, pointwise_only):
    return propagation.rewrite_module(module, pointwise_only=pointwise_only).requested


@pytest.mark.parametrize("name", ["fp32", "attention-int8"])
@pytest.mark.parametrize("pointwise_only", [False, True])
def test_layout_rewrites_are_exact(name, pointwise_only):
    bundle = open_bundle(FIXTURES / name)
    for program in prepare(bundle):
        normalized = normalize(program)
        arguments = normalized.bind(_arguments(bundle.path, program.name))
        module = ir.parse(normalized.text)
        assert _propagate(module, pointwise_only) > 0
        module.verify()
        before = reference.evaluate(reference.parse(normalized.text), arguments)
        after = reference.evaluate(reference.parse(ir.print_generic(module)), arguments)
        assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))
