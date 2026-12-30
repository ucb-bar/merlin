"""Rebuild placement under the archived admission policy and check both recorded tile stages."""

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from merlin.common.digest import sha256_file
from merlin.compiler.pipeline import lower
from merlin.contracts import load_design
from merlin.contracts.numerics.readout import evaluate
from merlin.oot.placement import PlacedProgram, _check_products
from merlin.oot.repository import forms, manifest


def _stage(root, name, expected):
    stage = root / "current-spec" / name / "phase-0/compile/ir/2-tile.mlir"
    assert sha256_file(stage) == expected
    # This exact revision stores one escaped JSON plan per dispatch in a flat tile stage.
    return [json.loads(value.replace(r"\22", '"'))["dispatch"]
            for value in re.findall(r'plan = "(.*?)"', stage.read_text())]


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_READOUT"), reason="set MERLIN_TEST_READOUT to the saved experiment directory and MERLIN_TEST_READOUT_BUNDLE to its "
                    "integer model bundle (not distributed with the repository)")
def test_all_window_contracts_after_serialization():
    root = Path(os.environ["MERLIN_TEST_READOUT"])
    bundle = Path(os.environ["MERLIN_TEST_READOUT_BUNDLE"])
    repo = root / "combined"
    plan_path = repo / "global-opt/plan.json"
    assert sha256_file(plan_path) == "bef0523db165b1e07c0ead9e3a59ade35b565d4581947d0133554aa2bfd4bc06"
    assert sha256_file(repo / "merlin-oot.json") == "49233cafff3684c88aa882e1232d16f85e74d1ad5a1b0fccb9e4474effe08192"
    assert sha256_file(bundle / "bundle.json") == "51f50a713e23db19603a5c798ccc3f8e72e45f616471d9a7f6d98e42f6e5188e"
    complete = _stage(root, "resnet-fixed", "e563f7ea4cfcf79214fdfbc34dfe7b5c7574c0f9d38d7a99bf30d7ffa17f20d0")
    incomplete = _stage(root, "resnet", "b3060091c036db5e62a96e5896cf16e72542e87f5d38b91c963d9af6e6917423")
    design = load_design("examples/designs/gemmini/spec")
    admitted = manifest.load(repo)
    phase, = lower(bundle, [design], json.loads(plan_path.read_text()), check_level="final", outlined=True,
                   tile_mappings=admitted.tile_mappings, supports_region=lambda r: forms.supports_region(admitted, r))
    final = phase.record["check"]["final"]
    assert final["ok"] and final["outputs_bit_exact"] == [True]
    assert final["conversions_compared"] == 2 and not final["differing_conversions"]
    program = PlacedProgram(phase.text, design)
    program.verify_contracts(complete)
    with pytest.raises(ValueError, match="dispatch 0"):
        program.verify_contracts(incomplete)
    assert len(program.dispatches) == 54
    rectified = windows = 0
    for placed, expected, original in zip(program.dispatches, complete, incomplete, strict=True):
        if not placed.schedule:
            assert original == expected
            continue
        windows += 1
        _check_products(placed, expected)
        with pytest.raises(ValueError, match="complete projection"):
            _check_products(placed, original)
        projection, = expected["projections"]
        rectified += projection["relu"]
        assert projection["bias"] == 2 and projection["scale"]["columns"] == 16
        for key, value in (("scale", None), ("bias", None), ("relu", not projection["relu"])):
            with pytest.raises(ValueError, match="placed arithmetic"):
                _check_products(placed, {"projections": [projection | {key: value}]})
    assert (windows, rectified) == (53, 32)


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_READOUT"), reason="set MERLIN_TEST_READOUT to the saved experiment directory (not distributed with the repository)")
def test_first_window_against_both_device_readbacks():
    """Rebuild all windows from the input capture. Expected hashes are independent Spike stores."""
    root = Path(os.environ["MERLIN_TEST_READOUT"])
    phase = root / "current-spec/resnet-fixed/phase-0"
    capture = phase / "capture.bin"
    interface = phase / "compile/input.interface.mlir"
    assert sha256_file(capture) == "12c56b11b812517554c221d14ec7a36afb592539b57e5ca545613169a32fe74d"
    assert sha256_file(interface) == "1af6c8eab3b99d9f95be313de1d26d247b409785cc495b462f505f659f290e4f"
    complete = _stage(root, "resnet-fixed", "e563f7ea4cfcf79214fdfbc34dfe7b5c7574c0f9d38d7a99bf30d7ffa17f20d0")
    projection, = complete[0]["projections"]
    scale = projection["scale"]
    coefficients = np.repeat(np.array(scale["values"], np.float32), scale["columns"])
    # Arguments 0, 56 and 109 in the authenticated capture, at offsets recorded in capture.S.
    weights = np.fromfile(capture, "i1", count=147 * 64).reshape(147, 64)
    bias = np.fromfile(capture, "<i4", count=64, offset=25510912)
    image = np.fromfile(capture, "<f4", count=3 * 224**2, offset=25617152).reshape(3, 224, 224)
    quantum = np.float32(re.search(r"value = ([^ ]+) : f32", interface.read_text())[1])
    signed = np.clip(np.rint(image.transpose(1, 2, 0) * (np.float32(1) / quantum)), -128, 127).astype("i1")
    assert hashlib.sha256(signed.tobytes()).hexdigest() == "eadb9f8f79955b4890cfdb81cf0abdc2358ca9d63297f76d7b002d4fc887b97a"
    padded = np.pad(signed, ((3, 3), (3, 3), (0, 0)))
    patches = np.lib.stride_tricks.sliding_window_view(padded, (7, 7), axis=(0, 1))[::2, ::2]
    lhs = patches.transpose(0, 1, 3, 4, 2).reshape(-1, 147)
    accumulator = lhs.astype(np.int32) @ weights + bias
    assert accumulator[0, 0] == -42703
    fixed = np.clip(np.rint(accumulator.astype(np.float32) * coefficients), -128, 127).astype("i1")
    original = np.clip(accumulator, -128, 127).astype("i1")
    assert hashlib.sha256(fixed.tobytes()).hexdigest() == "81b3c3a76586a3e0a97203ea4a8140227b9e0d914e680ae598f9240937510f91"
    assert hashlib.sha256(original.tobytes()).hexdigest() == "92671960365755758591a077b26dff2095a37f167629e3122290710b232f031d"
    assert np.count_nonzero(fixed != original) == 558503
    design = load_design("examples/designs/gemmini/spec")
    for x in range(16):
        for c, gain in enumerate(coefficients):
            assert evaluate(design, "scaled", int(accumulator[x, c]), scale=float(gain)) == fixed[x, c]
