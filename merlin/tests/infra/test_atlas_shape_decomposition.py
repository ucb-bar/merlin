"""Structural model demand preserves repeated work and explicit gaps."""

import importlib.util
import json

import pytest

from merlin.common.paths import repo_root


def _study():
    source = repo_root() / "examples/atlas/whole-model/decompose_shapes.py"
    spec = importlib.util.spec_from_file_location("atlas_model_shape_study", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = json.loads((source.parent / "shape_contracts.json").read_text())
    return module, config


def _row(data, phase, family, role):
    return next(row for row in data["rows"] if (row["phase"], row["family"], row["role"]) == (phase, family, role))


def test_gemma_full_layer_and_static_decode_geometry():
    module, spec = _study()
    data = module.build(spec)
    q = _row(data, "gemma/decode", "gemm", "q_proj")
    assert q["calls"] == 26 * 32
    assert q["geometry"] == {"M": 1, "N": 2048, "K": 2304}
    sliding = _row(data, "gemma/decode", "attention", "sliding_window_4096")
    assert sliding["calls"] == 13 * 32
    assert sliding["geometry"]["key_tokens"] == 160  # fixed export capacity, not first valid length
    assert sliding["kernel_library_coverage"].startswith("known_no_variant")


def test_pi05_prefix_is_once_and_expert_repeats_ten_times():
    module, spec = _study()
    data = module.build(spec)
    patch = _row(data, "pi05/prefix", "conv_patch", "SigLIP patch embed")
    assert patch["calls"] == 3
    assert patch["geometry"]["kernel"] == [14, 14]
    vision = _row(data, "pi05/prefix", "attention", "vision_self")
    assert vision["calls"] == 3 * 27 and vision["geometry"]["head_dim"] == 72
    expert = _row(data, "pi05/denoise_step", "attention", "GQA")
    assert expert["calls"] == 18 * 10
    assert expert["geometry"]["key_tokens"] == 3 * 256 + 200 + 50


def test_unknown_work_is_not_counted_as_zero_and_source_drift_refuses(tmp_path):
    module, spec = _study()
    data = module.build(spec)
    unknown = _row(data, "gemma/prefill", "embedding_lookup", "token embedding")
    assert unknown["flops"] is None and unknown["source_logical_bytes"] is None
    assert data["phases"]["gemma/prefill"]["unknown_cost_calls"] > 0
    spec["model2mlir_sources"] = {"loader.py": "0" * 64}
    (tmp_path / "loader.py").write_bytes(b"different source")
    with pytest.raises(ValueError, match="source changed"):
        module._validate_sources(spec, tmp_path)


def test_sweep_deduplicates_repeated_shapes_and_keeps_tile_boundaries():
    study, spec = _study()
    demand = study.build(spec)
    source = repo_root() / "examples/atlas/whole-model/sweep_shapes.py"
    module_spec = importlib.util.spec_from_file_location("atlas_shape_sweep", source)
    sweep = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(sweep)
    cases = sweep.shape_cases(demand, 1)
    assert cases[0]["shape"] == [968, 16384, 2048]
    assert cases[0]["calls"] == 36  # gate and up, each repeated across 18 layers
    assert [case["shape"] for case in cases[1:]] == [[31, 33, 32], [33, 65, 31]]
