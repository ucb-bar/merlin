"""MX-Gemmini's standalone spec: the Rocket VPU profile binding and native loop contracts."""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.authored import _load_bundled
from merlin.contracts.model import canonical

SPEC = Path(__file__).resolve().parents[3] / "examples/designs/mx_gemmini/spec"

PROFILE = json.loads((SPEC.parent / "provenance/rocket-vpu.json").read_text())


def test_rocket_vpu_profile_binds_the_scalar_vpu_mapping():
    base = load_design(SPEC)
    selected = _load_bundled(SPEC, profile=deepcopy(PROFILE))
    selected.validate()
    assert "elementwise_mappings" not in base.software
    assert selected.software["mappings"] == base.software["mappings"]
    assert selected.isa["instructions"] == base.isa["instructions"]
    mapping = selected.software["elementwise_mappings"]["vpu_scalar"]
    assert mapping["instruction"]["opcodes"] == {"add": 3, "multiply": 4}
    assert (mapping["columns"], mapping["max_rows"]) == (8, 8192)
    assert selected.numerics["elementwise"]["scalar_bf16"]["operations"] == ["add", "multiply"]
    assert selected.configuration["parameters"]["mx_vpu_profile"] == {
        "name": PROFILE["name"], "sha256": hashlib.sha256(canonical(PROFILE) + b"\n").hexdigest()}
    assert selected.software["configuration"] == selected.configuration["parameters"]


@pytest.mark.parametrize(("path", "value", "message"), [
    (("resources", "scratchpad_banks"), 2, "disagree on storage"),
    (("resources", "accumulator_banks"), 4, "disagree on storage"),
    (("resources", "vpu_config", "lanes"), 4, "VPU resources"),
    (("resources", "vpu_config", "units"), 1, "VPU resources"),
    (("geometry", "mesh_rows"), 8, "DIM16 Rocket VPU geometry"),
    (("source", "gemmini_revision"), "main", "pinned Gemmini and MxGen"),
    (("source", "mxgen_revision"), "b" * 40, "pinned build"),
    (("source", "sha256", "src/main/scala/gemmini/vpu/Vpu.scala"), "a" * 64, "pinned build"),
    (("name",), "MxNoVpuGemminiRocketConfig", "pinned build"),
    (("schema",), "mx_gemmini.target_profile.v1", "profile v2"),
])
def test_rocket_vpu_profile_rejects_mismatches(path, value, message):
    profile = deepcopy(PROFILE)
    target = profile
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        _load_bundled(SPEC, profile=profile)


def test_loop_launch_checks_both_mask_words_and_preserves_rejected_slot():
    from merlin.contracts.isa.transitions import (
        Controllers,
        InvalidSettings,
        NoProgress,
    )

    state = Controllers(load_design(SPEC).isa)
    state.issue(0, "LOOP_WS_CONFIG_KMIX", {"b": 0, "stride": 0, "alt": 0, "direct_fp6": 0})
    state.issue(1, "LOOP_WS_CONFIG_KMASK", {"low64": 65535, "high64": 1})
    with pytest.raises(InvalidSettings):
        state.issue(2, "LOOP_WS", {"skip_stages": 30})
    state.issue(3, "LOOP_WS_CONFIG_KMASK", {"low64": 65535, "high64": 0})
    with pytest.raises(NoProgress):
        state.issue(4, "LOOP_WS", {"skip_stages": 31})
    result = state.issue(5, "LOOP_WS", {"skip_stages": 30})
    assert result["slot"] == 0 and result["writers"]["LOOP_WS_CONFIG_KMIX"] == 0


def test_native_loop_capabilities_and_tile_packing_are_separate():
    from merlin.contracts.dialects.virtual import virtual_tile_signatures
    from merlin.contracts.numerics.declarations import Codebook
    from merlin.contracts.numerics.formats import mapping_formats

    design = load_design(SPEC)
    config = design.software["configuration"]
    assert "decoder_schedule" not in config
    assert not {"candidate_blocks", "double_buffering"} & config["native_projection"].keys()
    name = "matmul_fp6_lut"
    mapping = design.software["mappings"][name]
    assert [stage["instruction"] for stage in mapping["stages"]][-1] == "LOOP_WS"
    signature = virtual_tile_signatures(design)[name]
    layouts = mapping_formats(design, name)["codebooks"]
    assert not layouts["same_layout"]
    assert signature.codebook.storage(32) == 192
    native = Codebook.from_record(layouts["native"])
    assert native.activation_fit == "tensor" and native.weight_fit == "group"
    assert native.storage(32) == 24
    assert signature.shapes == ((1, 736), (1, 736), (32, 32))
    # Substituting a native codebook would silently read a different number of bytes.
    design.reduction_policy(name)["tile_codebook"] = native.record()
    with pytest.raises(ValueError, match="codebook"):
        design.validate()
    assert name not in virtual_tile_signatures(design)


@pytest.mark.parametrize(("dim", "beat"), [(4, 32), (8, 32), (16, 32), (32, 64)])
def test_requantization_uses_complete_beats(dim, beat):
    from examples.designs.mx_gemmini.spec.config import MxGemminiConfig
    from examples.designs.mx_gemmini.spec.isa import MxGemminiISA
    from merlin.contracts.isa.encoding import encode_payload

    catalog = MxGemminiISA(MxGemminiConfig(dim=dim))
    mode = next(op for op in catalog.build() if op["id"] == "SPAD_REQUANT")
    form, = mode["payloads"]
    assert {(c["block"]["row_step"], c["block"]["column_step"]) for c in form["cases"]} == {(8, beat)}
    operands = {r["register"]: {f["name"]: 0 for f in r["fields"]} for r in form["registers"]}
    operands["rs2"].update(m=32, n=beat)
    assert encode_payload(mode, form["name"], operands)["rs2"] == (beat << 16) | 32
    operands["rs2"]["n"] = beat // 2
    with pytest.raises(ValueError, match="n: .*alignment"):
        encode_payload(mode, form["name"], operands)


def test_product_with_same_format_but_different_truncation_is_not_admitted(monkeypatch):
    from examples.designs.mx_gemmini.spec import config, isa, nums, sw

    device = sw.MxGemminiSoftware(config.CONFIG, isa.MxGemminiISA(config.CONFIG))
    dot = nums.fp8_dot
    monkeypatch.setattr(nums, "fp8_dot", replace(dot, product=replace(dot.product, fraction_bits=2)))
    with pytest.raises(ValueError, match="no mapping for fp8"):
        device.compute()


def test_store_visibility_and_binding_across_mesh_sizes():
    from examples.designs.mx_gemmini.spec.config import MxGemminiConfig
    from examples.designs.mx_gemmini.spec.isa import MxGemminiISA
    from examples.designs.mx_gemmini.spec.sw import MxGemminiSoftware
    from merlin.contracts.authored import _call_bundled

    report, _ = _call_bundled(SPEC, "architecture")
    for dim in (4, 8, 16, 32):
        cfg = MxGemminiConfig(dim)
        model = MxGemminiSoftware(cfg, MxGemminiISA(cfg))
        with pytest.raises(ValueError, match="different hardware configurations"):
            MxGemminiSoftware(MxGemminiConfig(8 if dim == 16 else 16), model.isa)
        output = model.isa.encoding.MVOUT
        assert model.cfg.scale_memory.row_bytes == dim
        assert output.registers["mx_chunk_id"].offset == 48 + (2 * dim).bit_length()
        updates = model.execution().protocol["store_updates"]
        assert "6ef699ba" in updates["source"]
        assert updates["ordered"]["output_format"] == [
            {"instruction": "CONFIG", "form": "execute", "when": {"strides_only": 0}}
        ]
        assert updates["ordered"]["scale_output"][0]["instruction"] == "CONFIG_SCALE_MEM"
        if dim == 32:
            assert not updates["dispatched"]
            assert [product.name for product in model.compute().matrix] == ["projection"]
            assert all(case.block["packing"] == 1 for case in model.isa["SPAD_REQUANT"].payloads[0].cases)
            assert model.isa["MX_LOAD_LUT"].payloads[0].availability == "disabled"
        else:
            enable, disable = updates["dispatched"]["codebook_enabled"]
            assert (enable["instruction"], enable["when"]) == ("MX_LOAD_LUT", {"gated": 0})
            assert disable["instruction"] == "MX_LUT_DISABLE"
            assert updates == report["store_updates"]
        interface = model.interface()
        assert interface.project(model.device) == model.traffic()
