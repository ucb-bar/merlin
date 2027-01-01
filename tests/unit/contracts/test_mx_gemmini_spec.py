"""MX-Gemmini's standalone spec: the Rocket VPU profile binding and native loop contracts."""

import hashlib
from copy import deepcopy
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.authored import _load_bundled
from merlin.contracts.model import canonical

SPEC = Path(__file__).resolve().parents[3] / "examples/designs/mx_gemmini/spec"

PROFILE = {
    "schema": "mx_gemmini.target_profile.v2", "name": "MxE4M3VpuGemminiRocketConfig",
    "transport": "rocket_rocc", "qualification": "structural_unqualified",
    "geometry": {"mesh_rows": 16, "mesh_columns": 16, "tile_rows": 1, "tile_columns": 1},
    "resources": {"vpu": True, "vpu_config": {"units": 2}, "scratchpad_bytes": 262144,
                  "scratchpad_banks": 4, "accumulator_bytes": 65536},
    "source": {"gemmini_revision": "a" * 40, "mxgen_revision": "b" * 40,
               "sha256": {"src/main/scala/gemmini/GemminiISA.scala": "c" * 64,
                          "src/main/scala/gemmini/vpu/Vpu.scala": "d" * 64}},
}


def test_rocket_vpu_profile_checks_the_scalar_vpu_mapping_of_the_design():
    base = load_design(SPEC)
    selected = _load_bundled(SPEC, profile=deepcopy(PROFILE))
    selected.validate()
    assert selected.software["elementwise_mappings"] == base.software["elementwise_mappings"]
    assert selected.software["mappings"] == base.software["mappings"]
    assert selected.isa["instructions"] == base.isa["instructions"]
    mapping = selected.software["elementwise_mappings"]["vpu_scalar"]
    assert mapping["instruction"]["opcodes"] == {"add": 3, "multiply": 4}
    assert (mapping["columns"], mapping["max_rows"]) == (8, 8192)
    assert selected.numerics["elementwise"]["scalar_bf16"]["operations"] == ["add", "multiply"]
    assert selected.configuration["parameters"]["mx_vpu_profile"] == {
        "name": PROFILE["name"], "sha256": hashlib.sha256(canonical(PROFILE) + b"\n").hexdigest()}
    assert selected.software["configuration"] == selected.configuration["parameters"]


def test_the_vector_unit_maps_each_described_selector():
    mappings = load_design(SPEC).software["elementwise_mappings"]
    assert {name: row["instruction"]["fields"] for name, row in mappings.items() if "fields" in row["instruction"]} == {
        name: {"op": code, "broadcast": 0} | ({"row_length": 1} if name.startswith("row_") else {})
        for name, code in dict(add=0, subtract=1, multiply=2, exp=5, reciprocal=6, rsqrt=7, row_maximum=8, row_sum=9,
                               maximum=11).items()}


def test_the_values_that_select_a_vector_operation_fit_the_instruction():
    design = load_design(SPEC)
    design.software["elementwise_mappings"]["add"]["instruction"]["fields"] = {"op": 16}
    with pytest.raises(ValueError, match="add: the selected field values or rows"):
        design.validate()


def no_fields(design):
    """Every field of every command form, set to 0."""
    return {row["id"] + "." + form["name"]: dict.fromkeys(
        (field["name"] for reg in form["registers"] for field in reg["fields"]), 0)
        for row in design.isa["instructions"] for form in row.get("payloads", ())}


@pytest.mark.parametrize(("inputs", "weights", "row", "count", "stride", "written"), [
    (0, 0, 28, 5, 1, range(24, 27)), (2, 2, 0, 16, 1, range(0, 16)), (0, 0, 0, 16, 2, None)])
def test_two_rows_of_an_fp8_product_share_an_accumulator_row(inputs, weights, row, count, stride, written):
    """A longer stride has no described effect."""
    from merlin.verification.command_stream import Machine

    design = load_design(SPEC)
    names = no_fields(design)
    absent = {"b_" + name: value for name, value in dict(
        row=(1 << 14) - 1, garbage=1, read_full=1, accumulate=1, is_accumulator=1).items()}
    machine, product = Machine(design), "COMPUTE_PRELOADED.compute_preloaded"
    machine.issue(0, "CONFIG.execute", names["CONFIG.execute"] | dict(
        dataflow=1, a_stride=1, c_stride=stride, a_format=inputs, b_format=weights))
    machine.issue(1, "PRELOAD.preload", names["PRELOAD.preload"] | dict(
        preload_row=64, preload_rows=16, preload_columns=16, destination_row=row, destination_rows=count,
        destination_columns=16, destination_is_accumulator=1))
    touch = machine.touch(product, names[product] | dict(a_rows=16, a_columns=16) | absent)
    assert (touch.write and touch.rows(touch.write)) == (written and [("accumulator", written)])


def test_a_matrix_loop_uses_the_settings_of_its_own_slot():
    """It splits rows of 128 bytes into requests. The hardware has two slots and a software model one: the third launch would
    store to the address of the first."""
    from merlin.verification.command_stream import Machine

    machine = Machine(design := load_design(SPEC))
    fields, output, one = no_fields(design), 0x80300000, 0x3F800000

    def send(name, **values):
        key = f"{name}.{name.lower()}" if "." not in name else name
        return machine.touch(key, fields[key] | values)

    send("CONFIG.execute", dataflow=1, a_stride=1, c_stride=1, out_format=3)
    send("CONFIG.store", byte_stride=128, scale=one)
    for stream in (0, 1):
        send("CONFIG.load", stream=stream, byte_stride=64, block_stride=16, scale=one)
    for launch in range(3):
        if launch < 2:
            send("LOOP_WS_CONFIG_BOUNDS", i=2, j=4, k=4)
            send("LOOP_WS_CONFIG_ADDRS_AB", a=0x80100000, b=0x80200000)
            send("LOOP_WS_CONFIG_ADDRS_DC", c=output + launch * 0x10000)
            send("LOOP_WS_CONFIG_STRIDES_AB", a_stride=64, b_stride=64)
            send("LOOP_WS_CONFIG_STRIDES_DC", c_stride=64)
            send("LOOP_WS_CONFIG_SPAD_AB", b=1 << 14)
            send("LOOP_WS_CONFIG_SCALE_STRIDES", a_stride=32, b_stride=64)
        send("LOOP_WS_CONFIG_SCALES", a=0x80400000, b=0x80500000)
        if launch == 1:
            machine.issue(0, "LOOP_WS.loop_ws", fields["LOOP_WS.loop_ws"])
        else:
            touch = send("LOOP_WS")
        if launch == 0:
            assert (touch.write.at, touch.write.stride, *touch.extent(touch.write)) == (output, 128, 32, 64)
    assert "from slot 0, not the 0x80310000 sent last" in str(touch.problem)


@pytest.mark.parametrize(("path", "value", "message"), [
    (("resources", "scratchpad_banks"), 2, "disagree on storage"),
    (("geometry", "mesh_rows"), 8, "DIM16 Rocket VPU geometry"),
    (("source", "gemmini_revision"), "main", "pinned Gemmini and MxGen"),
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
            assert all(case["block"]["packing"] == 1 for case in model.isa["SPAD_REQUANT"].payloads[0].behavior["cases"])
            assert model.isa["MX_LOAD_LUT"].payloads[0].availability == "disabled"
        else:
            enable, disable = updates["dispatched"]["codebook_enabled"]
            assert (enable["instruction"], enable["when"]) == ("MX_LOAD_LUT", {"gated": 0})
            assert disable["instruction"] == "MX_LUT_DISABLE"
            assert updates == report["store_updates"]
        interface = model.interface()
        assert interface.project(model.device) == model.traffic()
