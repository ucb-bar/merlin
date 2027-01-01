"""Cross-check declared effects against independent enumerations and real command decoders."""

import os
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.command_binding import load_command_binding
from merlin.contracts.isa.execution import loop_env, loop_operation
from merlin.contracts.isa.semantics import bind_storage, describe
from merlin.oot import spec_test
from merlin.testgen.qualification.replay import replay
from merlin.tools.cca import semantic
from merlin.verification.command_stream import Abstained, Refuted

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"


def bound(name):
    if not os.environ.get("MERLIN_CIRCT_FACTS"):
        pytest.skip("set MERLIN_CIRCT_FACTS for physical command layouts")
    return load_command_binding(DESIGNS / name / "spec", Path(os.environ["MERLIN_CIRCT_FACTS"]) / name)


def test_absent_register_evidence_is_local_to_the_affected_commands(tmp_path):
    import json

    from merlin.contracts.isa.command_binding import CommandBindingError
    from merlin.testgen.qualification import suite
    from merlin.tools.circt.facts import FactSet

    if not os.environ.get("MERLIN_CIRCT_FACTS"):
        pytest.skip("set MERLIN_CIRCT_FACTS for physical command layouts")
    facts = FactSet.read(Path(os.environ["MERLIN_CIRCT_FACTS"], "atlas/facts.json"))
    spec = DESIGNS / "atlas/spec"
    slots = [f"register_array.AtlasCore.mxu0.wbuf.weightSlot{i}" for i in range(2)]
    if all(name in {f.id for f in facts.facts} for name in slots):
        # A partial selection is inconsistent, even when the entire selection is optional.
        facts.facts.remove(facts.get(slots[0]))
        with pytest.raises(CommandBindingError, match="missing required RTL storage facts .*weightSlot0"):
            load_command_binding(spec, facts)
        facts.facts.remove(facts.get(slots[1]))
    target = load_command_binding(spec, facts)
    out = tmp_path / "probes"
    result = suite.generate(load_design(spec), out, target=target)
    assert set(slots) <= set(result["missing_storage_facts"])
    forms = json.loads((out / "obligations.json").read_text())["forms"]
    row = forms["VMATMUL_ACC_MXU0"]
    assert row["status"]["storage"] == "partial" and "storage" in row["gaps"]
    assert row["missing_storage_facts"] == slots
    assert row["missing_register_bindings"] == ["mxu_weight_slot"]
    assert not set(forms["VMATMUL_ACC_MXU1"].get("missing_storage_facts", [])) & set(slots)


def test_composites_do_not_claim_single_instruction_arithmetic():
    design = load_design(DESIGNS / "atlas/spec")
    table = describe(design)
    pack = table["VFP8PACK"]
    assert pack["equations"][0]["outputs"][0]["identity"] == "fp8_pack"
    assert [c["mapping"] for c in pack["numerical_candidates"]] == ["pack_fp8"]
    assert not table["VREDMAX_BF16"]["numerical_candidates"]
    for name in ("peak_exponent", "pack_scaled", "power_of_two"):
        assert design.software["elementwise_mappings"][name]["implementation"] == "composite"
        assert name not in design.software["dataflow"]["engines"]["vpu"]
    reduction, = table["VREDSUM_ROW_BF16"]["numerical_candidates"]
    assert reduction["operations"] == ["row_sum_f32_tree_broadcast"]


def test_lift_keeps_operand_identity():
    target = bound("atlas")
    _, _, identity = semantic.decode(target.spec, {"name": "VREDSUM_ROW_BF16"})
    assert identity == "row_sum"


def scaled_loads(design):
    """Exercise each persistent bank with the same input and readback for all six scale words."""
    gen = spec_test.generator(design, seed=0, driver="spike")
    hardware = spec_test.generator(design, seed=0)
    for key in ("MVIN.mvin", "MVIN2.mvin2", "MVIN3.mvin3"):
        for _ in range(60):
            try:
                case = gen.case(key, gen.isa.forms[key]["cases"][-1])
            except (Abstained, Refuted):
                continue
            if case.steps[case.target_step][-1][1]["host_address"]:
                break
        else:
            pytest.fail(f"no non-null source for {key}")
        original = hardware.predict(case.steps)
        for bits in (0, 0x3F800000, 0x3F000000, 0x40000000, 0xBF800000, 0x80000000):
            steps = deepcopy(case.steps)
            dict(steps[case.target_step])["CONFIG.load"]["scale"] = bits
            assert hardware.predict(steps) == original
            expected = gen.predict(steps)
            assert (expected == original) == (bits in (0, 0x3F800000))
            yield replace(case, name=f"{key}/{bits:x}", steps=steps, expected=expected)
        steps = deepcopy(case.steps)
        for bits in (0x7F800000, 0x7FC00000, 0xFF800000):
            dict(steps[case.target_step])["CONFIG.load"]["scale"] = bits
            with pytest.raises(Abstained):
                gen.predict(steps)


def test_persistent_scaler_profiles():
    assert len(list(scaled_loads(load_design(DESIGNS / "mx_gemmini/spec")))) == 18


@pytest.mark.skipif(not os.environ.get("MERLIN_TEST_MX_LOADS"), reason="set MERLIN_TEST_MX_LOADS=1 once the RISC-V toolchain and the spike-mx engine are installed")
def test_scaled_loads_on_simulator(tmp_path):
    design = load_design(DESIGNS / "mx_gemmini/spec")
    results = spec_test.run(design, design.name, tmp_path, cases=scaled_loads(design),
                            engine="spike-mx", seed=0, jobs=2, perturb_unused=False)
    assert len(results) == 18
    assert all(r.passed for r in results), [(r.case.name, r.detail) for r in results if not r.passed]


def mesh_counts(weights, positions):
    counts = Counter(dict.fromkeys(("PRELOAD_CMD", "COMPUTE_AND_FLIP_CMD", "COMPUTE_AND_STAY_CMD"), 0))
    for _ in product(*weights):
        for index, _ in enumerate(product(*positions)):
            counts["PRELOAD_CMD"] += 1
            counts["COMPUTE_AND_STAY_CMD" if index else "COMPUTE_AND_FLIP_CMD"] += 1
    return dict(counts)


def expand(loop, values, flags):
    bank = {"values": values, "pcs": {}, "relative": set()}
    env, relative = loop_env(loop, bank, flags, set())
    return loop_operation(loop, 0, 0, 0, 0, bank, env, relative, flags, None, None)["unrolls_to"]


@pytest.fixture(scope="module")
def target():
    return bound("gemmini")


@pytest.mark.parametrize("i,j,k", [(4, 4, 4), (1, 3, 5), (7, 1, 2)])
def test_mesh_counts_and_skip(target, i, j, k):
    loop = target.hardware_loops["LOOP_WS"]
    values = {f"LOOP_WS_CONFIG_BOUNDS.max_{axis}": n for axis, n in zip("ijk", (i, j, k))}
    values.update({f"LOOP_WS_CONFIG_BOUNDS.pad_{axis}": 0 for axis in "ijk"})
    flags = dict(residual_add=0, skip_execute=0, scratchpad_only=0, transpose_a=0, transpose_b=0)
    assert expand(loop, values, flags) == mesh_counts([range(j), range(k)], [range(i)])
    for key in ("residual_add", "skip_execute", "scratchpad_only"):
        assert set(expand(loop, values, flags | {key: 1}).values()) == {None}


@pytest.mark.parametrize("i,j,k,pad,transpose,admitted", [
    (4, 8, 1, 15, 1, True), (8, 8, 1, 0, 0, False),  # accumulator partition
    (1, 1, 256, 0, 2, True), (1, 1, 257, 0, 0, False),  # operand partition
    (1, 1, 1, 16, 0, False), (1, 1, 1, 0, 3, False),
])
def test_matrix_bounds_gate_counts_and_host_effects(target, i, j, k, pad, transpose, admitted):
    values = {f"LOOP_WS_CONFIG_BOUNDS.{name}": n for name, n in
              dict(max_i=i, max_j=j, max_k=k, pad_i=0, pad_j=0, pad_k=pad).items()}
    flags = dict(residual_add=0, skip_execute=0, scratchpad_only=0, activation=0,
                 transpose_a=transpose & 1, transpose_b=transpose >> 1)
    counts = expand(target.hardware_loops["LOOP_WS"], values, flags)
    assert all(n is not None for n in counts.values()) == admitted
    env = dict(values, **flags, i=i, j=j, k=k)
    for table in (target.memory_reads, target.memory_writes):
        assert bool(table["LOOP_WS"].requires(env)) == admitted


@pytest.mark.parametrize("n,h,w,c,r,s,k", [(2, 9, 9, 19, 3, 3, 18), (1, 1, 33, 1, 1, 2, 32), (1, 3, 16, 32, 1, 1, 16)])
def test_convolution_mesh_counts_and_guards(target, n, h, w, c, r, s, k):
    loop = target.hardware_loops["LOOP_CONV_WS"]
    values = {f"LOOP_CONV_WS_CONFIG_2.{key}": value for key, value in
              dict(batches=n, rows=h, columns=w, channels=c).items()}
    values.update({f"LOOP_CONV_WS_CONFIG_3.{key}": value for key, value in
                   dict(kernel_rows=r, kernel_columns=s, kernel_channels=k).items()})
    flags = dict(no_pool=1, max_pixels_per_row=1, transpose_input_3120=0, input_dilated=0, depthwise=0)
    weights = [range(0, c, 16), range(r), range(s), range(0, k, 16)]
    assert expand(loop, values, flags) == mesh_counts(weights, [range(n), range(h), range(0, w, 16)])
    assert set(expand(loop, values, flags | {"depthwise": 1}).values()) == {None}


@pytest.mark.parametrize("group,depth,channels", [(0, 3, 19), (2, 4, 7), (3, 1, 1), (3, 3, 19)])
def test_tap_groups_include_partial_filter_and_refuse_lane_overflow(target, group, depth, channels):
    loop = target.hardware_loops["LOOP_CONV_WS"]
    values = {"LOOP_CONV_WS_CONFIG_4.kernel_dilation": 1}
    values.update({f"LOOP_CONV_WS_CONFIG_2.{k}": n for k, n in
                   dict(batches=2, rows=7, columns=19, channels=channels).items()})
    values.update({f"LOOP_CONV_WS_CONFIG_3.{k}": n for k, n in
                   dict(kernel_rows=3, kernel_columns=5, kernel_channels=depth).items()})
    flags = dict(no_pool=1, max_pixels_per_row=group, transpose_input_3120=0, input_dilated=0,
                 depthwise=int(channels == 1), transpose_weight_1203=0, transpose_weight_0132=0, downsample=0)
    weights = [range(0, channels, 16), range(3), range(0, 5, group or 1), range(0, depth, 16)]
    assert expand(loop, values, flags) == mesh_counts(weights, [range(2), range(7), range(0, 19, 16)])
    invalid = values | {"LOOP_CONV_WS_CONFIG_3.kernel_channels": 6}
    assert set(expand(loop, invalid, flags | {"max_pixels_per_row": 3}).values()) == {None}
    if channels == 1:
        assert set(expand(loop, values, flags | {"transpose_weight_0132": 1}).values()) == {None}


def test_local_replication_does_not_scale_host_read(target):
    name = "LOAD_CMD"
    env = target.constants | {"host_address": 4096, "destination_rows": 2, "destination_columns": 3,
                              "destination_is_accumulator": 0, "destination_row": 5,
                              "CONFIG_CMD.load.state0.host_stride_bytes": 5,
                              "destination_accumulate": 0, "CONFIG_CMD.load.state0.scale_bits": 0x3F800000,
                              "CONFIG_CMD.load.state0.pixel_repeats": 3, "CONFIG_CMD.load.state0.shrink": 0}
    read = target.memory_reads[name].evaluate(env, (1 << 40) - 1)
    assert read["ranges"] == [[4096, 4099], [4101, 4104]]
    # The host request remains bounded while the local block pitch is missing.
    assert "block_stride" in target.effects[name].evaluate(env, set(), read, None)["unknown"]
    env["CONFIG_CMD.load.state0.block_stride"] = 16
    effect = target.effects[name].evaluate(env, set(), read, None)
    assert [(r["column_start"], r["rows"]) for r in effect["local_writes"]] == [
        (6, [3, 5]), (3, [4, 6]), (0, [5, 7]),
    ]


@pytest.mark.parametrize("command", ["COMPUTE_AND_FLIP_CMD", "COMPUTE_AND_STAY_CMD"])
def test_result_pitch_and_read_modify_write_follow_operand_equations(target, command):
    op = target.effects[command]
    dest = "PRELOAD_CMD.destination_"
    execute = "CONFIG_CMD.execute."
    inputs = dict(a_row=1, a_rows=3, a_columns=7, a_is_accumulator=0, a_garbage=0,
                  b_row=16383, b_is_accumulator=1, b_garbage=1, b_read_full=1, b_accumulate=1)
    inputs.update({execute + k: v for k, v in dict(dataflow=1, a_stride=2, c_stride=5, transpose_a=0, transpose_b=0,
                                                  strides_only=0).items()})
    inputs.update({dest + k: v for k, v in dict(row=9, rows=3, columns=2, is_accumulator=1, garbage=0).items()})
    missing = op.evaluate(inputs, set(), None, None)
    assert "unknown access condition" in missing["unknown"]
    for add in (0, 1):
        fields = inputs | {dest + "accumulate": add}
        effect = op.evaluate(fields, set(), None, None)
        left, output = effect["local_reads"], effect["local_writes"]
        assert [v["rows"] for v in left[:3]] == [[1, 2], [3, 4], [5, 6]]
        assert [v["rows"] for v in output] == [[9, 10], [14, 15], [19, 20]]
        assert left[3:] == (output if add else [])
        transposed = op.evaluate(fields | {execute + "transpose_a": 1}, set(), None, None)
        source = transposed["local_reads"][:7]
        assert [(r["rows"], r["columns"]) for r in source] == [([r, r + 1], 3) for r in range(1, 14, 2)]
        invalid = fields | {execute + "transpose_a": 1, execute + "transpose_b": 1}
        assert "unknown" in op.evaluate(invalid, set(), None, None)
        for stride in (0, None, op.local.memories[1].rows):
            assert "unknown" in op.evaluate(fields | {execute + "c_stride": stride}, set(), None, None)


def test_weight_transpose_swaps_preload_dimensions_only(target):
    setup = target.effects["PRELOAD_CMD"]
    header = dict(preload_row=4, preload_rows=7, preload_columns=3, preload_garbage=0,
                  preload_is_accumulator=0, destination_is_accumulator=1)
    config = {"CONFIG_CMD.execute." + k: v for k, v in
              dict(dataflow=1, transpose_a=0, strides_only=0, transpose_b=1).items()}
    weight, = setup.evaluate(header | config, set(), None, None)["local_reads"]
    assert weight["rows"] == [4, 7] and weight["columns"] == 7


def test_controller_disagreement_and_wrong_spec_fail_closed(target):
    design = load_design(DESIGNS / "gemmini/spec")
    changed = replace(target, hardware_loops={"LOOP_WS": replace(target.hardware_loops["LOOP_WS"], slots=9)})
    with pytest.raises(ValueError, match="disagree"):
        bind_storage(describe(design), changed)
    with pytest.raises(ValueError, match="differs"):
        list(replay(load_design(DESIGNS / "atlas/spec"), target, []))


def test_replay_consumes_decoded_configuration_instead_of_capture_annotations(target):
    design = load_design(DESIGNS / "gemmini/spec")
    commands = []
    for key, updates in [("LOOP_WS_CONFIG_BOUNDS.loop_ws_config_bounds", dict(max_i=2, max_j=3, max_k=4)),
                         ("LOOP_WS.loop_ws", {})]:
        mode = next(m for m in design.isa["instructions"] if m["id"] == key.partition(".")[0])
        form, = mode["payloads"]
        fields = {f["name"]: 0 for r in form["registers"] for f in r["fields"]}
        word, regs = spec_test.words(design.isa, key, fields | updates)
        commands.append({"command": {"word": word, **dict(zip(("rs1", "rs2"), regs))},
                         "controller": {"slot": 777}})
    first, second = replay(design, target, commands)
    assert first["transition"]["slot"] == second["transition"]["slot"] == 0
    assert second["loop"]["unrolls_to"] == mesh_counts([range(3), range(4)], [range(2)])
    assert second["loop"]["reduction"]["readout"] == "scaled"
    assert second["loop"]["missing"]  # counts need bounds, addresses require additional inputs


@pytest.mark.parametrize("excluded", [False, True])
def test_facets_retain_unmeasured_and_disallowed_forms(monkeypatch, excluded):
    monkeypatch.setenv("MERLIN_EXCLUDE_HW_CTRL", str(int(excluded)))
    from merlin.testgen.qualification import guards, obligations, protocols, suite
    from merlin.testgen.qualification.operations import catalog

    design = load_design(DESIGNS / "gemmini/spec")
    words = dict(suite.encodings(design.isa))
    protocols.padding(design.isa, words)
    report = obligations.evaluate(design, catalog(design)["forms"], words, protocols.controllers(design.isa, words),
                                  guards.generate(design.isa))
    checks = report["negative_controls"]
    assert {c["kind"] for c in checks} == {"admission", "predicate"}
    assert all(c["status"] == "refused" for c in checks)
    assert set(report["forms"]) == set(words)
    loop = report["forms"]["LOOP_WS.loop_ws"]["status"]
    assert loop["controller"] == "checked" and loop["expansion"] == "unresolved"
    assert loop["execution"] == "unmeasured" and loop["admission"] == ("forbidden" if excluded else "allowed")
    assert any(c["form"] == "LOOP_WS.loop_ws" and c["kind"] == "admission" for c in checks) == excluded


def test_dma_tiles_respect_pitches_skips_and_partial_edges(target):
    loop = "LOOP_WS"
    env = dict(i=2, j=1, k=1, skip_execute=0, residual_add=0, scratchpad_only=0,
               transpose_a=0, transpose_b=0, skip_load_a=0, skip_load_b=1, skip_load_d=0,
               skip_store=0, activation=0, full_c=1, low_d=0)
    for suffix, values in [
        ("BOUNDS", dict(pad_i=15, pad_j=14, pad_k=13)),
        ("ADDRS_AB", dict(a_address=4096, b_address=8192)),
        ("ADDRS_DC", dict(d_address=0, c_address=12288)),
        ("STRIDES_AB", dict(a_stride=40, b_stride=40)),
        ("STRIDES_DC", dict(d_stride=16, c_stride=16)),
    ]:
        env.update({f"{loop}_CONFIG_{suffix}.{key}": value for key, value in values.items()})
    pitch = "CONFIG_CMD.load.state0.host_stride_bytes"
    env.update({pitch: 32, "CONFIG_CMD.store.host_stride_bytes": 64})
    mask = (1 << 40) - 1
    reads, writes = target.memory_reads[loop], target.memory_writes[loop]
    starts = [4096 + 32 * r for r in range(16)] + [4096 + 40 * 16]
    assert reads.evaluate(env, mask)["ranges"] == [[p, p + 3] for p in starts]
    assert writes.evaluate(env, mask)["ranges"] == [[p, p + 8] for p in range(12288, 12288 + 64 * 17, 64)]
    assert reads.evaluate(env | {"transpose_a": 1}, mask)["ranges"] == [[p, p + 17] for p in starts[:3]]
    assert "unbounded" in reads.evaluate(env | {"transpose_a": 1, "transpose_b": 1}, mask)
    del env[pitch]
    assert "unbounded" in reads.evaluate(env, mask)


def test_dma_padded_convolution(target):
    loop = "LOOP_CONV_WS"
    env = dict(no_pool=1, max_pixels_per_row=1, transpose_input_3120=0, input_dilated=0, downsample=0,
               depthwise=0, rotate_weights=0, transpose_weight_0132=0, transpose_weight_1203=0,
               transpose_output_1203=0, batches=1, rows=2, columns=2, channels=3,
               kernel_rows=3, kernel_columns=3, kernel_channels=2, no_bias=0)
    for index, values in enumerate([
        dict(input_rows=2, input_channels=2, batch=1, output_columns=2, output_rows=2, output_channels=3, stride=1),
        dict(kernel_dim=3),
        dict(input_columns=2, left_padding=1, right_padding=1, up_padding=1, down_padding=1),
        dict(output_rows=2, output_columns=2, input_stride=4, weight_stride=3, output_stride=5, kernel_dilation=1),
        dict(weight_address=8192, output_address=12288),
        dict(bias_address=2048, input_address=4096),
    ], 1):
        env.update({f"{loop}_CONFIG_{index}.{key}": value for key, value in values.items()})
    env["CONFIG_CMD.store.host_stride_bytes"] = 5
    mask = (1 << 40) - 1
    reads, writes = target.memory_reads[loop], target.memory_writes[loop]
    assert reads.evaluate(env, mask)["ranges"] == [
        [2048, 2060], *[[p, p + 2] for p in range(4096, 4112, 4)], [8192, 8192 + 54]]
    assert writes.evaluate(env, mask)["ranges"] == [[p, p + 3] for p in range(12288, 12308, 5)]
    assert "unbounded" in reads.evaluate(env | {"no_pool": 0}, mask)
    assert "unbounded" in reads.evaluate(env | {"kernel_columns": 4}, mask)


def test_requant_observes_both_results_and_checks_group_size():
    from merlin.testgen.qualification.streams import _observe

    design = load_design(DESIGNS / "mx_gemmini/spec")
    gen = spec_test.generator(design, seed=0, driver="spike")
    key = "SPAD_REQUANT.spad_requant"
    flat = next(c for c in gen.isa.forms[key]["cases"] if c["block"]["codec"] == "e4m3fn"
                and not c["block"]["tile"] and not c["block"]["mirror"])
    case = gen.case(key, flat)
    result = _observe(gen, case)
    assert result["predicted_bytes"] == 16 * 64 + 32
    assert result["unknown_bytes"] == 0
    codes, scales = result["outputs"]
    assert codes["distinguishing_bytes"] > 0 and scales["distinguishing_bytes"] > 0
    assert scales["range"] == [0, 32]
    steps = deepcopy(case.steps)
    steps[case.target_step][-1][1]["n"] = 32
    with pytest.raises(Refuted, match="illegal block geometry"):
        gen.predict(steps)


@pytest.mark.skipif(not os.environ.get("MERLIN_TEST_MX_LOADS"), reason="set MERLIN_TEST_MX_LOADS=1 once the RISC-V toolchain and the spike-mx engine are installed")
def test_requant_rejects_corruption_in_either_result(tmp_path):
    design = load_design(DESIGNS / "mx_gemmini/spec")
    gen = spec_test.generator(design, seed=0, driver="spike")
    key = "SPAD_REQUANT.spad_requant"
    flat = next(c for c in gen.isa.forms[key]["cases"] if c["block"]["codec"] == "e4m3fn"
                and not c["block"]["tile"] and not c["block"]["mirror"])
    case = gen.case(key, flat)
    cases = [case]
    for lo, hi in case.readbacks:
        byte = next(i for i in case.expected if lo <= i < hi)
        cases.append(replace(case, expected=case.expected | {byte: case.expected[byte] ^ 1}))
    results = spec_test.run(design, design.name, tmp_path, cases=cases, engine="spike-mx",
                            seed=0, jobs=2, perturb_unused=False)
    assert [r.passed for r in results] == [True, False, False], [r.detail for r in results]


def test_direct_pack_binding_resolves_selected_scale_bank():
    from merlin.verification.command_stream import Machine, Unset

    design = load_design(DESIGNS / "atlas/spec")
    pack = next(m for m in design.isa["instructions"] if m["id"] == "VFP8PACK")
    machine = Machine(design)
    fields = dict(source=2, destination=8, scale_register=1)
    machine.issue(0, "SELI", dict(scale_register=0, scale_bits=126))
    with pytest.raises(Unset):
        machine.effects("VFP8PACK", fields)
    machine.issue(1, "SELI", dict(scale_register=1, scale_bits=128))
    machine.issue(2, "SELI", dict(scale_register=0, scale_bits=127))
    assert machine.effects("VFP8PACK", fields)[0][1][-1] == 128
    pack["cases"][0]["numerical"]["rule"] = "unbound"
    with pytest.raises(ValueError, match="numerical rule"):
        design.validate()


def test_block_quantization_ties_and_block_major_order():
    import numpy as np

    from merlin.verification.tile_numerics import quantize_blocks

    policy = load_design(DESIGNS / "mx_gemmini/spec").numerics["policy"]
    x = np.zeros((2, 64), dtype="<f4")
    x[0, :4] = [1.0625, 1.1875, -1.0625, -0.0]
    x[0, 32] = 4
    x[1, 0] = 0.5
    codes, scales = quantize_blocks(x.view("<u4") >> 16, policy, x.shape, 32)
    assert scales.tolist() == [[127, 126], [129, 104]]
    # Halfway between successive E4M3 values, select the even mantissa.
    assert codes[0, 0, :4].tolist() == [0x38, 0x3a, 0xb8, 0x80]
    assert codes[1, 0, 0] == codes[0, 1, 0] == 0x38


def test_plane_overwrites_alignment_and_optional_driver():
    from merlin.verification.command_stream import Machine

    machine = Machine(load_design(DESIGNS / "mx_gemmini/spec"))
    key = "MX_LOAD_SCALES.mx_load_scales"
    load = dict(dram=256, destination=8, rows=2, pitch=24, row_bytes=8, select=0, gated=0)
    machine.issue(0, key, load)
    values = machine.planes["activation_scales"]
    assert values[8] == ("host", 256, 1) and values[16] == ("host", 280, 1)
    machine.issue(1, key, load | dict(dram=64, rows=0))
    assert values[8] == ("host", 64, 1) and values[16] == ("host", 280, 1)
    with pytest.raises(Refuted, match="alignment"):
        machine.issue(2, key, load | dict(destination=1))
    with pytest.raises(Abstained, match="gated"):
        machine.issue(3, key, load | dict(gated=1))
    machine.driver = "spike"
    with pytest.raises(Refuted, match="unavailable"):
        machine.issue(4, "QUEUE_FREE.queue_free", {})


def test_codebook_mode_and_bound_table_count():
    from merlin.verification.command_stream import Machine

    design = load_design(DESIGNS / "mx_gemmini/spec")
    machine = Machine(design)
    key = "SPAD_REQUANT.spad_requant"
    loader = "MX_LOAD_LUT.mx_load_lut"
    book = dict(dram=1024, books=1, entry_bits=6, half_mode=0, half=0, bank=2, gated=0)
    for invalid in ({"books": 0}, {"dram": 4}, {"dram": (1 << 32) - 8}):
        with pytest.raises(Abstained):
            machine.issue(0, loader, book | invalid)
    machine.issue(0, loader, book)
    values = dict(src=0, dst=512, m=32, n=64, tiled=1, resident=0, fp4=0, fp6=1, lut=1,
                  alt=0, lut_log2_rows=4, scale_dram=8192)
    with pytest.raises(Refuted, match="insufficient codebooks"):
        machine.effects(key, values)
    machine.issue(1, loader, book | dict(books=2))
    machine.effects(key, values)
    machine.effects(key, values | {"scale_dram": (1 << 32) - 64})
    for addr in ((1 << 32) - 32, 8):
        with pytest.raises(Refuted, match="output address"):
            machine.effects(key, values | {"scale_dram": addr})
    plain = values | dict(lut=0, fp6=0)
    with pytest.raises(Abstained, match="disable codebook"):
        machine.effects(key, plain)
    machine.issue(2, "MX_LUT_DISABLE.mx_lut_disable", {})
    machine.effects(key, plain)
    with pytest.raises(Abstained, match="not described"):
        machine.effects(key, values | dict(alt=1))


def test_observed_product_order_rejects_equal_counts_wrong_order():
    from merlin.testgen.qualification.controller_order import compare

    rule = dict(commands=["prepare", "start", "continue"], groups=2, uses=2)
    observed = [dict(command=k, tick=i * 2) for i, k in enumerate(
        ["prepare", "start", "copy", "prepare", "continue"] * 2)]
    assert compare(rule, observed)["checked"] == 8
    observed[1]["command"], observed[4]["command"] = observed[4]["command"], observed[1]["command"]
    with pytest.raises(ValueError, match="expected start"):
        compare(rule, observed)


def test_conditional_footprint_validates_both_branches_and_requires_selector():
    from merlin.contracts.formulas import Symbols, all_of, select
    from merlin.contracts.isa.effect_expression import EffectError, Expr

    x = Symbols()
    formula = str(all_of(select(x.pick, x.a, x.b), x.valid))
    with pytest.raises(EffectError):
        Expr(formula, {"pick", "a", "valid"})
    evaluate = Expr(formula, {"pick", "a", "b", "valid"})
    assert evaluate(dict(pick=1, a=1, valid=0)) == 0
    assert evaluate(dict(pick=0, b=1, valid=1)) == 1
    assert evaluate(dict(a=1, b=0, valid=1)) is None


def test_ordered_application_cases(tmp_path):
    from merlin.testgen.qualification.application import generate

    for name, panels in [("atlas", 4), ("mx_gemmini", 16)]:
        design = load_design(DESIGNS / name / "spec")
        folder = tmp_path / name
        folder.mkdir()
        row, = generate(design, folder)
        assert row["panel_count"] == panels
        assert row["case"]["k"] == row["panel_depth"] * panels
        assert row["reversed_panel_differences"] > 0
        assert row["restarted_panel_differences"] > 0
        assert row["continuation"]["updates"] == row["case"]["k"] // row["reduction_order"]["update_k"]
        assert len(row["continuation"]["carry_edges"]) == panels - 1
        assert row["device_execution"] == "unmeasured"
        if name == "mx_gemmini":
            witness = row["isolated_updates"]
            assert witness["differences"] == 0
            assert witness["updates"] == row["continuation"]["updates"]
            assert witness["payload_bytes"] == 2 * witness["source_bytes"]
        if name == "atlas":
            assert (folder / row["directory"] / row["image"]["directory"] / "program.bin").is_file()


@pytest.mark.parametrize("h,w,pad", [(16, 16, 1), (16, 1, 1), (1, 16, 1), (1, 1, 1), (2, 34, 0), (1, 1, 0),
                                     (3, 3, 1), (5, 33, 0), (29, 29, 1), (7, 65, 2)])
def test_input_dilated_mesh(target, h, w, pad):
    loop = target.hardware_loops["LOOP_CONV_WS"]
    values = {"LOOP_CONV_WS_CONFIG_1.stride": 1, "LOOP_CONV_WS_CONFIG_4.kernel_dilation": 1}
    values.update({f"LOOP_CONV_WS_CONFIG_2.{k}": n for k, n in
                   dict(batches=2, rows=h, columns=w, channels=16).items()})
    values.update({f"LOOP_CONV_WS_CONFIG_3.{k}": n for k, n in
                   dict(kernel_rows=3, kernel_columns=3, kernel_channels=18, up_padding=pad, left_padding=pad).items()})
    flags = dict(no_pool=1, max_pixels_per_row=1, transpose_input_3120=0, input_dilated=1, depthwise=0, downsample=0)
    # Enumerate individual valid positions before grouping columns into hardware tiles.
    expected = Counter()
    for kr, kc, _ in product(range(3), range(3), range(0, 18, 16)):
        first = True
        for _, row in product(range(2), range(h)):
            cols = [x for x in range(w) if (row + kr - pad) % 2 == (x + kc - pad) % 2 == 0]
            for _ in cols[::16]:
                expected["PRELOAD_CMD"] += 1
                expected["COMPUTE_AND_FLIP_CMD" if first else "COMPUTE_AND_STAY_CMD"] += 1
                first = False
    assert Counter(expand(loop, values, flags)) == expected
    values["LOOP_CONV_WS_CONFIG_4.kernel_dilation"] = 2
    assert set(expand(loop, values, flags).values()) == {None}


@pytest.mark.parametrize("name", ["gemmini", "atlas", "mx_gemmini"])
def test_aliases_need_exact_selectors_but_no_scala_source_names(name):
    from merlin.contracts.isa.command_binding import CommandBindingError, binding_document
    from merlin.tools.circt.facts import FactSet

    named = bound(name)
    spec = DESIGNS / name / "spec"
    facts = FactSet.read(Path(os.environ["MERLIN_CIRCT_FACTS"], name, "facts.json"))
    command = binding_document(spec)["commands"]
    catalog = facts.get(command["catalog"]).value
    for entry in catalog["entries"]:
        entry.update(name=None, defined_at=None)
    for row in catalog.get("accepted", ()):
        row["name"] = None
    stripped = load_command_binding(spec, facts, shared_only=True)
    assert stripped.spec["names_from_encoding"]
    assert {p.name: (p.mask, p.match) for p in stripped.patterns} == {
        p.name: (p.mask, p.match) for p in named.patterns
    }
    assert stripped.spec["described_not_decoded"] == named.spec["described_not_decoded"]
    assert all(p.defined_at is None for p in stripped.patterns)
    if name == "mx_gemmini":
        assert "MX_READ_SMEM" in stripped.spec["described_not_decoded"]
    with pytest.raises(CommandBindingError, match="matching design"):
        load_command_binding(spec, replace(facts, design="different"), shared_only=True)
    with pytest.raises(CommandBindingError, match="matching design"):
        load_command_binding(spec, replace(facts, top="different"), shared_only=True)


def test_selector_join_refuses_ambiguous_labels_and_partial_decodes():
    from merlin.contracts.isa.command_binding import CommandBindingError, Pattern, _selector_names

    spec = {"aliases": {"DOT_PIPE": "dot"}}
    by_bits = {(0xff, 5): [{"id": "dot"}]}
    pattern = Pattern("", 0xff, 5, "command.port", None)
    other = replace(pattern, name="DOT_PIPE", match=6)
    assert [p.name for p in _selector_names(spec, by_bits, [], [pattern, pattern])] == ["DOT_PIPE"]
    assert not list(_selector_names(spec, by_bits, [], [replace(pattern, mask=7)]))
    with pytest.raises(CommandBindingError, match="conflicting"):
        list(_selector_names(spec, by_bits, [other], [pattern]))
    with pytest.raises(CommandBindingError, match="multiple instructions"):
        list(_selector_names(spec, {(0xff, 5): [{"id": "dot"}, {"id": "add"}]}, [], [pattern]))


def test_child_equations_remain_conditional_on_launch_fields(target):
    from merlin.testgen.qualification import guards, obligations, protocols, suite
    from merlin.testgen.qualification.operations import catalog
    from merlin.tools.cca.analysis import _controller_evidence

    design = load_design(DESIGNS / "gemmini/spec")
    table = catalog(design)["forms"]
    bind_storage(table, target)
    words = dict(suite.encodings(design.isa))
    protocols.padding(design.isa, words)
    report = obligations.evaluate(design, table, words, protocols.controllers(design.isa, words),
                                  guards.generate(design.isa), target)
    key = "LOOP_WS.loop_ws"
    status = report["forms"][key]["status"]
    assert status["child_equations"] == "linked"
    assert status["numerics"] == "conditional" and status["execution"] == "unmeasured"

    loop = target.hardware_loops["LOOP_WS"]
    bank = {"values": {f"LOOP_WS_CONFIG_BOUNDS.max_{k}": v for k, v in zip("ijk", (2, 3, 4))},
            "pcs": {}, "relative": set()}
    launches = []
    bank["values"].update({f"LOOP_WS_CONFIG_BOUNDS.pad_{axis}": 0 for axis in "ijk"})
    for skip in (0, 1):
        flags = dict(residual_add=0, skip_execute=skip, scratchpad_only=0, transpose_a=0, transpose_b=0)
        env, relative = loop_env(loop, bank, flags, set())
        launches.append(loop_operation(loop, skip, 16, skip, 0, bank, env, relative, flags, None, None))
    result = {"hardware_loop_launches": []}
    _controller_evidence({"target": {"spec": target.spec}, "hardware_loops": launches}, result)
    legal, skipped = result["hardware_loop_launches"]
    assert legal["controller_form"] == key and legal["product_sequence"]["groups"] == 12
    assert "product_sequence" not in skipped and set(skipped["unrolls_to"].values()) == {None}
    expansion = result["controller_equations"][key]
    assert expansion["when"] and expansion["product_order"] == legal["product_sequence"]["commands"]
    product_form, = expansion["stages"]["COMPUTE_AND_FLIP_CMD"]["forms"]
    product = expansion["children"][product_form]
    assert product["equations"][0]["outputs"][0]["operation"] == "matmul"
    assert {c["stage"] for c in product["numerical_candidates"]} == {"first_product", "next_product"}


def test_counted_children_bind_their_own_equations():
    forms = bound("mx_gemmini").spec["semantics"]["instructions"]
    stages = forms["LOOP_CONV_WS.loop_conv_ws"]["expansion"]["stages"]
    assert stages["COMPUTE_AND_FLIP_CMD"]["operations"] == ["block_scaled_product"]
    assert stages["COMPUTE_AND_FLIP_CMD"]["status"] == "linked"
    assert stages["CONFIG_CMD"]["forms"] == ["CONFIG.load"]
    assert "CONFIG.norm" not in stages["CONFIG_CMD"]["forms"]
    assert stages["CONFIG_CMD"]["operations"] == ["config"]
    scales = forms["LOOP_WS.loop_ws"]["expansion"]["stages"]["MX_LOAD_SCALES"]
    assert scales["status"] == "linked" and scales["operations"] == ["load_plane"]
    assert forms[scales["forms"][0]]["issue_effect"]["kind"] == "load_plane"


@pytest.mark.parametrize("target,index", [("gemmini", "index"), ("mx_gemmini", "counter")])
def test_control_observations_distinguish_read_phase(target, index):
    from merlin.verification.command_stream import Machine

    machine = Machine(load_design(DESIGNS / target / "spec"))
    fields = dict(reset_counters=0, reset_snapshot=1, snapshot=1, configure=1, event=7, external=0)
    fields[index] = 3
    machine.issue(0, "COUNTER_OP.counter_op", fields)
    machine.driver = "spike"
    machine.issue(1, "COUNTER_OP.counter_op", fields)
    machine.issue(2, "FLUSH.flush", {"skip": 1})
    before, after, flush = (event for _, _, event in machine.control_events)
    assert before["index"] == 3 and before["select_and_clear"] == {"event": 7, "external": False}
    assert (before["read"], before["snapshot"]) == ("before", "release")
    assert (after["read"], after["snapshot"]) == ("after", "capture")
    assert flush == {"invalidate": "translations", "fault": "skip"}


def test_query_bypasses_full_queue_and_does_not_drain_work():
    from merlin.contracts.isa.control import validate_control, vacancy
    from merlin.verification.command_stream import Machine

    machine = Machine(load_design(DESIGNS / "mx_gemmini/spec"))
    machine.issue(0, "QUEUE_FREE.queue_free", {})
    assert machine.control_events[0][2] == {"free_slots_of": "raw_cmd_q"}
    assert vacancy(17, 17) == 0 and vacancy(17, 5) == 12
    with pytest.raises(ValueError, match="occupancy"):
        vacancy(3, 4)
    with pytest.raises(ValueError, match="control field"):
        validate_control({"kind": "translation_flush", "skip": "absent"}, {"retry"})


def test_format_resolution_requires_a_product_and_all_live_settings():
    from merlin.contracts.isa.execution import resolve_product

    target = bound("mx_gemmini")
    fields = target.reductions["LOOP_WS"]["fields"]
    assert fields[0] == "CONFIG_CMD.execute.a_format"
    for codes, expected in [((0, 0, 0), "mx_fp8"), ((2, 2, 0), "mx_fp4"), ((1, 1, 1), "mx_fp6_lut")]:
        env = dict(zip(fields, (*codes, 0, 0, 0), strict=True))
        loop = {"command": "LOOP_WS"}
        resolve_product(loop, target, env, set())
        assert loop["reduction"]["status"] == "unproved_sequence"
        loop["product_sequence"] = {"groups": 1}
        resolve_product(loop, target, env, set())
        assert loop["reduction"]["status"] == "unknown_selector"
        env.update(A_lut=0, B_lut=0, uselut=codes[2], fmt_a=codes[0], fmt_w=codes[1])
        env.update(loads_D=0, stores_C=0, stores_spad=0)
        for conflict in ({"loads_D": 1, "bias_width_matches": 0}, {"stores_C": 1, "pad_J": 8, "pair_pad": 8, "DIM": 16}):
            resolve_product(loop, target, env | conflict, set())
            assert loop["reduction"]["status"] == "unsupported_mode"
        resolve_product(loop, target, env | {"A_lut": 16}, set())
        assert loop["reduction"]["status"] == ("selected" if codes[2] else "unsupported_mode")
        resolve_product(loop, target, env, set())
        assert loop["reduction"]["reduction"] == expected
        assert loop["reduction"]["scope"] == "product_only"
        resolve_product(loop, target, env, {fields[0]})
        assert loop["reduction"]["status"] == "unknown_selector"
        resolve_product(loop, target, env | {fields[-1]: 3}, set())
        assert loop["reduction"]["scope"] == "product_and_readout"
        assert loop["reduction"]["readout"] == "raw"
        resolve_product(loop, target, env | {fields[-2]: 1}, set())
        assert loop["reduction"]["status"] == "unsupported_mode"


def test_independent_readout_only_combines_declared_modes():
    from merlin.contracts.isa.issue_rules import IssueRules, ProductMode
    from merlin.contracts.isa.operands import own

    rules = IssueRules()
    cases = {(2,): ProductMode("total"), (5,): ProductMode("largest")}
    outputs = own.width, {1: "short", 6: None}
    rules.reductions("FOLD", select=(own.kind,), cases=cases, readout=outputs)
    row = {"id": "FOLD"}
    rules.apply([row])
    table = row["reductions"]
    assert table["select"] == [["this", "kind"], ["this", "width"]]
    assert [(c["values"], c["reduction"], c["readout"]) for c in table["cases"]] == [
        ([2, 1], "total", "short"), ([2, 6], "total", None),
        ([5, 1], "largest", "short"), ([5, 6], "largest", None),
    ]
    with pytest.raises(ValueError, match="independent readouts"):
        rules.reductions("FIXED", cases={(): ProductMode("total", "wide")}, readout=outputs)


def test_reduction_selection_checks_numerical_and_field_references():
    from copy import deepcopy
    from merlin.contracts.isa.operands import commands, validate

    design = load_design(DESIGNS / "gemmini/spec")
    isa = deepcopy(design.isa)
    form = next(f for key, _, _, f in commands(isa) if key == "LOOP_WS.loop_ws")
    modes = form["reductions"]
    modes["select"][0][-1] = "absent"
    with pytest.raises(ValueError, match="unknown reduction selector"):
        validate(isa, design.software["memories"], design.numerics["formats"], design.numerics)
    modes["select"][0][-1] = "full_c"
    modes["cases"][0]["values"][0] = 2
    with pytest.raises(ValueError, match="invalid reduction selector values"):
        validate(isa, design.software["memories"], design.numerics["formats"], design.numerics)
    modes["cases"][0]["values"][0] = 0
    modes["cases"][0]["readout"] = "absent"
    with pytest.raises(ValueError, match="invalid reduction case"):
        validate(isa, design.software["memories"], design.numerics["formats"], design.numerics)


def test_raw_floating_readout_preserves_bits_and_cannot_convert():
    from copy import deepcopy
    from merlin.contracts.numerics.readout import evaluate, validate_readouts

    design = deepcopy(load_design(DESIGNS / "mx_gemmini/spec"))
    for word in range(65536):
        assert evaluate(design, "raw", word) == word
    for word in (-1, 65536):
        with pytest.raises(ValueError, match="floating-point word"):
            evaluate(design, "raw", word)
    with pytest.raises(ValueError, match="floating-point word"):
        evaluate(design, "raw", 0, scale=1)
    design.numerics["readouts"]["raw"]["output"] = "operand"
    with pytest.raises(ValueError, match="invalid typed readout"):
        validate_readouts(design)


def test_compound_absence_and_accumulating_load_blocks(target):
    from merlin.contracts.isa.execution import Execution

    def load(bits, *, stride=16, columns=3):
        machine = Execution(load_design(DESIGNS / "gemmini/spec"), target)
        machine.issue(0, 0x00B5307B, registers={"rs1": (0x3F800000 << 32) | (stride << 16) | 1, "rs2": 128})
        payload = (2 << 48) | (columns << 32) | bits
        return machine.issue(1, (2 << 25) | 0x00B5307B, registers={"rs1": 4096, "rs2": payload})["effects"]

    # A set garbage bit alone still names a real location.
    plain = load(9)
    assert plain == load(0x4009)
    assert plain["local_writes"][0]["rows"] == [9, 11]
    assert not load(0x80000000)["local_reads"]
    adding = load(0xC0000000, columns=19)
    assert "copy" not in adding and adding["local_reads"] == adding["local_writes"]
    assert [(r["rows"], r["columns"]) for r in adding["local_reads"]] == [([0, 2], 16), ([16, 18], 3)]
    assert "block_stride" in load(9, stride=1)["unknown"]


def test_only_the_complete_unused_address_suppresses_a_local_read(target):
    local = target.effects["PRELOAD_CMD"].local
    fields = dict(preload_row=16383, preload_garbage=1, preload_read_full=1,
                  preload_accumulate=1, preload_is_accumulator=1)
    assert local.decode(fields) == ({"preload_row": {"garbage": True}}, [])
    for key in fields:
        decoded, _ = local.decode(fields | {key: fields[key] ^ 1})
        assert "garbage" not in decoded["preload_row"]


def test_normalization_is_not_evidence_of_a_plain_output(target):
    write = target.memory_writes["STORE_CMD"]
    env = target.constants | {
        "host_address": 0x1000, "source_rows": 1, "source_columns": 4, "source_row": 0,
        "source_is_accumulator": 1, "source_read_full": 1, "source_norm_command": 0,
        "CONFIG_CMD.store.pool_stride": 0, "CONFIG_CMD.store.pool_size": 0,
        "CONFIG_CMD.store.host_stride_bytes": 64, "CONFIG_CMD.store.activation": 0,
    }
    assert write.evaluate(env, (1 << 40) - 1)["ranges"] == [[4096, 4112]]
    for key in ("source_norm_command", "CONFIG_CMD.store.activation"):
        assert "unbounded" in write.evaluate(env | {key: 3}, (1 << 40) - 1)


def test_window_load_is_a_scatter_and_never_a_reusable_copy(target):
    design = load_design(DESIGNS / "gemmini/spec")

    def load(row, width, repeat, host):
        commands = [
            dict(word=0x00B5307B, rs1=(0x3F800000 << 32) | (16 << 16) | (repeat << 8) | 1, rs2=16),
            dict(word=(2 << 25) | 0x00B5307B, rs1=host, rs2=(2 << 48) | (width << 32) | row),
        ]
        return list(replay(design, target, commands))[-1]["effects"]

    for base in (0, 8192):
        for host in (0, 0x81000000):
            result = load(base + 1, 3, 3, host)
            assert "copy" not in result and "copy_unknown" not in result
            assert [(w["rows"], w["column_start"], w["columns"]) for w in result["local_writes"]] == [
                ([base, base + 1], 6, 3), ([base, base + 2], 3, 3), ([base + 1, base + 3], 0, 3),
            ]
    assert "unknown" in load(1, 6, 3, 0x81000000)
    assert "unknown" in load(1 << 31, 3, 3, 0x81000000)
    assert "copy" in load(1, 3, 0, 0x81000000)
