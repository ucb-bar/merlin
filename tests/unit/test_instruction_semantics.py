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

DESIGNS = Path(__file__).resolve().parents[2] / "examples/designs"


def bound(name):
    if not os.environ.get("MERLIN_CIRCT_FACTS"):
        pytest.skip("set MERLIN_CIRCT_FACTS for physical command layouts")
    return load_command_binding(DESIGNS / name / "spec", Path(os.environ["MERLIN_CIRCT_FACTS"]) / name)


def test_numerical_candidates_are_not_unique_by_mnemonic():
    table = describe(load_design(DESIGNS / "atlas/spec"))
    pack = table["VFP8PACK"]
    assert pack["equations"][0]["outputs"][0]["identity"] == "fp8_pack"
    assert {c["mapping"] for c in pack["numerical_candidates"]} == {"pack_fp8", "pack_scaled"}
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


@pytest.mark.skipif(not os.environ.get("MERLIN_TEST_MX_LOADS"), reason="requires pinned Spike and RISC-V tools")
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
    flags = dict(residual_add=0, skip_execute=0, scratchpad_only=0)
    assert expand(loop, values, flags) == mesh_counts([range(j), range(k)], [range(i)])
    for key in flags:
        assert set(expand(loop, values, flags | {key: 1}).values()) == {None}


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
    assert "unbounded" in reads.evaluate(env | {"transpose_a": 1}, mask)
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


@pytest.mark.skipif(not os.environ.get("MERLIN_TEST_MX_LOADS"), reason="requires pinned Spike and RISC-V tools")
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


@pytest.mark.parametrize(("name", "mapping"), [
    ("atlas", "mxu0_matmul"), ("atlas", "mxu1_matmul"), ("mx_gemmini", "projection")])
def test_a_matrix_product_of_one_tile_has_the_words_of_the_tile(name, mapping):
    """Block scales, where the tile has them, are one."""
    import numpy as np

    from merlin.contracts.dialects.virtual import evaluate_virtual_tile, virtual_tile_signatures
    from merlin.verification.tile_numerics import matrix_product

    design, rng = load_design(DESIGNS / name / "spec"), np.random.default_rng(3)
    signature = virtual_tile_signatures(design)[mapping]
    m, n, k = signature.mnk
    left, right = (rng.choice([0, 128], shape).astype("u1") | rng.integers(48, 72, shape, "u1") for shape in ((m, k), (k, n)))
    tile = [left, right.T if signature.transposed else right]
    if signature.lane_precision:
        one = design.numerics["policy"]["operand_scale"]["bias"]
        tile = [np.pad(left, ((0, 0), (0, 1)), constant_values=one), np.pad(right, ((0, 1), (0, 0)), constant_values=one)]
    expected = evaluate_virtual_tile(design, mapping, *(part.tobytes() for part in tile))
    assert matrix_product(design, mapping, left, right).tobytes() == expected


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
    machine.issue(0, loader, book)
    values = dict(src=0, dst=512, m=32, n=64, tiled=1, resident=0, fp4=0, fp6=1, lut=1,
                  alt=0, lut_log2_rows=4, scale_dram=8192)
    with pytest.raises(Refuted, match="insufficient codebooks"):
        machine.effects(key, values)
    machine.issue(1, loader, book | dict(books=2))
    machine.effects(key, values)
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
        assert row["device_execution"] == "unmeasured"
        if name == "atlas":
            assert (folder / row["directory"] / row["image"]["directory"] / "program.bin").is_file()


@pytest.mark.parametrize("h,w,pad", [(16, 16, 1), (16, 1, 1), (1, 16, 1), (1, 1, 1), (2, 34, 0), (1, 1, 0)])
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
    values["LOOP_CONV_WS_CONFIG_2.rows"] = 3
    assert set(expand(loop, values, flags).values()) == {None}
