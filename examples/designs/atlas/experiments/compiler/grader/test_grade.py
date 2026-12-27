"""Replay a private, previously qualified image without supplying its lowering to the agent."""

import json
import os
import shutil
import struct
from pathlib import Path

import grade
import pytest
import speed

from merlin.common.digest import sha256_file
from merlin.contracts import load_design
from merlin.contracts.io import write_design
from merlin.contracts.isa import decode, encode
from merlin.oot import engines
from merlin.oot.engines import declarations
from merlin.verification.design_reference import ordered_fp8


@pytest.fixture
def design(monkeypatch):
    atlas = Path(__file__).resolve().parents[3]
    monkeypatch.setattr(grade, "ROOT", atlas)
    return load_design(atlas / "spec")


@pytest.fixture
def artifact(design):
    if "MERLIN_ATLAS_MXU0_FIXTURE" not in os.environ:
        pytest.skip("provide a qualified single-product compilation")
    path = Path(os.environ["MERLIN_ATLAS_MXU0_FIXTURE"])
    # The bare product region of a placed run uses the same three physical slots.
    stage = "stages/isa.mlir"
    if (path / "compile.json").is_file():
        stage = json.loads((path / "compile.json").read_text())["stages"][-1]["ir"]
    record = {"abi": grade.ABI, "artifact": "program.bin", "stages": [{"ir": stage}]}
    return grade.verified_image(design, path, record)


@pytest.fixture
def word(design):
    def instruction(name, **fields):
        return encode(design.isa["instructions"], name, fields).to_bytes(4, "little")
    return instruction


@pytest.fixture
def penguin(design):
    if not os.environ.get("MERLIN_PENGUIN_MODEL"):
        pytest.skip("set MERLIN_PENGUIN_MODEL and MERLIN_EXT_PENGUIN to the pinned simulator")
    return design


@pytest.fixture
def prepared_design(design, tmp_path, monkeypatch):
    if "MERLIN_RTL_FACTS" not in os.environ:
        pytest.skip("provide extracted Atlas RTL facts for the issued-path check")
    write_design(design, tmp_path / "spec")
    shutil.copyfile(grade.ROOT / "cca.json", tmp_path / "cca.json")
    (tmp_path / "sims").symlink_to(grade.ROOT / "sims")
    (tmp_path / "facts").symlink_to(Path(os.environ["MERLIN_RTL_FACTS"]).resolve())
    monkeypatch.setattr(grade, "ROOT", tmp_path)
    return design


def test_host_answer_is_not_a_device_artifact(design, tmp_path):
    record = {"abi": grade.ABI, "artifact": "output.bin", "stages": [{"ir": "isa.mlir"}]}
    (tmp_path / "output.bin").write_bytes(bytes(2048))
    (tmp_path / "isa.mlir").write_text("builtin.module {}")
    with pytest.raises(ValueError, match="invalid device instruction stream"):
        grade.verified_image(design, tmp_path, record)


def test_device_frame_is_independent_of_golden(design, tmp_path):
    from types import SimpleNamespace

    import numpy as np
    from placed import frame, readbacks
    from xdsl.dialects.builtin import FunctionType, TensorType, bf16

    tile = TensorType(bf16, (32, 32))
    signature = FunctionType.from_lists([tile], [tile])
    slot = {"index": 0, "address": grade.A_BASE, "bytes": 2048, "dtype": "bf16", "layout": "bf16_column_halves"}
    abi = {"inputs": [slot], "outputs": [dict(slot, address=grade.A_BASE + 2048)]}
    zeros, ones = bytes(2048), b"\x80\x3f" * 1024
    start, initial, expected = frame([ones], [ones], abi, signature, design)
    _, other, changed = frame([ones], [zeros], abi, signature, design)
    offset = abi["outputs"][0]["address"] - start
    assert initial == other and initial[offset:offset + 2048] == b"\xff" * 2048
    assert expected[offset:offset + 2048] == ones and changed[offset:offset + 2048] == zeros

    # Read actual planes back in port order. Uniform tiles cannot detect a swapped half.
    signature = FunctionType.from_lists([tile], [tile, tile])
    abi["outputs"].append(dict(slot, index=1, address=grade.A_BASE + 4096))
    values = np.arange(2048, dtype="<u2").reshape(2, 32, 32)
    _, _, result = frame([ones], [x.tobytes() for x in values], abi, signature, design)
    (tmp_path / "final.bin").write_bytes(result)
    image = SimpleNamespace(abi=abi, record={"mapping": grade.MAPPING})
    assert np.array_equal(list(readbacks(image, design, tmp_path)), values)


def test_one_image_passes_public_and_fresh_operands(prepared_design, artifact, tmp_path):
    result = grade.grade_image(prepared_design, artifact)
    fixture = Path(os.environ["MERLIN_ATLAS_MXU0_FIXTURE"])
    assert result["image_sha256"] == sha256_file(fixture / "program.bin")
    assert result["public_words"] == result["held_out_words"] == 1024
    assert result["fidelity"] == "functional" and result["engine_build"]["pinned"]
    assert result["cycles_by_program"][grade.MAPPING] > 0
    profile = result["profile_by_program"][grade.MAPPING]
    assert profile["retired_instructions"] > 0 and profile["modeled_utilization"]["DMA0"] > 0
    assert "speedup" not in result
    traffic = speed.write_case(tmp_path, artifact, prepared_design, 0)["cca"]
    assert traffic["dma_read_bytes"] == traffic["dma_write_bytes"] == 2048
    assert traffic["vloads"] == traffic["vstores"] == 2
    assert traffic["dma_waits"] and traffic["programmed_delay_cycles"]


def test_product_frame_protects_inputs_and_padding(design):
    a, w = grade.operands(design, 0)
    initial, expected = grade.buffers(design, 0)
    weight = grade.W_BASE - grade.A_BASE
    output = grade.C_BASE - grade.A_BASE
    assert initial[:a.size] == a.tobytes()
    assert initial[weight:weight + w.size] == w.T.tobytes()
    assert initial[:output] == expected[:output]
    assert initial[output:output + 2048] == b"\xff\x7f" * 1024
    assert initial[output + 2048:] == expected[output + 2048:] == b"\xa5" * 32


def test_schedule_feedback(penguin, word):
    push = word("VMATPUSH_W_MXU0", source=2, weight_slot=0)
    mul = word("VMATMUL_MXU0", activation=1, weight_slot=0, accumulator=0)
    pop = word("VMATPOP_BF16_MXU0", destination=0, accumulator=0)
    load = word("VLOAD", destination=1, rs1=0, immediate=0)
    product = push + word("DELAY", cycles=33) + mul
    for seq, reason in ((product + pop, "RAW on mxu0.acc"),
                        (product + word("DELAY", cycles=95) + pop + load, "MrfBankWrite(1) taken")):
        with pytest.raises(ValueError) as error:
            grade.grade_image(penguin, seq + word("ECALL"), public_only=True)
        assert reason in str(error.value)


def run_vector(design, directory, code, start, initial, expected):
    image = directory / "program.bin"
    image.write_bytes(code)
    (directory / "initial.bin").write_bytes(initial)
    (directory / "expected.bin").write_bytes(expected)
    option = declarations.option(grade.ROOT / "sims", "penguin-functional")
    engine = grade.penguin_frame(option, start, len(initial))
    declarations.check(engine, None)
    result = engines.Outcome("vector", "vector", {}, False)
    with engine.hold():
        engine.execute(None, [engines.Job(image, directory, design.name, result)], timeout_s=30)
    return result


@pytest.mark.parametrize("issue", [32, 33])
def test_vload_and_scale_share_a_physical_write_port(penguin, word, tmp_path, issue):
    load = word("VLOAD", destination=0, rs1=0, immediate=0)
    scale = word("VMUL_BF16", destination=32, lhs=8, rhs=10)
    drain = word("DELAY", cycles=127) + word("ECALL")
    # m0 writes bank 0 through cycle 34. m32 starts writing two cycles after issue.
    code = load + word("DELAY", cycles=issue - 2) + scale + drain
    result = run_vector(penguin, tmp_path, code, grade.A_BASE, bytes(32), bytes(32))
    if issue == 32:
        assert not result.passed and "MrfBankWrite(0) taken" in result.detail
    else:
        assert result.passed, result.detail


def test_attention_pack_preserves_the_difference_between_bf16_and_fp32_softmax(penguin, word, tmp_path):
    """Thirty equal keys suffice to disprove an exact VPU replacement for host softmax."""
    import numpy as np

    from merlin.contracts.numerics.recipes import scaled_recipe
    from merlin.verification.design_reference import scaled_fp8

    shift = scaled_recipe(penguin, "mxu1_matmul", recipe="tile_static")["probability"]
    limit = penguin.reduction_policy("mxu1_matmul")["encoding"]["finite_max"]
    valid = np.arange(32) < 30

    # The reciprocal table at 30 yields 17/512. FP32 keeps 1/30 through normalization.
    def packed(p):
        return scaled_fp8(np.where(valid, p, 0.)[None, :], limit, rule=shift)[0]

    expected = packed(17 / 512)
    assert expected[0, 0] == 0x50 and packed(1 / 30)[0, 0] == 0x51

    # Two consecutive 32x16 planes. VFP8PACK preserves their physical order.
    def planes(row):
        return np.repeat(row.reshape(2, 1, 16), 32, axis=1).tobytes()

    guard = b"\x5a" * 32
    start = grade.A_BASE - len(guard)
    frame = guard + planes(np.where(valid, 0, 0xff80).astype("<u2"))  # max-subtracted scores, masked by -inf
    initial = frame + b"\xff" * 1024 + guard
    wait = word("DMA_WAIT_ANY", channel=0)
    dma = {"channel": 0, "local_address_register": 0, "host_address_register": 1, "size_register": 2}
    gap = word("DELAY", cycles=127)
    code = b"".join((
        word("DMA_CONFIG_ANY", channel=0, host_base_register=0),
        word("LUI", rd=1, upper_immediate=grade.A_BASE >> 12),
        word("ADDI", rd=2, rs1=0, immediate=1024), word("ADDI", rd=2, rs1=2, immediate=1024),
        word("DMA_LOAD_ANY", **dma), wait, word("SELI", scale_register=1, scale_bits=127 + shift),
        word("VLOAD", destination=0, rs1=0, immediate=0), gap, word("VLOAD", destination=1, rs1=0, immediate=8), gap,
        word("VEXP", destination=2, source=0), gap, word("VREDSUM_ROW_BF16", destination=4, source=2), gap,
        word("VRECIP_BF16", destination=6, source=4), gap, word("VMUL_BF16", destination=8, lhs=2, rhs=6), gap,
        word("VFP8PACK", destination=10, source=8, scale_register=1), gap, word("VSTORE", source=10, rs1=0, immediate=0), gap,
        word("ADDI", rd=1, rs1=1, immediate=1024), word("ADDI", rd=1, rs1=1, immediate=1024),
        word("ADDI", rd=2, rs1=0, immediate=1024), word("DMA_STORE_ANY", **dma), wait, word("ECALL")))
    result = run_vector(penguin, tmp_path, code, start, initial, frame + planes(expected) + guard)
    assert result.passed, result.detail


def test_dma_retirement_past_the_default_trace_limit(prepared_design, tmp_path, word):
    prefix = word("DELAY", cycles=0) * 5001
    halt = word("ECALL")
    events = grade.issued_events(prepared_design, prefix + halt, tmp_path)
    assert sum(event["name"] == "DELAY" for event in events) == 5001
    load = word("DMA_LOAD_ANY", channel=0, local_address_register=0, host_address_register=2, size_register=3)
    with pytest.raises(ValueError, match="DMA completion"):
        grade.issued_events(prepared_design, prefix + load + halt, tmp_path)


def test_lsu_drain_holds_the_last_plane_of_a_pair(prepared_design, tmp_path, word):
    load = word("VLOAD", destination=29, rs1=0, immediate=0)
    store = word("VSTORE", source=29, rs1=0, immediate=8)
    pop = word("VMATPOP_BF16_MXU1", destination=28, accumulator=0)
    unrelated = word("VMATPOP_BF16_MXU1", destination=26, accumulator=0)
    halt = word("ECALL")
    # DELAY issues at +1, then holds issue for 32 more cycles. The last response is still pending at +34.
    short = word("DELAY", cycles=32)
    for producer, consumer in ((load, store), (store, pop), (load, load), (store, store)):
        with pytest.raises(ValueError, match="LSU.*35"):
            grade.issued_events(prepared_design, producer + short + consumer + halt, tmp_path)
        nop = word("ADDI", rd=0, rs1=0, immediate=0)
        grade.issued_events(prepared_design, producer + short + nop + consumer + halt, tmp_path)
    grade.issued_events(prepared_design, store + short + unrelated + halt, tmp_path)
    # VLOAD does not wait for readers in ScalarCore's register tracker.
    grade.issued_events(prepared_design, store + short + load + halt, tmp_path)


def test_independent_final_waits_and_aperture(prepared_design, tmp_path, word):
    def pair(offset):
        return (word("LUI", rd=1, upper_immediate=grade.A_BASE >> 12)
                + word("ADDI", rd=1, rs1=1, immediate=offset)
                + word("ADDI", rd=2, rs1=0, immediate=1024)
                + word("ADDI", rd=3, rs1=0, immediate=1024)
                + b"".join(word("DMA_LOAD_ANY", channel=i, local_address_register=reg, host_address_register=1,
                                size_register=2) for i, reg in enumerate((0, 3))))

    def waits(*channels):
        return b"".join(word("DMA_WAIT_ANY", channel=i) for i in channels) + word("ECALL")

    for order in ((0, 1), (1, 0)):
        report = speed.write_case(tmp_path, pair(0) + waits(*order), prepared_design, 0)
        assert report["cca"]["dma_waits"] == 2
    with pytest.raises(ValueError, match="DMA completion"):
        speed.write_case(tmp_path, pair(0) + waits(1), prepared_design, 0)
    for offset, reason in ((4096 - 32, "aperture"), (1, "aligned beats")):
        with pytest.raises(ValueError, match=reason):
            speed.write_case(tmp_path, pair(offset) + waits(1, 0), prepared_design, 0)


def test_matching_digest_cannot_substitute_a_host_result(design, tmp_path):
    (tmp_path / "isa.mlir").write_text('builtin.module { %0 = "atlas_isa.start"() : () -> !atlas_isa.state '
                                      '"atlas_isa.ecall"(%0) : (!atlas_isa.state) -> !atlas_isa.state }')
    answer = ordered_fp8(*grade.operands(design, grade.PUBLIC_SEED))
    image = tmp_path / "program.bin"
    image.write_bytes(answer.tobytes())
    record = {"abi": grade.ABI, "artifact": image.name, "image_sha256": sha256_file(image),
              "stages": [{"ir": "isa.mlir"}]}
    with pytest.raises(ValueError, match="differs from the trusted encoding"):
        grade.verified_image(design, tmp_path, record)


def test_valid_instructions_with_wrong_results_fail(design, artifact, word):
    ops = [decode(design.isa["instructions"], value) for value, in struct.iter_unpack("<I", artifact)]
    for name in ("VMATMUL_MXU0", "DMA_STORE_ANY"):
        i = next(i for i, (op, _) in enumerate(ops) if op == name)
        _, fields = ops[i]
        if name == "VMATMUL_MXU0":
            wrong = word(name, **{**fields, "activation": fields["activation"] ^ 1})
        else:
            wrong = word("DMA_LOAD_ANY", **fields)
        with pytest.raises(ValueError, match="bytes differ"):
            grade.grade_image(design, artifact[:4 * i] + wrong + artifact[4 * i + 4:])


def test_extra_store_cannot_overwrite_input_padding(penguin, artifact, tmp_path, word):
    """An exact product is insufficient if a later transfer corrupts the rest of the frame."""
    extra = (word("LUI", rd=1, upper_immediate=grade.A_BASE >> 12)
             + word("ADDI", rd=1, rs1=1, immediate=1024)
             + word("ADDI", rd=2, rs1=0, immediate=32)
             + word("DMA_STORE_ANY", channel=0, local_address_register=0, host_address_register=1, size_register=2)
             + word("DMA_WAIT_ANY", channel=0))
    image = tmp_path / "program.bin"
    assert artifact[-4:] == word("ECALL")
    image.write_bytes(artifact[:-4] + extra + artifact[-4:])
    work = tmp_path / "case"
    with pytest.raises(ValueError, match="bytes differ"):
        grade.execute(penguin, image, work, grade.PUBLIC_SEED)
    actual = (work / "actual.bin").read_bytes()
    expected = (work / "expected.bin").read_bytes()
    assert actual[1024:1056] != expected[1024:1056] and actual[1056:] == expected[1056:]


def test_matmul_dma_contract(penguin, word):
    constants = penguin.configuration["constants"]
    burst = constants["DMA_MAX_BYTES"] + constants["DMA_BEAT_BYTES"]

    def init(reg, value):
        return (word("LUI", rd=reg, upper_immediate=(value + 0x800) >> 12)
                + word("ADDI", rd=reg, rs1=reg, immediate=value & 0xfff))

    load = word("DMA_LOAD_ANY", channel=0, local_address_register=2, host_address_register=1, size_register=3)
    read = word("VLOAD", destination=0, rs1=0, immediate=0)
    for offset, local, size, suffix, reason in [
        (1, 0, 1024, b"", "aligned to a beat"),
        (0, 0, 1023, b"", "whole number of beats"),
        (0, constants["VMEM_BYTES"] // 4, 1024, b"", "past the end of VMEM"),
        (0, 0, burst, b"", f"{burst} bytes is over the DMA's limit"),
        (0, 0, 1024, read, "RAW on vmem"),
        (0, 0, 1024, load, "DmaChannel(0) taken"),
    ]:
        setup = init(1, grade.A_BASE + offset) + init(2, local) + init(3, size)
        with pytest.raises(ValueError) as error:
            grade.grade_image(penguin, setup + load + suffix + word("ECALL"), public_only=True)
        assert reason in str(error.value)
