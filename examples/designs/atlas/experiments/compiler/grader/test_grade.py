"""Replay a private, previously qualified image without supplying its lowering to the agent."""

import os
import shutil
from pathlib import Path

import grade
import pytest

from merlin.common.digest import sha256_file
from merlin.contracts import load_design
from merlin.contracts.dialects.machine import encode_word_stream
from merlin.contracts.io import write_design
from merlin.verification.design_reference import ordered_fp8


@pytest.fixture
def design(monkeypatch):
    atlas = Path(__file__).resolve().parents[3]
    monkeypatch.setattr(grade, "ROOT", atlas)
    return load_design(atlas / "spec")


@pytest.fixture
def artifact():
    if "MERLIN_ATLAS_MXU0_FIXTURE" not in os.environ:
        pytest.skip("provide a private MXU0 capture with program.bin and stages/isa.mlir")
    return Path(os.environ["MERLIN_ATLAS_MXU0_FIXTURE"])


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


def test_one_image_passes_public_and_fresh_operands(prepared_design, artifact):
    design = prepared_design
    record = {"abi": grade.ABI, "artifact": "program.bin", "stages": [{"ir": "stages/isa.mlir"}]}
    image = grade.verified_image(design, artifact, record)
    result = grade.grade_image(design, image)
    assert result["image_sha256"] == sha256_file(artifact / "program.bin")
    assert result["public_words"] == result["held_out_words"] == 1024
    assert result["fidelity"] == "functional" and result["engine_build"]["pinned"]
    assert result["cycles_by_program"][grade.MAPPING] > 0
    profile = result["profile_by_program"][grade.MAPPING]
    assert profile["retired_instructions"] > 0 and profile["modeled_utilization"]["DMA0"] > 0
    assert "speedup" not in result


@pytest.mark.parametrize(("before", "after", "reason"), [
    ("word_cycles = 95 ", "word_cycles = 0 ", "RAW on mxu0.acc"),
    ('delay"(%11) {word_cycles = 35 : ui64}',
     'vload"(%11) {word_destination = 1 : ui64, word_rs1 = 5 : ui64, word_immediate = 0 : ui64}', "MrfBankWrite(1) taken"),
    ('dma_load_any"(%7) {word_local_address_register = 0 : ui64, word_channel = 1',
     'dma_load_any"(%7) {word_local_address_register = 0 : ui64, word_channel = 0', "DmaChannel(0) taken"),
    ('dma_wait_any"(%27) {word_channel = 0', 'dma_wait_any"(%27) {word_channel = 1', "DMA completion"),
], ids=["early-accumulator-read", "overlapping-register-writes", "channel-reuse", "halt-before-retirement"])
def test_schedule_feedback(prepared_design, artifact, before, after, reason):
    source = (artifact / "stages/isa.mlir").read_text()
    assert before in source
    image = encode_word_stream(prepared_design, source.replace(before, after, 1))
    with pytest.raises(ValueError) as error:
        grade.grade_image(prepared_design, image, public_only=True)
    assert reason in str(error.value)


def test_independent_final_waits_can_be_reordered(prepared_design, artifact):
    source = (artifact / "stages/isa.mlir").read_text()
    for op, old, new in ((26, 1, 0), (27, 0, 1)):
        wait = f'dma_wait_any"(%{op}) {{word_channel = '
        assert wait + str(old) in source
        source = source.replace(wait + str(old), wait + str(new))
    result = grade.grade_image(prepared_design, encode_word_stream(prepared_design, source))
    assert result["held_out_words"] == 1024


def test_matching_digest_cannot_substitute_a_host_result(design, artifact, tmp_path):
    shutil.copyfile(artifact / "stages/isa.mlir", tmp_path / "isa.mlir")
    answer = ordered_fp8(*grade.operands(design, grade.PUBLIC_SEED))
    image = tmp_path / "program.bin"
    image.write_bytes(answer.tobytes())
    record = {"abi": grade.ABI, "artifact": image.name, "image_sha256": sha256_file(image),
              "stages": [{"ir": "isa.mlir"}]}
    with pytest.raises(ValueError, match="differs from the trusted encoding"):
        grade.verified_image(design, tmp_path, record)


@pytest.mark.parametrize(("before", "after"), [
    ("word_activation = 0", "word_activation = 1"),
    ("atlas_isa.dma_store_any", "atlas_isa.dma_load_any"),
], ids=["wrong-activation", "no-writeback"])
def test_valid_instructions_with_wrong_results_fail(design, artifact, before, after):
    text = (artifact / "stages/isa.mlir").read_text()
    assert before in text
    wrong = encode_word_stream(design, text.replace(before, after))
    with pytest.raises(ValueError, match="bytes differ"):
        grade.grade_image(design, wrong)


@pytest.mark.parametrize(("before", "after", "reason"), [
    ("word_immediate = 2048", "word_immediate = 2049", "aligned to a beat"),
    ("word_immediate = 1024", "word_immediate = 1023", "whole number of beats"),
    ("word_upper_immediate = 16 ", "word_upper_immediate = 96 ", "past the end of VMEM"),
    ('dma_wait_any"(%9) {word_channel = 0', 'dma_wait_any"(%9) {word_channel = 2', "RAW on vmem"),
], ids=["unaligned-dram", "partial-beat", "vmem-bound", "read-before-retirement"])
def test_matmul_dma_contract(design, artifact, before, after, reason):
    source = (artifact / "stages/isa.mlir").read_text()
    assert before in source
    image = encode_word_stream(design, source.replace(before, after, 1))
    with pytest.raises(ValueError, match=reason):
        grade.grade_image(design, image)


def test_matmul_transfer_one_beat_past_limit(design, artifact):
    constants = design.configuration["constants"]
    size = constants["DMA_MAX_BYTES"] + constants["DMA_BEAT_BYTES"]
    # Keep the length representable in the ISA's 13-bit transfer field.
    assert size < 1 << 13
    source = (artifact / "stages/isa.mlir").read_text()
    page, offset = (size + 0x800) >> 12, size & 0xfff  # ADDI sign-extends the low 12 bits.
    source = source.replace("word_upper_immediate = 16 ", f"word_upper_immediate = {page} ", 1)
    source = source.replace("word_rs1 = 0 : ui64, word_immediate = 1024",
                            f"word_rs1 = 5 : ui64, word_immediate = {offset}", 1)
    with pytest.raises(ValueError, match=f"{size} bytes is over the DMA's limit"):
        grade.grade_image(design, encode_word_stream(design, source))
