"""Replay a private, previously qualified image without supplying its lowering to the agent."""

import os
import shutil
from pathlib import Path

import grade
import pytest

from merlin.common.digest import sha256_file
from merlin.contracts import load_design
from merlin.contracts.dialects.machine import encode_word_stream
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


def test_host_answer_is_not_a_device_artifact(design, tmp_path):
    record = {"abi": grade.ABI, "artifact": "output.bin", "stages": [{"ir": "isa.mlir"}]}
    (tmp_path / "output.bin").write_bytes(bytes(2048))
    (tmp_path / "isa.mlir").write_text("builtin.module {}")
    with pytest.raises(ValueError, match="invalid device instruction stream"):
        grade.verified_image(design, tmp_path, record)


def test_one_image_passes_public_and_fresh_operands(design, artifact):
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
