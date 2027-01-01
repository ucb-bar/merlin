"""Native words, block occupancy and numerical controls for an isolated warp."""

from dataclasses import replace

import numpy as np
import pytest

from merlin.contracts.hardware.divergence import (
    BlockLimits,
    LanePredicate,
    MaskTrace,
    Warp,
)
from merlin.contracts.hardware.families import describe, read_family
from merlin.contracts.io import load_design
from merlin.contracts.isa.encoding import ReservedBitsError, decode, encode
from merlin.contracts.isa.rv32 import Commands, InstructionForm
from merlin.contracts.kernels import kernels
from merlin.testgen.qualification.indexed import evaluate
from merlin.testgen.qualification.resources import describe as resources


@pytest.fixture(scope="module")
def design():
    return load_design("examples/designs/muon/spec")


def test_wide_word_is_independent_of_xlen(design):
    modes = design.isa["instructions"]
    assert design.isa["xlen"] == 32
    assert {row["width"] for row in modes} == {64}
    # Native .quad words from the hwbringup_radiance_v0 example kernel, gemm_tile.S.
    for word, name, operands in (
        (0x000001D1209E3A43, "FMADD_S_DYN", {"rd": 29, "rs1": 9, "rs2": 18, "rs3": 29}),
        (0x0000000001E41203, "LW", {"rd": 9, "rs1": 30, "imm_low": 0, "imm_high": 0}),
        (0x00000001D1E40023, "SW", {"rs1": 30, "rs2": 29, "imm_low": 0, "imm_high": 0}),
        (0x0FFFFF0FF0200413, "ADDI", {"rd": 2, "rs1": 2, "imm_low": 0xFFFFF0, "imm_high": 255}),
    ):
        assert decode(modes, word) == (name, operands)
        assert encode(modes, name, operands) == word
        with pytest.raises(ReservedBitsError):
            decode(modes, word | (1 << 63))
    assert decode(modes, 0x01E41283)[0] == "LW_SHARED"
    with pytest.raises(ValueError, match="no instruction"):
        decode(modes, 0x01E41303)


def test_wide_fixed_selector_and_width_rejections():
    word = (1 << 63) + 1
    form = InstructionForm(1, width=64)
    assert form.word({"word": word}) == (2**64 - 1, word)
    Commands.by(form, "word", STOP=word)
    with pytest.raises(ValueError, match="invalid instruction"):
        Commands.by(InstructionForm(1), "word", STOP=word)
    with pytest.raises(ValueError, match="byte-aligned"):
        InstructionForm(1, width=63)


def test_barrier_legality_depends_on_occupancy(design):
    report = resources(design)["lane_probes"]["threads"]
    assert report["launches"] == [{"warps": 1, "threads": 16}, {"warps": 8, "threads": 128}]
    group = read_family(report["declaration"])
    limits = BlockLimits(8, 16, 16, barrier_scope="cluster", rename_slots=254)
    assert group == Warp(16, 8, first="taken", leader="first", block=limits,
                         selection=LanePredicate(bit=0, fallback=True), uniform_frame=True, branch="any")
    for invalid in (0, 9, True):
        with pytest.raises(ValueError, match="occupancy"):
            group.threads(invalid)
    with pytest.raises(ValueError, match="active warp"):
        group.block.barrier(2, 0, (0, 1, 2))
    with pytest.raises(ValueError, match="barrier ID"):
        group.block.barrier(2, 16, (0, 1))
    barrier = group.block.barrier(2, 15, (0, 1))
    assert not barrier.arrive(0, 0)
    with pytest.raises(ValueError, match="missing"):
        barrier.finish()
    assert barrier.arrive(1, 0)
    barrier.finish()

    other = Warp(7, block=BlockLimits(6, 3, 2))
    assert read_family(describe(other)).threads(4) == 28
    with pytest.raises(ValueError, match="active warp"):
        other.block.barrier(4, 2, (0, 1, 2))


def test_pointwise_policy_and_boundaries(design):
    from merlin.contracts.numerics.integer import Int, ThreadMath, Wrap

    word = ThreadMath(word=Int(16), integer=Wrap())
    assert word.threads(7) == ThreadMath(Int(16), Wrap()).threads(7)
    assert len(replace(word, integer=Wrap(signed_minmax=True)).threads(7)) == 5
    with pytest.raises(TypeError, match="thread word"):
        ThreadMath(word=16, integer=Wrap())
    eq = {k.name: k.equation for k in kernels(design)}
    x = np.full(16, 2**31 - 1, np.int32)
    y = np.full(16, 2, np.int32)
    np.testing.assert_array_equal(evaluate(eq["mul_int32"], (x, y)), np.full(16, -2, np.int32))
    a, b = np.ones(16, np.float32), np.full(16, 2.0**-24, np.float32)
    a[1] = np.nextafter(a[1], np.float32(2))
    a[2] = b[2] = -0.0
    result = evaluate(eq["add_float32"], (a, b)).view(np.uint32)
    assert list(result[:3]) == [0x3F800000, 0x3F800002, 0x80000000]
    with pytest.raises(ValueError, match="policies"):
        evaluate(replace(eq["add_float32"], numerical_policy="dynamic"), (a, b))
    a[3] = np.nan
    with pytest.raises(ValueError, match="finite inputs"):
        evaluate(eq["add_float32"], (a, b))


def test_global_and_shared_words_use_the_active_lane_register(design):
    from merlin.contracts.authored import _call_bundled
    from merlin.contracts.isa.command_binding import _spec_layout
    from merlin.contracts.isa.effect_memory import footprints

    doc, _ = _call_bundled("examples/designs/muon/spec", "command_binding")
    layouts = {row["id"]: _spec_layout(row, doc["spec"]["host_registers"]) for row in design.isa["instructions"]}
    for key, prefix in (("memory_reads", "LW"), ("memory_writes", "SW")):
        effects = footprints(doc[key], layouts, set(layouts), design)
        for name, space in ((prefix, "global"), (prefix + "_SHARED", "shared")):
            # The core computes base - 16 in 32 bits. The tile forwards the low 31.
            for base, expected in ((32, 16), (8, 0x7FFFFFF8), (0x40000020, 0x40000010),
                                   (0x80000020, 16), (0xC0000020, 0x40000010)):
                result = effects[name].evaluate({"rs1": base, "imm_low": 0xFFFFF0, "imm_high": 255}, 0xFFFFFFFF)
                if space == "shared":
                    expected &= ~0x40000000
                    if expected >= 128 * 1024:
                        assert "unbounded" in result
                        continue
                assert result["ranges"] == [[expected, expected + 4]]
                assert result["regions"][0]["name"] == space


def test_runtime_callback_is_separate_from_the_isa():
    from pathlib import Path

    from merlin.contracts.authored import load_systems

    (solo,), _ = load_systems(Path("examples/designs/muon/spec"))
    (system,), _ = load_systems(Path("examples/designs/radiance/spec"))
    core = solo.component("simt")
    callback = core.callback
    assert callback == system.component("simt").callback
    assert callback.arguments == ("arg", "thread_id", "threads_per_block", "block_id")
    assert dict(callback.fences) == {"fence": "global", "smem_fence": "shared"}
    assert callback.launch not in core.commands
    with pytest.raises(ValueError, match="index cannot represent"):
        replace(core, callback=replace(callback, index_bits=7))
    with pytest.raises(ValueError, match="warp engine"):
        replace(core, callback=replace(callback, engine="absent"))
    with pytest.raises(ValueError, match="fence scopes"):
        replace(callback, fences=(("a", "global"), ("b", "global")))


def test_native_poll_loop_encodings(design):
    modes = design.isa["instructions"]
    for word, name in (
        (0x000003300000000F, "FENCE_RW"),
        (0x000000000002000F, "FENCE_I"),
        (0x000000000004000F, "FENCE_SHARED"),
        (0x0000000013746C0B, "WARP_SPLIT_NOT"),
        (0x00000003739A020B, "PRED_NOT"),
        (0x0000CC4000046E73, "READ_TMASK"),
    ):
        op, args = decode(modes, word)
        assert op == name and encode(modes, op, args) == word
        with pytest.raises(ValueError):
            decode(modes, word | 1 << 63)
    with pytest.raises(ValueError):
        decode(modes, 0x0000C00000020073)  # Unimplemented-instruction trap.


def test_split_join_and_uniform_stack_frames(design):
    modes = {m["id"]: m for m in design.isa["instructions"]}
    for op in ("WARP_SPLIT", "WARP_SPLIT_NOT"):
        assert [(r["field"], r["access"]) for r in modes[op]["register_operands"]] == [("rs1", "read")]
    assert not modes["WARP_JOIN"].get("register_operands")
    assert "BAR" not in modes
    with pytest.raises(ValueError, match="no instruction"):
        decode(modes.values(), (4 << 17) | 0x0B)
    # A non-zero unused slot is preserved through a binary round trip.
    name, operands = decode(modes.values(), 0x13746C0B)
    assert operands["rd"] == 54 and encode(modes.values(), name, operands) == 0x13746C0B

    group = read_family(resources(design)["lane_probes"]["threads"]["declaration"])
    trace = MaskTrace(group, 0xF)
    marker = trace.split(0b111)
    assert trace.active == 0b111  # Taken path first even if it has more lanes.
    saved = [trace.split(0b111) for _ in range(7)]
    with pytest.raises(ValueError, match="stack full"):
        trace.split(0)
    for entry in reversed(saved):
        assert trace.join(entry) and trace.active == 0b111
    assert not trace.join(marker) and trace.active == 0b1000
    assert trace.join(marker) and trace.active == 0xF
    trace.finish()
    with pytest.raises(ValueError, match="unmatched"):
        trace.join(marker)


def test_wide_shift_and_register_domains(design):
    modes = design.isa["instructions"]
    args = {"rd": 3, "rs1": 1, "shift": 1}
    assert encode(modes, "SRAI", args) == 0x02000010001A0613
    # Moving funct7 just above shamt silently executes SRLI in Cyclotron.
    with pytest.raises(ReservedBitsError):
        decode(modes, 0x00004010001A0613)
    values = {"rd": 127, "rs1": 0, "imm_low": 0xFFFFFF, "imm_high": 255}
    assert decode(modes, encode(modes, "ADDI", values)) == ("ADDI", values)
    for key in ("rd", "rs1"):
        with pytest.raises(ValueError, match="bounds"):
            encode(modes, "ADDI", {**values, key: 128})
