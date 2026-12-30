"""The MAC result is scaled before max pooling. Out-of-image samples are literal zero."""

from merlin.common.paths import repo_root
from merlin.contracts import load_design
from merlin.oot.spec_test import generator
from merlin.verification.command_cases import Generator
from merlin.verification.command_stream import Abstained, Refuted
from tests.assertions import raises


def image(**settings):
    # Two channels. The first contains only negatives and distinguishes zero from minimum padding.
    design = load_design(repo_root() / "examples/designs/gemmini/spec")
    gen = Generator(design, seed=11, inputs=bytes([249, 1, 248, 2, 252, 3, 253, 4]),
                    input_at=0x8000, output_at=0x9000, output_size=64)

    def emit(op, **fields):
        return op, gen.isa.complete(op, fields)

    config = {"host_stride_bytes": 2, "accumulator_scale_bits": 0x40000000, "pool_size": 2,
              "pool_stride": 1, "out_rows": 2, "out_columns": 2, "upper_padding": 1, "left_padding": 1,
              "pool_out_dim": 5, "pool_out_rows": 3, "pool_out_columns": 3}
    return gen.predict([
        [emit("CONFIG.load", host_stride_bytes=2, scale_bits=0x3f800000, shrink=1, block_stride=16),
         emit("MVIN.move_in", host_address=0x8000, destination_is_accumulator=1,
              destination_rows=4, destination_columns=2)],
        [emit("CONFIG.store", **(config | settings)),
         emit("MVOUT.mvout", host_address=0x9000, source_is_accumulator=1, source_read_full=0, source_rows=1, source_columns=2)],
    ])


def test_padded_pool_scales_before_max_and_preserves_pitch_holes():
    # The four corners involve three out-of-image taps. The only unpadded window is the center.
    assert image() == {
        0: 0, 1: 2, 2: 0, 3: 4, 4: 0, 5: 4,
        10: 0, 11: 6, 12: 250, 13: 8, 14: 0, 15: 8,
        20: 0, 21: 6, 22: 0, 23: 8, 24: 0, 25: 8,
    }
    with raises(Refuted, contains="two output pixels"):
        image(pool_out_dim=2)
    with raises(Refuted, contains="overlapping pooled pixels"):
        image(host_stride_bytes=1)
    with raises(Abstained, contains="no image samples"):
        image(left_padding=2)
    with raises(Abstained, contains="no image samples"):
        image(pool_out_rows=4)


def test_seeded_windows_draw_both_leading_and_trailing_padding():
    gen = generator(load_design(repo_root() / "examples/designs/gemmini/spec"), 11)
    key = "MVOUT.mvout"
    rule, = (case for case in gen.isa.forms[key]["cases"] if case["op"] == "pool")
    borders = set()
    for _ in range(24):
        case = gen.case(key, rule)
        assert case.expected and None not in case.expected.values()
        fields = dict(case.steps[case.target_step])["CONFIG.store"]
        for axis, before in (("rows", "upper_padding"), ("columns", "left_padding")):
            if fields[before]:
                borders.add(before)
            end = (fields["pool_out_" + axis] - 1) * fields["pool_stride"] + fields["pool_size"] - fields[before]
            if end > fields["out_" + axis]:
                borders.add(axis)
    assert borders == {"upper_padding", "left_padding", "rows", "columns"}
