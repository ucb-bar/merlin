"""A golden applies only to the numerical models for which it was computed."""

import numpy as np
import pytest

from merlin.contracts.numerics.scaled import BlockRounding
from merlin.verification.command_stream import Abstained
from merlin.verification.tile_numerics import quantize_blocks


@pytest.mark.parametrize("kwargs", [
    {"magnitude_bits": 0}, {"magnitude_bits": True}, {"magnitude_bits": 8, "poison": 0x100},
])
def test_invalid_width_or_poison(kwargs):
    with pytest.raises(ValueError):
        BlockRounding(**kwargs)


def test_require_model_only_for_a_disputed_result():
    from examples.designs.mx_gemmini.spec.nums import numerics

    policy = numerics()["policy"]
    words = np.zeros((32, 32), dtype="<u2")

    def encode(codec, driver=None):
        table = {"bits": 6, "entries": 16, "base": 0, "log_rows": 2}
        return quantize_blocks(words, policy, words.shape, 32, {"codec": codec}, table, lambda _: 28, driver=driver)

    # Zero vs [16, 0, ...] in E3M2. 16 * 16 wraps to zero in eight bits,
    # so the software model picks the lower index. Hardware retains bit 8.
    for codec, sw, hw, exponent in (("e3m2_index", 0, 0x11, 104), ("e2m1_via_e3m1", 0x77, 0xFF, 255)):
        if codec == "e2m1_via_e3m1":
            words[:, 0] = 0x7FC0
        for driver, value in (("spike", sw), ("verilator", hw)):
            packed, scales = encode(codec, driver)
            assert packed.shape == (16, 1, 32) and np.all(packed == value)
            assert scales.shape == (1, 32) and np.all(scales == exponent)
        with pytest.raises(Abstained, match="differs across"):
            encode(codec)
        with pytest.raises(Abstained, match="no block conversion"):
            encode(codec, "other")
        assert np.all(encode("e4m3fn")[0] == (127 if exponent == 255 else 0))


def test_profile_comparison_has_one_input_snapshot():
    from examples.designs.mx_gemmini.spec.nums import numerics
    from merlin.verification.tile_numerics import conversion_agreement

    words = np.zeros((32, 32), dtype="<u2")
    policy = numerics()["policy"]
    addresses = []

    def read(key):
        assert key not in addresses
        addresses.append(key)
        return 28

    table = {"bits": 6, "entries": 16, "base": 0, "log_rows": 2}
    report = conversion_agreement(words, policy, words.shape, 32, {"codec": "e3m2_index"}, table, read)
    assert len(addresses) == 8
    assert report["different_bytes"] == 512
    assert report["first"] == {"index": [0, 0, 0], "values": {"spike": 0, "verilator": 17}}
    common = conversion_agreement(words, policy, words.shape, 32)
    assert common["first"] is None and common["different_bytes"] == 0
    assert report["scale_sha256"] == common["scale_sha256"]
    assert len(set(common["codes_sha256"].values())) == 1
