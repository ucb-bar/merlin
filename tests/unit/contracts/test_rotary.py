"""Decoder rotations are properties of the application, independent of its name."""

from dataclasses import asdict

import pytest

from merlin.contracts.applications import RotaryScaling, validate_workloads


def test_rotary_bands_follow_the_declared_wavelengths():
    torch = pytest.importorskip("torch")

    from merlin.testgen.workload.fixtures import decoder_application, rotary_frequencies, verify_decoder

    decoder = dict(hidden=32, intermediate=48, heads=2, kv_heads=1, head_size=16,
                   tokens=3, past=4, rope_theta=10000, norm_epsilon=1e-5, qkv_bias=False,
                   rotary_scaling=asdict(RotaryScaling(3, 256, 1, 8)))
    row = dict(id="unseen", phases=["forward"], decoder=decoder)
    validate_workloads([row], set())
    model, inputs = decoder_application(row, seed=7)
    result = verify_decoder(row, model(*inputs))
    assert all(count > 0 for count in result["frequency_bands"].values())

    scaled = rotary_frequencies(decoder)
    raw = rotary_frequencies(dict(decoder, rotary_scaling=None))
    torch.testing.assert_close(scaled[0], raw[0])
    torch.testing.assert_close(scaled[-1], raw[-1] / 3)


@pytest.mark.parametrize("change", [{"factor": 0}, {"original_context": False},
                                    {"low_frequency_factor": 4}, {"high_frequency_factor": float("nan")},
                                    {"case": "special"}])
def test_snapshot_rejects_invalid_rotary_parameters(change):
    scaling = asdict(RotaryScaling(2, 128, 1, 4)) | change
    with pytest.raises(ValueError, match="rotary scaling"):
        validate_workloads([dict(id="independent", phases=["train"], decoder={"rotary_scaling": scaling})], set())
