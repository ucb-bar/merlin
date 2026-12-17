import pytest

from merlin.compiler.placement.timing_policy import choose, freeze


def _training(height, winner="rolling", base_cycles=100, candidate_cycles=80):
    def sample(cycles):
        return {"cycles": cycles, "commands": {"forward": {"fences": 1}},
                "elf_sha256": "a" * 64, "timing_sha256": "b" * 64,
                "program_schedule_lowering_sha256": "c" * 64}

    pair = {"samples": {"baseline": [sample(base_cycles)] * 2, "candidate": [sample(candidate_cycles)] * 2}}
    return {
        "identity": "target", "split": "train", "capture": f"{height:064x}", "runner": "d" * 64,
        "profile": {"kernel": [3, 3], "height": height}, "baseline": "direct", "selected": winner,
        "trials": {"status": "confirmed_on_runner",
                   "comparisons": [{"option": winner, "baseline": "direct", **pair}],
                   "confirmations": [{"proposed": [winner], "incumbent": ["direct"], **pair}]},
    }


def test_frozen_policy_uses_only_legal_interpolation_and_preserves_unseen_baseline():
    policy = freeze("target", [_training(8), _training(16)])

    def select(profile, legal=("rolling",)):
        return choose(policy, "target", profile, baseline="direct", legal=legal)

    assert select({"kernel": [3, 3], "height": 12}) == "rolling"
    assert select({"kernel": [3, 3], "height": 17}) == "direct"
    assert select({"kernel": [1, 1], "height": 12}) == "direct"
    assert select({"kernel": [3, 3], "height": 12}, legal=()) == "direct"
    with pytest.raises(ValueError, match="identity"):
        choose(policy, "other", {"kernel": [3, 3], "height": 12}, baseline="direct", legal=["rolling"])


def test_frozen_policy_refuses_inconsistent_or_unconfirmed_training():
    assert not freeze("target", [_training(8), _training(16, candidate_cycles=100)])["rules"]
    bad = _training(16)
    bad["trials"]["confirmations"][0]["samples"]["candidate"][0]["commands"] = {}
    assert not freeze("target", [_training(8), bad])["rules"]
    with pytest.raises(ValueError, match="independently"):
        freeze("target", [_training(8), _training(8)])
    with pytest.raises(ValueError, match="training"):
        freeze("target", [_training(8), _training(16) | {"split": "heldout"}])
    repeated_shape = _training(16) | {"profile": _training(8)["profile"]}
    assert not freeze("target", [_training(8), repeated_shape])["rules"]
