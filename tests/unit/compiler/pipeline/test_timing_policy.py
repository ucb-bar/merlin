import pytest

from merlin.compiler.placement.timing_policy import choose, freeze


def _training(height, winner="rolling", base_cycles=100, candidate_cycles=80):
    def sample(cycles, tag):
        return {"cycles": cycles, "commands": {"forward": {"fences": 1}},
                "elf_sha256": tag * 64, "timing_sha256": "b" * 64,
                "program_schedule_lowering_sha256": ("c" if tag == "a" else "d") * 64}

    pair = {"samples": {"baseline": [sample(base_cycles, "a")] * 2, "candidate": [sample(candidate_cycles, "b")] * 2}}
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


@pytest.mark.parametrize("feature", [
    {"case": 7}, {"model": "decoder"}, {"site": "main"}, {"input_sha256": "d" * 64},
    {"mapping": "f" * 64}, {"contract": ["case", 7]}, {"kernel": [True, 3]},
    {"storage": {"lhs": {"name": "x", "case": 0}}}, {"resources": {"site": "left"}},
])
def test_receipt_selectors_are_rejected_at_training_and_selection(feature):
    samples = [_training(8), _training(16)]
    policy = freeze("target", samples)
    samples[0]["profile"].update(feature)
    with pytest.raises(ValueError, match="profile feature"):
        freeze("target", samples)
    with pytest.raises(ValueError, match="profile feature"):
        choose(policy, "target", samples[0]["profile"], baseline="direct", legal=["rolling"])


def test_frozen_preference_requires_distinct_geometry_and_executable_evidence():
    a, b = _training(8), _training(16)
    a["profile"].update(row_bytes=64, mapping="other_dot")
    b["profile"].update(row_bytes=128, mapping="other_dot")
    assert freeze("target", [a, b])["rules"]
    b["profile"]["height"] = 8
    assert not freeze("target", [a, b])["rules"]
    b["profile"]["height"] = 16
    pair = b["trials"]["comparisons"][0]["samples"]
    pair["candidate"][0]["elf_sha256"] = pair["baseline"][0]["elf_sha256"]
    assert not freeze("target", [a, b])["rules"]


def test_memory_and_resource_classes_must_match_even_at_interpolated_sizes():
    def profile(m, capacity):
        def view(name, base):
            return dict(name=name, backing="local", unit_bytes=4, capacity=capacity, alignment=2, base=base)

        return {"m": m, "mapping": "product", "tile": [8, 8, 8],
                "resources": {"operand_bytes": 8192, "accumulator_bytes": 2048},
                "storage": {"lhs": view("x", 0), "rhs": view("y", capacity), "accumulator": None}}

    policy = freeze("target", [_training(m) | {"profile": profile(m, 64)} for m in (8, 16)])
    for capacity, expected in ((64, "rolling"), (32, "direct")):
        assert choose(policy, "target", profile(12, capacity), baseline="direct", legal=["rolling"]) == expected
