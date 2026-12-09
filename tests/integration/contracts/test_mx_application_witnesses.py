"""Exercise seeded MX application arithmetic that has independent phase oracles."""

import importlib.util
from pathlib import Path

import pytest

from merlin.contracts import load_design


@pytest.fixture(scope="module")
def workloads():
    pytest.importorskip("torch")
    examples = Path(__file__).resolve().parents[3] / "examples"
    source = examples / "designs/corpus/workloads.py"
    spec = importlib.util.spec_from_file_location("workloads", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    design = load_design(examples / "designs/mx_gemmini/spec")
    return module, {item["id"]: item for item in design.application["workloads"]}


def test_llama3_rotary_uses_all_frequency_bands(workloads):
    module, declared = workloads
    profile = declared["llama31_8b"]
    scope = profile["decoder"] | {"hidden": 128, "intermediate": 144, "heads": 1, "kv_heads": 1,
                                  "tokens": 2}
    workload = profile | {"decoder": scope}
    model, inputs = module.decoder_application(workload, seed=1)
    result = model(*inputs)
    assert len(result) == len(profile["phases"])
    report = module.verify_decoder(workload, result)
    assert report["frequency_bands"] == {"unchanged": 29, "interpolated": 6, "scaled": 29}


def test_gpt_oss_router_keeps_tie_order_at_cutoff(workloads):
    module, declared = workloads
    profile = declared["gpt_oss_20b"]
    expert = profile["expert"] | {"hidden": 16, "intermediate": 32}
    workload = profile | {"expert": expert}
    model, inputs = module.expert_application(workload, seed=1)
    logits, top_k, activations, reduced = result = model(*inputs)
    assert logits.shape == (5, 32)
    assert activations[-1].shape == (5, 4, 32)
    assert reduced[-1].shape == (5, 16)
    assert top_k[0][0].tolist() == [0, 1, 2, 3]
    report = module.verify_expert(workload, result)
    assert report["tokens_with_exact_logit_ties"] >= 1
