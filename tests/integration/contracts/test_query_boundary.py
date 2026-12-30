"""Hold one archived query image fixed across a change in host normalization precision."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from merlin.verification.application_images import inventory
from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.contracts import load_design
from tests.integration.contracts.word_contractions import contraction, quantize
from tests.integration.contracts.word_replay import PINS


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_QUERY_BOUNDARY"), reason="set MERLIN_TEST_QUERY_BOUNDARY=1, MERLIN_TEST_SECTION_BUNDLE to the FP32 section bundle and "
                    "MERLIN_TEST_WORD_ARCHIVE to the whole-model capture archive (not distributed with the repository)")
def test_prefill_query_boundary(tmp_path):
    import torch
    from safetensors import safe_open

    from merlin.testgen.workload.contraction_case import build

    assert torch.backends.cpu.get_cpu_capability() == "DEFAULT"
    torch.set_num_threads(1)
    root = Path(os.environ["MERLIN_TEST_WORD_ARCHIVE"])
    images, _ = inventory(root, PINS["index_sha256"])
    base = root / "tiny_llama"
    run = json.loads((base / "execution/run.json").read_bytes())
    call = run["executor"]["calls"][0]
    assert call["mkn"] == [32, 2048, 2048]
    program, = call["programs"]
    export = base / "export"
    assert sha256_file(export / "manifest.json") == run["source_export_sha256"]
    manifest = json.loads((export / "manifest.json").read_bytes())
    file = export / "model.safetensors"
    assert sha256_file(file) == manifest["files"][file.name]["sha256"]
    with safe_open(file, framework="pt") as model:
        ids, = run["phases"]["prefill"]["inputs"]
        embedding = model.get_tensor("model.embed_tokens.weight")[ids]
        gain = model.get_tensor("model.layers.0.input_layernorm.weight")
        codes = model.get_tensor("model.layers.0.self_attn.q_proj.weight_codes").numpy()
        sw = int(model.get_tensor("model.layers.0.self_attn.q_proj.weight_scale_exp"))

    bundle = Path(os.environ["MERLIN_TEST_SECTION_BUNDLE"])
    assert sha256_file(bundle / "bundle.json") == "90a871fb0ac805466475101f88a0b33de22cf00060140d91727400125e71cf35"
    dest = tmp_path / "section"
    witness = build(load_design("examples/designs/atlas/spec"), bundle, dest, program="section_002",
                    mapping="mxu1_matmul", fqn="lm.model.layers.0.self_attn.q_proj", column=2016,
                    full_reduction=True)
    panel, = witness["panels"]
    assert panel["schedule"]["steps"] == len(panel["updates"]) == 64
    assert panel["schedule"]["completion"] == ["host"]
    src = bundle / "programs/section_002"
    with np.load(src / "inputs.npz", allow_pickle=False) as data:
        value = torch.from_numpy(data["input_0"]).reshape(32, 2048)
    with safe_open(src / "weights.safetensors", framework="pt") as model:
        weight = model.get_tensor("b_state_1")
    assert torch.equal(value, embedding.float()) and torch.equal(weight, gain.float())
    normalized = value * torch.rsqrt((value * value).mean(dim=-1, keepdim=True) + 1e-5)
    archived, sx = quantize((normalized.bfloat16() * gain).float().numpy())
    current, sc = quantize((normalized * weight).numpy())
    assert sx == sc and [sx, sw] == panel["verification"]["scale_exponents"]
    with np.load(dest / "pytorch/row_0/tensors.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(current, arrays["lhs_fp8"])
        np.testing.assert_array_equal(codes[-32:], arrays["rhs_fp8"])
        expected = arrays["result_bf16"]
    assert sha256_bytes(expected.tobytes()) == panel["updates"][-1]["result"]

    # Reuse the same image for a new input. The retained dispatch and
    # this one-launch experiment have separate operand/output identities.
    original = contraction(images, call, (archived, codes), tmp_path / "original", 4)
    operands = (current, codes[-32:])
    single = {"mkn": [32, 2048, 32], "programs": [{**program, "launches": 1}],
              "operand_sha256": [sha256_bytes(x.tobytes()) for x in operands],
              "output_sha256": sha256_bytes(expected.tobytes())}
    replayed = contraction(images, single, operands, tmp_path / "changed", 1)
    assert np.count_nonzero(archived != current) == 1072
    assert np.count_nonzero(replayed != original[:, -32:]) == 536
    write_pretty_json(tmp_path / "comparison.json", {
        "image": program["program_sha256"], "original": call["operand_sha256"],
        "changed_panel": single, "schedule": panel["schedule"], "column": panel["n"],
        "different_activation_codes": int(np.count_nonzero(archived != current)),
        "different_outputs": int(np.count_nonzero(replayed != original[:, -32:])),
    })
