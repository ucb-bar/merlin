"""Tie a changed cache entry to its first physical use and the final greedy projection."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from merlin.verification.application_images import inventory
from merlin.common.digest import sha256_bytes, sha256_file
from tests.integration.contracts.word_contractions import contraction, quantize
from tests.integration.contracts.word_replay import PINS


def _records(base, summary, name):
    file = base / name
    assert sha256_file(file) == summary["record_sha256"][name]
    return [json.loads(line) for line in file.read_bytes().splitlines()]


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_CACHE_REPLAY"), reason="set MERLIN_TEST_CACHE_REPLAY to the saved paired decode replay (cpu.json and its records) and "
                    "MERLIN_TEST_WORD_ARCHIVE to the whole-model capture archive (not distributed with the repository)")
def test_greedy_decode_and_single_key_change(tmp_path):
    import torch
    from safetensors.torch import load_file

    def digest(tensor):
        return sha256_bytes(tensor.contiguous().view(torch.uint8).numpy().tobytes())

    root = Path(os.environ["MERLIN_TEST_WORD_ARCHIVE"])
    images, report = inventory(root, PINS["index_sha256"])
    base = Path(os.environ["MERLIN_TEST_CACHE_REPLAY"])
    assert sha256_file(base / "cpu.json") == "764abacef2c511c411d08ddae782da4e66b66619765bcbb3184b7be3fbb9a64e"
    summary = json.loads((base / "cpu.json").read_bytes())
    assert summary["archived_run"] == report["models"]["tiny_llama"]["receipt_sha256"]
    run = json.loads((root / "tiny_llama/execution/run.json").read_bytes())
    calls = run["executor"]["calls"]
    rows = _records(base, summary, "replay.jsonl")
    negative = _records(base, summary, "negative.jsonl")
    assert len(rows) == 4686 and len(negative) == 1562
    outputs = {}
    for offset, phase in enumerate(("prefill", "decode", "greedy", "greedy-bad")):
        info = summary["phases"][phase]
        for suffix in ("", "-scalar"):
            assert sha256_file(base / f"{phase}{suffix}.safetensors") == info["output_sha256"]
        values = load_file(base / f"{phase}.safetensors")
        outputs[phase] = values
        assert int(values["logits"].argmax()) == info["top_id"]
        if offset < 2:
            assert info["output_sha256"] == run["phases"][phase]["reference_sha256"]
        else:
            assert info["input"] == [summary["phases"]["prefill"]["top_id"]] == [29963]
        if offset:
            previous = outputs["prefill"]["cache"].clone()
            if phase == "greedy-bad":
                previous[0, 0, 0, 0] = 0
            assert digest(previous) == info["cache_in"]
            previous[:, :, :, 32] = values["cache"][:, :, :, 32]
            assert digest(previous) == info["cache_sha256"] == digest(values["cache"])
        records = negative if phase == "greedy-bad" else rows[offset*1562:(offset+1)*1562]
        for j, record in enumerate(records, start=1562 if offset else 0):
            assert (record["phase"], record["index"]) == (phase, j)
            entry = record["record"]
            assert entry["qualification_sha256"] == summary["native_requalification"]
            for field in ("mkn", "programs", "npu_model", "numerics"):
                assert entry[field] == calls[j][field]
            if offset < 2:
                for field in ("operand_sha256", "output_sha256"):
                    assert entry[field] == calls[j][field]

    greedy = rows[3124:]
    for field, count in (("operand_sha256", 1511), ("output_sha256", 1510)):
        different = [i for i, (a, b) in enumerate(zip(greedy, negative, strict=True))
                     if a["record"][field] != b["record"][field]]
        assert different[0] == 3 and len(different) == count
    for key, count in (("cache", 10375), ("logits", 31199)):
        a, b = (outputs[name][key].view(torch.int16) for name in ("greedy", "greedy-bad"))
        assert int((a != b).sum()) == count
    assert summary["phases"]["greedy"]["top_id"] == summary["phases"]["greedy-bad"]["top_id"] == 29889

    # Re-encode the first key head from the cache and execute both images on the same query.
    results = []
    with np.load(base / "greedy-1565.npz", allow_pickle=False) as data:
        query = data["a"]
    for name, record in (("greedy", greedy[3]), ("greedy-bad", negative[3])):
        keys, scale = quantize(outputs[name]["cache"][0, 0, 0].float().numpy())
        assert scale == record["exponents"][1]
        results.append(contraction(images, record["record"], (query, keys), tmp_path / name, 2))
    assert results[0][0, 0] != results[1][0, 0] == 0
    np.testing.assert_array_equal(results[0][:, 1:], results[1][:, 1:])

    # Last layer, all 2,048 columns. Carry the live partial sums between three images per tile.
    call = greedy[-1]["record"]
    assert call["mkn"] == [1, 5632, 2048] and [p["launches"] for p in call["programs"]] == [64, 64, 64]
    with np.load(base / "greedy-3123.npz", allow_pickle=False) as data:
        actual = contraction(images, call, (data["a"], data["b"]), tmp_path / "down", 4)
        np.testing.assert_array_equal(actual, data["y"])
