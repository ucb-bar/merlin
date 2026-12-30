"""Use the same action projection on real flow states and a one-bit perturbation."""

import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from merlin.verification.application_images import inventory
from merlin.common.digest import sha256_bytes, sha256_file
from merlin.contracts.numerics.anchored import anchored_tile
from tests.integration.contracts.word_contractions import contraction, quantize
from tests.integration.contracts.word_replay import PINS

pytestmark = pytest.mark.skipif(not os.getenv("MERLIN_TEST_ACTION_BOUNDARY"), reason="set MERLIN_TEST_ACTION_BOUNDARY=1 and MERLIN_TEST_WORD_ARCHIVE to the whole-model capture archive (not distributed with the repository)")


def _digest(array):
    return sha256_bytes(array.tobytes())


def _buffer(z, name, code, shape, strides, dtype):
    entry = json.loads(z.read("model/data/weights/model_weights_config.json"))["config"][name]
    meta = entry["tensor_meta"]
    assert not entry["use_pickle"] and meta["dtype"] == code and meta["storage_offset"] == {"as_int": 0}
    assert tuple(v["as_int"] for v in meta["sizes"]) == shape
    assert tuple(v["as_int"] for v in meta["strides"]) == strides
    return np.frombuffer(z.read("model/data/weights/" + entry["path_name"]), dtype).reshape(shape)


def _graph(base, name, step):
    path = base / "compiled_phases/mixed" / name / "program.json"
    assert sha256_file(path) == step["program_sha256"]
    graph = json.loads(path.read_bytes())
    pt2 = base / "graphs" / name / "model.pt2"
    assert sha256_file(pt2) == graph["source_sha256"]
    return graph, pt2


def _projection(base, run, node, k, n):
    graph, pt2 = _graph(base, "denoise", run["steps"][0])
    device = next(x for x in graph["instructions"] if x["target"] == "device")
    assert device["key"] == node
    with ZipFile(pt2) as z:
        module = json.loads(z.read("model/models/model.json"))["graph_module"]
        pack, product = module["graph"]["nodes"][:2]
        assert pack["target"] == "torch.ops.atlas.quantize_act.default"
        assert pack["inputs"][0]["arg"] == {"as_tensor": {"name": graph["inputs"][0]}}
        assert [x["arg"] for x in pack["inputs"][1:]] == [
            {"as_string": "dynamic"}, {"as_string": "tensor"}, {"as_string": "ref"},
            {"as_none": True}, {"as_string": "uint8"},
        ]
        assert product["target"] == "torch.ops." + device["op"]
        assert [x["arg"] for x in product["inputs"][:2]] == pack["outputs"]
        weight = product["inputs"][2]["arg"]["as_tensor"]["name"]
        binding, = (s["buffer"]["buffer_name"] for s in module["signature"]["input_specs"]
                    if "buffer" in s and s["buffer"]["arg"]["name"] == weight)
        assert binding == graph["bindings"][device["reads"][2]]
        return _buffer(z, binding, 1, (n, k), (k, 1), "u1")


def _live_states(folder, base, run, x):
    """Recompute all ten Euler updates and the final host-only physical conversion."""
    import torch
    from safetensors.torch import load_file

    tensors = load_file(folder / "live.safetensors")
    for i, digest in enumerate(run["live_kv_sha256"]):
        assert _digest(tensors[f"kv{i}"].view(-1).view(dtype=torch.uint16).numpy()) == digest
    for i, step in enumerate(run["steps"]):
        v = tensors[f"v{i}"].numpy()
        assert _digest(x) == step["x_t_sha256"] == _digest(tensors[f"flow{i}"].numpy())
        assert _digest(v) == step["velocity_sha256"]
        assert np.float32(1 - i * 0.1) == step["t"][0]
        yield x
        x = x + np.float32(-0.1) * v
    _, pt2 = _graph(base, "action_decode", run["action_decode"])
    with ZipFile(pt2) as z:
        mean, std = (_buffer(z, name, 7, (14,), (1,), "<f4") for name in ("mean", "std"))
    gold = base / "reference/actions.safetensors"
    assert sha256_file(gold) == sha256_file(folder / "actions.safetensors") == run["output"]["sha256"]
    outputs = load_file(gold)
    policy = x[:, :, :14]
    assert _digest(x) == _digest(outputs["flow"].numpy())
    assert _digest(policy) == _digest(outputs["policy_actions"].numpy())
    assert _digest(policy * std + mean) == run["output"]["dataset_actions_sha256"]


def test_action_flow_boundary(tmp_path):
    root = Path(os.environ["MERLIN_TEST_WORD_ARCHIVE"])
    images, inventory_report = inventory(root, PINS["index_sha256"])
    base = root / "smolvla"
    plan = base / "compiled_phases/result.json"
    assert sha256_file(plan) == inventory_report["models"][base.name]["receipt_sha256"]
    run = json.loads(plan.read_bytes())
    comparison = base / "comparison.json"
    assert sha256_file(comparison) == "d07d1599e419424128f1265191f26574fb9960be9b502808b416df64d6a50b51"
    index = json.loads(comparison.read_bytes())
    path = base / "model2mlir/bundle.json"
    assert sha256_file(path) == run["source_bundle_sha256"]
    stage, = (s for s in json.loads(path.read_bytes())["programs"] if s["name"] == "flow_denoise")
    inputs = base / "model2mlir" / stage["dir"] / "inputs.npz"
    assert sha256_file(inputs) == stage["files"]["inputs.npz"]["sha256"]
    with np.load(inputs, allow_pickle=False) as arrays:
        flow = arrays["flow_state"]
    assert _digest(flow) == run["steps"][0]["x_t_sha256"]
    first = index["phases"]["denoise-0"][0]
    assert first["compiled_physical_start"] == 920
    initial = run["execution"]["calls"][920]
    m, k, n = initial["mkn"]
    assert (m, k, n) == (50, 32, 720)
    rhs = _projection(base, run, first["compiled_node"], k, n)
    fresh = os.getenv("MERLIN_TEST_ACTION_READBACKS")
    states = _live_states(Path(fresh).parent, base, run, flow) if fresh else [flow]
    for i, state in enumerate(states):
        node = index["phases"][f"denoise-{i}"][0]
        assert node["site"] == "model.action_in_proj" and node["physical_count"] == 1
        call = run["execution"]["calls"][node["compiled_physical_start"]]
        assert call["programs"] == initial["programs"]
        lhs, scale = quantize(state.reshape(m, k))
        observed = contraction(images, call, (lhs, rhs), tmp_path / f"step-{i}", 4)
        if not i:
            assert observed.tobytes() == anchored_tile(lhs.tobytes(), rhs.tobytes(), m=m, n=n, k=k)
            original = observed
            original_scale = scale
    changed = flow.copy()
    changed.view("<u4")[0, 0, 0] ^= np.uint32(1 << 31)
    left, exponent = quantize(changed.reshape(m, k))
    assert exponent == original_scale
    expected = anchored_tile(left.tobytes(), rhs.tobytes(), m=m, n=n, k=k)
    trial = initial | {"operand_sha256": [_digest(left), _digest(rhs)], "output_sha256": sha256_bytes(expected)}
    replayed = contraction(images, trial, (left, rhs), tmp_path / "sign", 4)
    assert np.count_nonzero(original != replayed) == 717
    np.testing.assert_array_equal(original[1:], replayed[1:])
