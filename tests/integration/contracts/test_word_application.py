"""Replay captured inference through the archived contraction images and a live PyTorch host."""

import json
import os
from pathlib import Path

import pytest

from merlin.verification.application_images import inventory
from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from tests.integration.contracts.word_replay import PINS


def _read(path, digest):
    assert sha256_file(path) == digest
    return json.loads(path.read_bytes())


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_WORD_APPLICATION"), reason="set MERLIN_TEST_WORD_APPLICATION=1, MERLIN_IMAGE_RUNNER and "
                    "MERLIN_TEST_WORD_ARCHIVE to the whole-model capture archive (not distributed with the repository)")
def test_resnet50(tmp_path):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from torchvision.models import resnet50

    from tests.integration.contracts.word_contractions import contraction, quantize

    assert torch.backends.cpu.get_cpu_capability() == "DEFAULT"
    torch.set_num_threads(1)
    root = Path(os.environ["MERLIN_TEST_WORD_ARCHIVE"])
    images, inventory_report = inventory(root, PINS["index_sha256"])
    name = "resnet50_v1_5"
    base = root / name
    graph = base / "mlir_program"
    meta = inventory_report["models"][name]
    checked = _read(graph / "check.json", meta["receipt_sha256"])
    program = _read(graph / "program.json", checked["program_receipt_sha256"])
    reference = _read(base / "reference/forward.json", checked["reference_receipt_sha256"])
    calls = _read(graph / "execution.json", checked["execution_sha256"])["calls"]
    bundle = base / "model2mlir"
    capture, = _read(bundle / "bundle.json", program["bundle_sha256"])["programs"]
    directory = bundle / capture["dir"]
    for path, record in capture["files"].items():
        assert sha256_file(directory / path) == record["sha256"]
    weights = load_file(directory / "weights.safetensors")
    model = resnet50(weights=None).eval()
    model.load_state_dict({a["target"]: weights[a["key"]] for a in capture["arguments"]
                           if a["kind"] in ("parameter", "buffer")}, strict=True)
    arg, = (a for a in capture["arguments"] if a["kind"] == "input")
    output, = capture["results"]
    with np.load(directory / arg["source"], allow_pickle=False) as inputs:
        sample = torch.from_numpy(inputs[arg["key"]])
    with np.load(directory / output["golden"], allow_pickle=False) as outputs:
        golden = torch.from_numpy(outputs[output["key"]])
    assert sha256_bytes(sample.numpy().tobytes()) == reference["input_sha256"]
    assert sha256_bytes(golden.numpy().tobytes()) == reference["fp32_logits_sha256"]
    with torch.inference_mode():
        assert torch.equal(model(sample), golden)

    records = []

    class Replay(torch.fx.Interpreter):
        def call_module(self, target, args, kwargs):
            module = self.fetch_attr(target)
            if not isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                return super().call_module(target, args, kwargs)
            x, = args
            i = len(records)
            fact = program["physical_contractions"][i]
            expected = reference["layers"][i]
            call = calls[i]
            assert fact["site"] == target == expected["site"]
            assert fact["raw_bf16_sha256"] == call["output_sha256"]
            if isinstance(module, torch.nn.Conv2d):
                assert module.groups == 1 and module.padding_mode == "zeros" and len(x) == 1
                cols = torch.nn.functional.unfold(x, module.kernel_size, module.dilation, module.padding, module.stride)
                x = cols[0].T
            left, sx = quantize(x.numpy())
            right, sy = quantize(module.weight.flatten(1).numpy())
            assert [sx, sy] == fact["scale_exponents"]
            assert [fact["lhs_fp8_sha256"], fact["rhs_fp8_sha256"]] == call["operand_sha256"]
            print(f"Checking {i} {target} {call['mkn']}", flush=True)
            raw = contraction(images, call, (left, right), tmp_path / f"layer-{i}", workers=4)
            result = torch.from_numpy(raw).view(torch.bfloat16).float() * (2.0 ** (sx + sy))
            if module.bias is not None:
                result += module.bias
            if isinstance(module, torch.nn.Conv2d):
                result = result.T.reshape(expected["shape"])
            digest = sha256_bytes(result.contiguous().numpy().tobytes())
            assert digest == expected["output_sha256"]
            records.append({"site": target, "output": digest, "raw": call["output_sha256"],
                            "launches": sum(v["launches"] for v in call["programs"])})
            return result

    with torch.inference_mode():
        logits = Replay(torch.fx.symbolic_trace(model)).run(sample)
    assert len(records) == len(calls) == len(reference["layers"]) == 54
    assert sum(r["launches"] for r in records) == sum(meta["launches"].values()) == 11916
    assert sha256_bytes(logits.numpy().tobytes()) == checked["logits_sha256"] == reference["logits_sha256"]
    assert torch.equal(logits, torch.from_numpy(np.load(graph / "logits.npy", allow_pickle=False)))
    write_pretty_json(tmp_path / "application.json", {
        "runner": PINS["issue_model_sha256"], "scope": "interlocked device images with a PyTorch host",
        "archive": meta, "layers": records, "logits": checked["logits_sha256"],
        "rmse_vs_fp32": (logits - golden).square().mean().sqrt().item(), "top1": int(logits.argmax()),
    })
