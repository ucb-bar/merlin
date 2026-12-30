"""Bind a full reduction and the retained tile ABI to the same captured query projection."""

import json
import os
from pathlib import Path

import numpy as np

from merlin.common.digest import sha256_bytes, sha256_file
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.contracts.numerics.continuation import order
from merlin.contracts.numerics.mx_block import mx_fp8_panels
from merlin.testgen.qualification.repacking import isolate_updates, verify_updates
from merlin.testgen.quantization.mxquant import PACKAGE_SHA256, load_reference
from merlin.testgen.support.mixed import add_returned


def _source(root, torch):
    from safetensors import safe_open

    witness = root / "application-witness.json"
    assert sha256_file(witness) == "8196270e7d9e9a72963fdffbd290ab37822e0fc6b0de1d8f48dae73d855018ec"
    record = json.loads(witness.read_bytes())
    source = record["source"]
    assert source["fqn"] == "lm.model.layers.0.self_attn.q_proj"
    assert source["source_matmul_mkn"] == [32, 2048, 2048]
    bundle = Path(os.getenv("MERLIN_TEST_SECTION_BUNDLE", source["bundle"]))
    assert sha256_file(bundle / "bundle.json") == source["bundle_sha256"]
    folder = bundle / "programs" / source["program"]
    for name, digest in source["files"].items():
        assert sha256_file(folder / name) == digest
    with safe_open(folder / "weights.safetensors", framework="pt", device="cpu") as weights:
        norm, rhs = (weights.get_tensor(key) for key in ("b_state_1", "b_state_2"))
    with np.load(folder / "inputs.npz", allow_pickle=False) as inputs:
        x = torch.from_numpy(inputs["input_0"]).reshape(32, 2048)
    lhs = x * torch.rsqrt(torch.mean(x.square(), dim=-1, keepdim=True) + 1e-5) * norm
    return lhs, rhs, record


def _pack(tensor, torch):
    vectors = tensor.reshape(-1, 64, 32)
    exponent = torch.floor(torch.log2(vectors.abs().amax(-1).clamp_min(2.0**-23))).clamp(-127, 127).int()
    scale = torch.ldexp(torch.ones_like(exponent, dtype=torch.float), exponent)
    codes = (vectors / scale[:, :, None]).to(torch.float8_e4m3fn).view(-1, 2048)
    assert torch.isfinite(codes.float()).all()
    return codes.view(torch.uint8).numpy(), (127 + exponent.T).byte().contiguous().numpy()


def _slice(data, start, step):
    group = start // 32
    lhs = np.column_stack([data["xcodes"][:, start:start + step], data["xscale"][group]])
    rhs = np.vstack([data["weights"][start:start + step, -16:], data["wscale"][group, -16:]])
    return lhs.tobytes(), rhs.tobytes()


def projection(root, design, work):
    import torch

    load_reference(Path(os.environ["MERLIN_TEST_MXQ_PACKAGE"]))
    from mxq import matmul

    sig = virtual_tile_signatures(design)["projection"]
    fold = order(sig, design.reduction_policy("projection"), design.numerics["policy"])
    assert sig.mnk == (16, 16, 32) and not sig.seeded and fold.update_k == 16
    lanes = list(sig.lane_precision)

    def systolic(x, sx, y, sy):
        def codes(v):
            return torch.from_numpy(v.copy()).view(torch.float8_e4m3fn).float().contiguous()

        def scales(v):
            return torch.ldexp(torch.ones(v.shape), torch.from_numpy(v.copy()).int() - 127)

        result = matmul.systolic(codes(x.T), scales(sx), codes(y), scales(sy),
                                 matmul.MXGEMMINI(4, 3, prod_floor=-16), lanes).to(torch.bfloat16)
        assert torch.isfinite(result.float()).all()
        return result.view(torch.uint16).numpy()

    lhs, rhs, record = _source(root, torch)
    a, sa = _pack(lhs, torch)
    bt, sb = _pack(rhs, torch)
    b = bt.T.copy()
    for i, row in enumerate(record["panels"]):
        path = root / "pytorch-fp8" / f"row-tile-{i}" / "tensors.npz"
        assert sha256_file(path) == row["tensors_sha256"]
        with np.load(path, allow_pickle=False) as tile:
            ix = slice(i * 16, (i + 1) * 16)
            np.testing.assert_array_equal(np.column_stack([a[ix, :32], sa[0, ix]]), tile["lhs_packed"].view("u1"))
            np.testing.assert_array_equal(np.vstack([b[:32, :16], sb[0, :16]]), tile["rhs_packed"].view("u1"))

    gold = systolic(a, sa, b, sb)
    assert sha256_bytes(gold.tobytes()) == "6f5edd09bc95c47f345be03dbb9a4ad35d15dbdab2b317e36a07d3d36512aeff"
    changed = sb[:, -1:].copy()
    assert changed[-1, 0] < 254
    changed[-1, 0] += 1
    bad = systolic(a, sa, b[:, -1:], changed)[:, 0]
    errors = [[int(i), 2047, int(bad[i]), int(gold[i, -1])] for i in np.flatnonzero(bad != gold[:, -1])]
    assert len(errors) == 27

    data = {"xcodes": a, "xscale": sa, "weights": b, "wscale": sb, "gold": gold}
    sources = [_slice(data, start, 32) for start in range(0, 2048, 32)]
    sliced = list(isolate_updates(fold, sources))
    packing = verify_updates(fold, sources, sliced)
    target = gold[:, -16:].copy()
    assert mx_fp8_panels(sources, 32, 16, lanes) == target.tobytes()
    controls = {"target": target}
    wrong = {}
    for step, calls in ((32, sources), (16, sliced)):
        x = np.frombuffer(b"".join(p[0] for p in calls), "u1").reshape(-1, 32, 33)
        y = np.frombuffer(b"".join(p[1] for p in calls), "u1").reshape(-1, 33, 16)
        partials = [systolic(u[:, :32], u[None, :, 32], v[:32], v[32:]) for u, v in zip(x, y, strict=True)]
        total = np.zeros_like(target)
        for tile in partials:
            total = add_returned(total, tile)
        wrong[step] = int(np.count_nonzero(total != target))
        for label, values in zip(("A", "B", "Y", "RED"), (x, y, np.stack(partials), total), strict=True):
            controls[f"{label}{step}"] = values
    assert wrong == {32: 442, 16: 0}
    for key, tensor in (data | controls).items():
        tensor.tofile(work / f"{key}.bin")
    ref = lhs.double() @ rhs.double().T
    observed = torch.from_numpy(gold).view(torch.bfloat16).double()
    return {
        "source": record["source"]["bundle_sha256"], "reference": PACKAGE_SHA256, "scale_mutation": errors,
        "relative_l2": float(torch.linalg.norm(observed - ref) / torch.linalg.norm(ref)),
        "order": fold.record(), "isolation": packing, "wrong": wrong,
        "buffers": {k: sha256_file(work / f"{k}.bin") for k in data | controls},
    }
