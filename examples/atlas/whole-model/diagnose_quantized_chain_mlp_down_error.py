"""Offline decomposition of the true-chain MLP down-projection error (oracle-exact device numerics)."""

import ctypes
import json
import math
import sys

import numpy as np
import torch
from atlas_mlir_native.pack_lane import pack_bf16_lane
from npu_model.configs.numerics import RtlNumerics

# Usage: diagnose_quantized_chain_mlp_down_error.py <mlp.npz> <receipt.json> <ordered_fma_oracle.so> <out.json>
# Every device value is the ordered-FMA oracle + RtlNumerics, which the layer replay proved exact.
fixture, receipt_path, lib_path, out_path = sys.argv[1:5]
torch.set_num_threads(4)
r = json.load(open(receipt_path))
z = np.load(fixture)
codes = r["scale_codes"]
a_code, d_code = codes["gate"][0], codes["down"][0]
lib = ctypes.CDLL(lib_path)
lib.atlas_ordered_dot.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_void_p]


def dot(a, w, p):
    a = np.ascontiguousarray(a, np.uint8)
    w = np.ascontiguousarray(w, np.uint8)
    o = np.empty((32, 32), np.uint16)
    lib.atlas_ordered_dot(a.ctypes.data, w.ctypes.data, p, o.ctypes.data)
    return o


def bf(u):
    return torch.from_numpy(u.view(np.int16).copy()).view(torch.bfloat16)


def fp8f(u8):
    return torch.from_numpy(u8.copy()).view(torch.float8_e4m3fn).float().numpy()


def factor(c):
    return torch.tensor(2.0 ** (c[0] + c[1] - 254), dtype=torch.bfloat16).expand(32, 32)


def tiles(w, n, k):
    w = np.pad(w, ((0, n * 32 - w.shape[0]), (0, k * 32 - w.shape[1])))
    return np.ascontiguousarray(w.reshape(n, 32, k, 32).transpose(0, 2, 1, 3))


rows, hid = z["activation_bf16_words"].shape
inter = z["gate_weight_fp8"].shape[0]
P, H, D = -(-hid // 32), inter // 32, -(-hid // 32)
G, U, W = tiles(z["gate_weight_fp8"], H, P), tiles(z["up_weight_fp8"], H, P), tiles(z["down_weight_fp8"], D, H)
half = torch.tensor(0.5, dtype=torch.bfloat16).expand(32, 32)
one = torch.tensor(1.0, dtype=torch.bfloat16).expand(32, 32)
mb = -(-rows // 32)
gate_dev = np.zeros((mb * 32, inter), np.float32)
up_dev = gate_dev.copy()
prod_dev = gate_dev.copy()
prod_dev_bits = np.zeros((mb * 32, inter), np.uint16)
for m in range(mb):
    a = np.zeros((32, P * 32), np.uint8)
    v = min(32, rows - 32 * m)
    a[:v, :hid] = z["activation_fp8"][32 * m : 32 * m + v]
    ap = a.reshape(32, P, 32).transpose(1, 0, 2).copy()
    for k in range(H):
        g = RtlNumerics.mul(bf(dot(ap, G[k], P)), factor(codes["gate"]))
        u = RtlNumerics.mul(bf(dot(ap, U[k], P)), factor(codes["up"]))
        gh = RtlNumerics.mul(g, half)
        p = RtlNumerics.mul(RtlNumerics.mul(gh, RtlNumerics.add(one, RtlNumerics.unary("tanh", gh))), u)
        s = slice(32 * m, 32 * m + 32), slice(32 * k, 32 * k + 32)
        gate_dev[s], up_dev[s], prod_dev[s] = g.float().numpy(), u.float().numpy(), p.float().numpy()
        prod_dev_bits[s] = p.contiguous().view(torch.int16).numpy().view(np.uint16)
R = slice(0, rows)


def err(x, ref):
    d = x - ref
    return {
        "mae": float(np.abs(d).mean()),
        "rel_l2": float(np.linalg.norm(d) / np.linalg.norm(ref)),
        "max_abs": float(np.abs(d).max()),
        "mean_abs_ref": float(np.abs(ref).mean()),
    }


res = {"fixture_sha256": r["fixture_sha256"], "codes": codes, "rows": rows, "k_down": inter}
# (a) upstream
res["a_gate_device_vs_torchao"] = err(gate_dev[R], z["gate_output_fp32"])
res["a_up_device_vs_torchao"] = err(up_dev[R], z["up_output_fp32"])
res["a_product_device_vs_torchao"] = err(prod_dev[R], z["product_fp32"])
g32 = torch.from_numpy(gate_dev[R])
u32 = torch.from_numpy(up_dev[R])
res["a_product_fp32_silu_of_device_gate_up_vs_torchao"] = err(
    (torch.nn.functional.silu(g32) * u32).numpy(), z["product_fp32"]
)
# fp32 gate from same fp8 operands (TorchAO semantics check)
aq = fp8f(z["activation_fp8"]) * 2.0 ** (a_code - 127)
res["torchao_gate_semantics_recompute"] = err(
    aq @ (fp8f(z["gate_weight_fp8"]) * 2.0 ** (codes["gate"][1] - 127)).T, z["gate_output_fp32"]
)
# (b) pack at down code
dev_fp8 = np.fromiter((pack_bf16_lane(int(x), d_code) for x in prod_dev_bits[R].flat), np.uint8, rows * inter).reshape(
    rows, inter
)
tao_fp8 = z["down_input_fp8"]
scale = 2.0 ** (127 - d_code)


def pack_stats(values, packed):
    s = np.abs(values) * scale
    f = np.abs(fp8f(packed))
    return {
        "max_abs_value": float(np.abs(values).max()),
        "max_abs_scaled": float(s.max()),
        "saturated_gt_448": int((s > 448).sum()),
        "at_448": int((f == 448).sum()),
        "frac_scaled_gt_224": float((s > 224).mean()),
        "frac_scaled_gt_64": float((s > 64).mean()),
        "flushed_nonzero_to_zero": int(((packed == 0) & (values != 0)).sum()),
        "frac_flushed": float(((packed == 0) & (values != 0)).mean()),
        "count": int(values.size),
    }


res["b_pack_device_product"] = pack_stats(prod_dev[R], dev_fp8)
res["b_pack_torchao_product"] = pack_stats(z["product_fp32"], tao_fp8)
res["b_pack_quantization_error_torchao_vs_product_fp32"] = err(fp8f(tao_fp8) / scale, z["product_fp32"])
# best code for product max (TorchAO scale_code rule)

mx = float(np.abs(z["product_fp32"]).max())
res["b_calibrated_code_for_this_input"] = max(95, min(159, math.ceil(127 + math.log2(mx / 448.0))))


# (c) same pack semantics: TorchAO pack of device BF16 product vs device RTL pack
def torchao_pack(source, code):  # verbatim m2m.capture.atlas_torchao.atlas_fp8pack_tensor
    bf16 = source.to(torch.bfloat16).float()
    scaled = bf16 * (2.0 ** (127 - code))
    packed = torch.clamp(scaled, -448.0, 448.0).to(torch.float8_e4m3fn)
    zero = torch.zeros_like(packed)
    packed = torch.where(scaled.abs() < 0.01513671875, zero, packed)
    packed = torch.where(bf16.abs() < 2.0**-126, zero, packed)
    return torch.where(packed.float() == 0, zero, packed).view(torch.uint8).numpy()


tp = torchao_pack(torch.from_numpy(prod_dev[R]), d_code)
res["c_torchao_pack_of_device_product_equals_device_pack"] = bool(np.array_equal(tp, dev_fp8))
res["c_torchao_pack_of_product_fp32_equals_fixture_down_input_fp8"] = bool(
    np.array_equal(torchao_pack(torch.from_numpy(z["product_fp32"]), d_code), tao_fp8)
)
res["c_device_vs_torchao_down_input_byte_mismatch_fraction"] = float((dev_fp8 != tao_fp8).mean())
# (d) down decomposition
wq = fp8f(z["down_weight_fp8"]) * 2.0 ** (codes["down"][1] - 127)
ref = z["down_output_fp32"]
t32 = (fp8f(tao_fp8) / scale) @ wq.T
d32 = (fp8f(dev_fp8) / scale) @ wq.T
res["d0_torchao_semantics_fp32_recompute"] = err(t32, ref)
res["d1_fp32_dot_of_device_fp8_input (upstream only)"] = err(d32, ref)


def device_down(inp):
    out = np.zeros((mb * 32, D * 32), np.float32)
    for m in range(mb):
        a = np.zeros((32, H * 32), np.uint8)
        v = min(32, rows - 32 * m)
        a[:v] = inp[32 * m : 32 * m + v]
        ap = a.reshape(32, H, 32).transpose(1, 0, 2).copy()
        for n in range(D):
            out[32 * m : 32 * m + 32, 32 * n : 32 * n + 32] = (
                RtlNumerics.mul(bf(dot(ap, W[n], H)), factor(codes["down"])).float().numpy()
            )
    return out[R, :hid]


tb = device_down(tao_fp8)
db = device_down(dev_fp8)
res["d2_bf16_ordered_accumulation_of_torchao_fp8_input (accumulation only)"] = err(tb, ref)
res["d2b_bf16_accumulation_vs_fp32_same_input"] = err(tb, t32)
res["d3_device_end_to_end"] = err(db, ref)
# output scale: is 2^-12 multiply exact? compare BF16 dot then exact fp32 scale
# output scale: the BF16 power-of-two multiply equals the exact FP32 scaling of the raw BF16 dot (tile m0 n0)
ap = np.ascontiguousarray(dev_fp8[:32].reshape(32, H, 32).transpose(1, 0, 2))
raw = bf(dot(ap, W[0], H)).float().numpy() * 2.0 ** (codes["down"][0] + codes["down"][1] - 254)
res["d4_output_scale_exact"] = bool(np.array_equal(raw[:, : min(32, hid)], db[:32, :32]))
# accumulator magnitude: BF16 ulp at the running sum
res["d5_max_abs_unscaled_down_dot"] = float(np.abs(ref).max() / 2.0 ** (codes["down"][0] + codes["down"][1] - 254))
json.dump(res, open(out_path, "w"), indent=2)
print(json.dumps(res, indent=1))
