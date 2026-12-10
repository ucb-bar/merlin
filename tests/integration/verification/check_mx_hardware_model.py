"""Compare MX block-scaled goldens with the hardware team's bit-exact mesh model.

npu-exploration's ``rtl_exact`` holds the arithmetic extracted verbatim from
``gemmini-rocc-tests/fp8_matmul_model.py``, which spike reproduces bit for bit. This check runs
two of its paths on each generated ``test.json`` (and on the inputs of each ``refusal.json``):

* ``rtl_datapath``: ``_simulate_atw_rtl_serial`` with the RTL config (product (4,3), lane schedule,
  16-deep window), including its 2**-16 product floor;
* ``fp8``: ``matmul_outer_quantized_hwlike`` per 16-deep tile, then ``q_bf16_rne(tile * scale)``
  and ``bf16_accum_add``, as ``tiled_matmul_hwlike`` does, without its qtorch E8M0 requantization of
  the scale product (a power of two inside the E8M0 range is unchanged by it; reported otherwise).

It never imports Merlin. Run it with torch, numpy and ml_dtypes, read-only against the donor:

    PYTHONDONTWRITEBYTECODE=1 python -B check_mx_hardware_model.py NPU_EXPLORATION DIR...

Set ``MERLIN_NPU_EXPLORATION`` and ``MERLIN_MX_GOLDENS`` (``:``-separated directories) to run it
under pytest.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


def _load(npu):
    sys.dont_write_bytecode = True
    if str(npu) not in sys.path:
        sys.path.insert(0, str(npu))
    from rtl_exact import rtl_datapath

    return rtl_datapath, rtl_datapath._golden(), rtl_datapath.load_config()


def run(npu, record):
    import ml_dtypes
    import numpy as np
    import torch

    torch.set_num_threads(int(os.environ.get("MERLIN_TORCH_THREADS", "4")))  # shared hosts
    R, FM, cfg = _load(npu)
    inputs = record["inputs"]
    a = np.asarray(inputs["lhs"], np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    b = np.asarray(inputs["rhs"], np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    sa = np.asarray(inputs["lhs_scales"], np.uint8).view(ml_dtypes.float8_e8m0fnu).astype(np.float32)
    sb = np.asarray(inputs["rhs_scales"], np.uint8).view(ml_dtypes.float8_e8m0fnu).astype(np.float32)
    a, b, sa, sb = (torch.from_numpy(np.ascontiguousarray(x)) for x in (a, b, sa, sb))
    m, k = a.shape
    n = b.shape[1]
    with torch.no_grad():
        owner = SimpleNamespace(prod_e=cfg.product[0], prod_m=cfg.product[1], acc_schedule=cfg.acc_schedule)
        datapath = R._simulate_atw_rtl_serial(owner, None, None, a.T.contiguous(), sa, b, sb,
                                              torch.zeros(m, n), cfg.window, FM)
        tiled = torch.zeros(m, n)
        products = [tuple(cfg.product)] * FM.TILE
        scale_in_range = True
        for start in range(0, k, FM.TILE):
            tile = FM.matmul_outer_quantized_hwlike(a[:, start:start + FM.TILE], b[start:start + FM.TILE, :],
                                                    prod_precision_list=products,
                                                    acc_precision_list=list(map(tuple, cfg.acc_schedule)))
            g = start // FM.GROUP
            scale = torch.outer(sa[g].double(), sb[g].double())
            scale_in_range &= bool(((scale >= 2.0 ** -127) & (scale <= 2.0 ** 127)).all())
            tiled = FM.bf16_accum_add(tiled, FM.q_bf16_rne(tile * scale.float()))
    return {"rtl_datapath": datapath.numpy(), "fp8_tiled": tiled.numpy(), "scale_product_in_e8m0": scale_in_range}


def compare(npu, directory):
    import ml_dtypes
    import numpy as np

    report = {}
    for path in sorted(Path(directory).rglob("*.json")):
        if path.name not in ("test.json", "refusal.json"):
            continue
        record = json.loads(path.read_text())
        if "inputs" not in record:
            continue
        models = run(npu, record)
        row = {"scale_product_in_e8m0": models.pop("scale_product_in_e8m0")}
        if path.name == "test.json":
            golden = np.asarray(record["expected"], np.uint16).view(ml_dtypes.bfloat16).astype(np.float32)
            for name, value in models.items():
                differs = ~((value == golden) | (np.isnan(value) & np.isnan(golden)))
                signs = (value == golden) & (np.signbit(value) != np.signbit(golden))
                row[name] = {"elements": int(golden.size), "value_mismatches": int(differs.sum()),
                             "signed_zero_mismatches": int(signs.sum())}
                if differs.any():
                    i, j = map(int, np.argwhere(differs)[0])
                    row[name]["first"] = {"index": [i, j], "golden": float(golden[i, j]), "model": float(value[i, j])}
        else:
            for name, value in models.items():
                row[name] = {"nan": int(np.isnan(value).sum()), "inf": int(np.isinf(value).sum()),
                             "finite": int(np.isfinite(value).sum()), "refused_because": record["reason"]}
        report[str(path.parent.relative_to(directory)) or path.parent.name] = row
    return report


def test_goldens_agree_with_the_hardware_model():
    import pytest

    npu, goldens = os.environ.get("MERLIN_NPU_EXPLORATION"), os.environ.get("MERLIN_MX_GOLDENS")
    if not npu or not goldens:
        pytest.skip("set MERLIN_NPU_EXPLORATION and MERLIN_MX_GOLDENS")
    pytest.importorskip("torch")
    for directory in goldens.split(":"):
        for name, row in compare(Path(npu), Path(directory)).items():
            if "rtl_datapath" in row and "elements" in row["rtl_datapath"] and row["scale_product_in_e8m0"]:
                assert row["fp8_tiled"]["value_mismatches"] == 0, (name, row)


if __name__ == "__main__":
    result = {directory: compare(Path(sys.argv[1]), Path(directory)) for directory in sys.argv[2:]}
    print(json.dumps(result, indent=1))
