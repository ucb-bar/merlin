"""Finite integer-domain checks for a captured f32-scaled, biased, symmetric qint8 ReLU exit."""

import json
from pathlib import Path

import numpy as np

from merlin.common.digest import sha256_file


def _bounds(weights, bias):
    if weights.ndim != 2 or weights.dtype != np.int8 or not weights.size:
        raise ValueError("expected a matrix of frozen signed-byte weights")
    if bias.shape != (weights.shape[1],) or bias.dtype != np.int32:
        raise ValueError("expected one signed accumulator preload per output column")
    w = weights.astype(np.int64)
    lo = np.minimum(-128*w, 127*w).sum(axis=0)
    hi = np.maximum(-128*w, 127*w).sum(axis=0)
    # Every prefix stays inside the raw interval since each coefficient range contains zero.
    if any(np.abs(x).max() > 2**24 for x in (lo, hi, bias.astype(np.int64), lo+bias, hi+bias)):
        raise ValueError("integer-to-f32 conversion or bias addition may round on this domain")
    return [(int(a), int(b)) for a, b in zip(lo+bias, hi+bias, strict=True)]


def check_thresholds(weights, bias, accumulator_step, output_step, multiplier):
    """Compare every nonnegative integer code; all negative codes collapse to zero under ReLU."""
    import torch

    scales = (accumulator_step, output_step, multiplier)
    if not all(np.isfinite(v) and 0 < v == float(np.float32(v)) for v in scales):
        raise ValueError("expected positive finite binary32 scales")
    if multiplier != float(np.float32(accumulator_step / output_step)):
        raise ValueError("the programmed multiplier differs from the rounded ratio")
    bounds = _bounds(weights, bias)
    stop = max(0, max(hi for _, hi in bounds)) + 1
    levels = np.arange(1, 128, dtype=np.int16)
    cuts = {name: np.full(127, stop, dtype=np.int32) for name in ("torch", "device")}
    last = {"torch": 0, "device": 0}
    first_difference = None
    reciprocal = np.float32(1.0 / output_step)

    def compare(codes):
        f = codes.astype(np.float32)
        # Captured graph converts and adds bias exactly, multiplies in f32, then calls the CPU quantizer.
        real = f * np.float32(accumulator_step)
        oracle = torch.quantize_per_tensor(torch.from_numpy(real), output_step, 0, torch.qint8)
        observed = oracle.int_repr().numpy().astype(np.int16)
        explicit = np.rint(real * reciprocal).clip(-128, 127).astype(np.int16)
        if not np.array_equal(observed, explicit):
            raise ValueError("the CPU torch quantizer differs from the explicit two-multiply RNE model")
        device = np.rint(f * np.float32(multiplier)).clip(-128, 127).astype(np.int16)
        return observed, device

    for start in range(0, stop, 32768):
        codes = np.arange(start, min(start + 32768, stop), dtype=np.int32)
        observed, device = compare(codes)
        for name, values in (("torch", observed), ("device", device)):
            if values[0] < last[name] or np.any(values[1:] < values[:-1]):
                raise ValueError(f"{name} narrowing is nonmonotone on the checked interval")
            last[name] = values[-1]
            positions = np.searchsorted(values, levels, side="left")
            reached = (positions < codes.size) & (cuts[name] == stop)
            cuts[name][reached] = start + positions[reached]
        differences = np.flatnonzero(observed != device)
        # An interval is an over-approximation. Exclude differences outside every column's interval.
        if first_difference is None:
            for i in differences:
                code = int(codes[i])
                columns = [j for j, (lo, hi) in enumerate(bounds) if max(0,lo) <= code <= max(0,hi)]
                if columns:
                    first_difference = {"post_relu_code": code, "torch_qint8": int(observed[i]),
                                        "device_qint8": int(device[i]), "columns_containing_code": columns}
                    break

    # Exercise scalar-tail kernels as well as the vectorized scan at both neighbors of each transition.
    neighbors = sorted({v for row in cuts.values() for cut in row if cut < stop
                        for v in (int(cut)-1, int(cut), int(cut)+1) if 0 <= v < stop})
    for code in neighbors:
        results = compare(np.array([code], dtype=np.int32))
        for (name, thresholds), values in zip(cuts.items(), results, strict=True):
            if values.item() != int(np.count_nonzero(thresholds <= code)):
                raise ValueError(f"{name} scalar-tail code differs at {code}")
    return {
        "schema": "merlin.calibrated_thresholds.v1",
        "status": "equal_on_all_column_intervals" if first_difference is None else "mismatch_on_interval",
        "domain": "independent signed int8 activation codes, fixed weights and bias; each interval may include unattainable integers",
        "source": "ReLU(biased accumulator); f32(code) *f32 accumulator_step; *f32 RNE(1/output_step); roundEven; clamp_i8",
        "device": "ReLU(biased accumulator); f32(code) *f32 RNE(accumulator_step/output_step); roundEven; clamp_i8",
        "scale_binary32": {name: f"0x{np.float32(v).view(np.uint32):08x}" for name,v in
                           zip(("accumulator", "output", "multiplier", "reciprocal"), (*scales,reciprocal), strict=True)},
        "columns": [{"column": j, "lower": lo, "upper": hi} for j,(lo,hi) in enumerate(bounds)],
        "checked_nonnegative_codes": stop, "checked_scalar_neighbors": len(neighbors),
        "cut_convention": "entry j is the first checked code producing >= j+1; null means never reached",
        "first_code_by_output": {name: [int(v) if v < stop else None for v in row] for name,row in cuts.items()},
        "first_difference": first_difference,
        "oracle": {"name": "torch.quantize_per_tensor", "device": "cpu", "torch_version": str(torch.__version__),
                   "quantized_engine": torch.backends.quantized.engine, "cpu_capability": torch.backends.cpu.get_cpu_capability()},
    }


def threshold_receipt(directory):
    folder = Path(directory)
    receipt = json.loads((folder / "calibration.json").read_bytes())
    if (receipt["output_calibration"]["bounds"] != [-128, 127] or receipt["scales"]["output_zero_point"] != 0
            or receipt["region"]["parameters"].get("relu") is not True):
        raise ValueError("requires signed byte output, ReLU and zero output zero-point")
    with np.load(folder / "tensors.npz", allow_pickle=False) as data:
        scales = receipt["scales"]
        result = check_thresholds(data["arg1"], data["arg2"], scales["accumulator"], scales["output"], scales["multiplier"])
    result["source_sha256"] = {f: sha256_file(folder / f) for f in ("calibration.json", "tensors.npz")}
    return result


def replay_thresholds(directory):
    stored = json.loads((Path(directory) / "thresholds.json").read_bytes())
    actual = threshold_receipt(directory)
    # Record the original framework build; another build can verify the same cut table.
    if {k: v for k, v in actual.items() if k != "oracle"} != {k: v for k,v in stored.items() if k != "oracle"}:
        raise ValueError("regenerated calibration threshold evidence differs")
    return actual
