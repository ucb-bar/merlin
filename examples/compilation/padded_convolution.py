"""Evaluate one zero-padded convolution via the spec-generated virtual tile and a direct spatial oracle."""
from __future__ import annotations

import hashlib
from pathlib import Path
from random import Random
import struct

from merlin.contracts.dialects.tile_runner import run
from merlin.contracts.dialects.virtual import virtual_files


def _nearest_bf16(value):
    """Round a small exact integer from this fixture to BF16 using a binary32 bit pattern."""
    bits, = struct.unpack("<I", struct.pack("<f", value))
    word = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    floating, = struct.unpack("<f", struct.pack("<I", word << 16))
    return int(floating)


def padded_experiment(design, mapping_name: str, directory: Path):
    """Exercise the single-tile mapping for a dense NCHW cross-correlation on finite integer-valued inputs."""
    mapping = design.software["mappings"][mapping_name]
    m, n, k = mapping["tile"]
    path = Path("tests", "tile", f"{mapping_name}.mlir")
    files = virtual_files(design)
    if path.as_posix() not in files:
        raise ValueError("mapping has no executable virtual tile")
    rule = design.numerics["reductions"][mapping["reduction"]]
    formats = design.numerics["formats"]
    operand = formats[rule["operand"]]
    result = formats[rule["result"]]
    if operand.get("name") == "fp8.e4m3.raw" and result.get("name") == "bf16.raw":
        representation = "finite E4M3 input and sequential BF16 result"
        encode = {-16: 0xd8, -4: 0xc8, -1: 0xb8, 0: 0x00, 1: 0x38, 4: 0x48, 16: 0x58}
        result_struct = "<H"
    elif operand == {"kind": "signed_integer", "bits": 8} and result == {"kind": "signed_integer", "bits": 32}:
        representation = "signed byte inputs and full i32 result"
        encode = {i: i & 255 for i in (-16, -4, -1, 0, 1, 4, 16)}
        result_struct = "<i"
    else:
        raise ValueError("example requires a signed i8/i32 or finite E4M3/BF16 mapping")

    # This fixture fits both physical tiles, including corners and interior output locations.
    c, h, w = 2, 4, 3
    outputs, kh, kw = 3, 3, 2
    pad_y = pad_x = 1
    oh, ow = h + 2*pad_y - kh + 1, w + 2*pad_x - kw + 1
    if oh*ow > m or outputs > n or c*kh*kw > k:
        raise ValueError("window gather exceeds the declared single tile")
    rng = Random(890)
    choices = tuple(encode)
    xs = rng.choices(choices, k=c*h*w)
    ws = rng.choices(choices, k=outputs*c*kh*kw)
    # Oracle operates in original NCHW coordinates, independently of the packing map.
    expected = []
    for y in range(oh):
        for x in range(ow):
            for oc in range(outputs):
                total = 0
                for ch in range(c):
                    for ky in range(kh):
                        for kx in range(kw):
                            iy, ix = y + ky - pad_y, x + kx - pad_x
                            sample = xs[(ch*h + iy)*w + ix] if 0 <= iy < h and 0 <= ix < w else 0
                            weight = ws[((oc*c+ch)*kh+ky)*kw + kx]
                            total += sample*weight
                            if result_struct == "<H":
                                total = _nearest_bf16(total)
                if result_struct == "<H":
                    bits, = struct.unpack("<I", struct.pack("<f", total))
                    total = bits >> 16
                expected.append(total)

    # For each tile coordinate, invert the quotient/remainder maps into a spatial position.
    activation, weights = bytearray(m*k), bytearray(n*k)
    padding_terms = 0
    for i in range(oh*ow):
        y, x = divmod(i, ow)
        for j in range(c*kh*kw):
            channel, spatial = divmod(j, kh*kw)
            ky, kx = divmod(spatial, kw)
            iy, ix = y - pad_y + ky, x - pad_x + kx
            if 0 <= iy < h and 0 <= ix < w:
                activation[i*k+j] = encode[xs[(channel*h+iy)*w+ix]]
            else:
                padding_terms += 1
    for oc in range(outputs):
        for j in range(c*kh*kw):
            weights[oc*k+j if mapping["transpose_weights"] else j*n+oc] = encode[ws[oc*c*kh*kw+j]]

    for file in (path, Path("dialect/tile/tile.py")):
        dest = directory / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(files[file.as_posix()])
    output = run(directory, directory/path, mapping_name, bytes(activation), bytes(weights))
    words = [v for v, in struct.iter_unpack(result_struct, output)]
    observed = [words[i*n+j] for i in range(oh*ow) for j in range(outputs)]
    if observed != expected:
        raise AssertionError("packed tile changed the direct padded convolution result")
    for file, raw in (("activation.tile", activation), ("weights.tile", weights), ("output.tile", output)):
        (directory/file).write_bytes(raw)
    return {
        "mapping": mapping_name, "numerics": representation, "tile_mnk": [m,n,k],
        "input_chw": [c,h,w], "kernel_ockhkw": [outputs,c,kh,kw], "padding_yx": [pad_y,pad_x],
        "stride_yx": [1,1], "dilation_yx": [1,1], "groups": 1,
        "output_hwc": [oh,ow,outputs], "logical_mnk": [oh*ow,outputs,c*kh*kw],
        "reduction_order": ["channel","kernel_y","kernel_x"], "padding_terms": padding_terms,
        "weight_layout": "N,K" if mapping["transpose_weights"] else "K,N",
        "exact_values": len(observed), "corner_values": 4*outputs,
        "edge_without_corner_values": (2*(oh-2)+2*(ow-2))*outputs,
        "interior_values": (oh-2)*(ow-2)*outputs, "virtual_tile_calls": 1,
        "execution": "direct spatial Python reference vs generated xDSL virtual tile",
        "tile_sha256": hashlib.sha256(output).hexdigest(),
    }


def certify_window(report, directory, lean_project=None, lake="lake"):
    from merlin.compiler.discovery.certificate import write_certificate

    # The proof covers the logical patch reduction, with its original order.
    witness = {"input_nchw": [1, *report["input_chw"]], "filter_oihw": report["kernel_ockhkw"],
               "output_hw": report["output_hwc"][:2], "padding_offset": report["padding_yx"]}
    return write_certificate({"kind": "padded-dot", "regions": [witness]}, directory, lean_project, lake)


if __name__ == "__main__":
    import argparse
    import json
    from merlin.contracts import load_design

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--lean-project", type=Path)
    parser.add_argument("--lake", default="lake")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = padded_experiment(load_design(args.spec), args.mapping, args.output)
    report["proof"] = certify_window(report, args.output, args.lean_project, args.lake)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
