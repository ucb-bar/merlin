"""Compare exported block encoders against pinned, independent element and scale words."""

from pathlib import Path

from merlin.common.digest import write_pretty_json
from merlin.testgen.workload.pytorch_corpus import package_cases


def check_codes(design, archive, out, *, seed=97):
    """Probe both reduction axes, partial blocks and rounding ties before any table fitting."""
    import torch

    from merlin.testgen.quantization import mxquant as source
    from merlin.compiler.quantization import block
    scale = design.numerics["policy"]["operand_scale"]
    if scale["exponent_shift"] or scale["codec"] != "E8M0":
        raise ValueError("expected unshifted E8M0 operand scales")
    size = scale["elements"]
    lengths = sorted({1, size // 4 - 1, size // 2 - 1, size // 2, 4 * size,
                      *(i * size + offset for i in (1, 2) for offset in (-1, 0, 1))} - {0})
    out = Path(out)
    cases, counts = [], {}
    with source.MXQuantSource.read(archive).activate(out / "upstream") as package:
        from mxq import lut
        from mxq.element_quant.formats import get

        from merlin.testgen.quantization import block_reference as quantizer
        for key, element in block.element_types(design).items():
            fmt = get(key.removeprefix("fp8.").removesuffix(".raw"))
            if fmt.name not in lut.FORMATS:
                continue
            counts[key] = {"codes": 0, "scale_bytes": 0}
            for axis in (0, 1):
                encoder = block.BlockScaledOperand(element, axis=axis, scale=scale)
                for depth in lengths:
                    generator = torch.Generator().manual_seed(seed + 2 * depth + axis)
                    value = torch.randn((depth, size), generator=generator)
                    edges = torch.tensor([0., -0., 1e-6, -1e-6, 1.0625, -1.0625])
                    value.flatten()[:edges.numel()] = edges[:value.numel()]
                    if axis:
                        value = value.T.contiguous()
                    values, factors = quantizer.quantize(value, fmt.name, axis=axis, block_size=size,
                                                         rounding_mode="rne", scale_floor=scale["minimum_absmax"])
                    codes = lut.encode(values, fmt.name).to(torch.int8)
                    scales = (torch.frexp(factors).exponent - 1 + scale["bias"]).to(torch.int8)
                    actual = encoder(value)
                    for observed, expected in zip(actual, (codes, scales), strict=True):
                        torch.testing.assert_close(observed, expected, atol=0, rtol=0)
                    counts[key]["codes"] += codes.numel()
                    counts[key]["scale_bytes"] += scales.numel()
                    if depth == size + 1:
                        name = f"{element.lower()}_axis{axis}"
                        folder = out / "pytorch" / name
                        folder.mkdir(parents=True)
                        torch.export.save(torch.export.export(encoder, (value,)), folder / "program.pt2")
                        cases.append((name, folder, (value,), [codes.numpy(), scales.numpy()]))
        digest = source.package_digest(package)
    if not cases:
        raise ValueError("no declared block format has an independent raw code reference")
    report = {"scope": "unpacked_elements_and_scales", "design_sha256": design.sha256,
              "revision": source.REVISION, "source_sha256": digest, "seed": seed,
              "lengths": lengths, "eager": counts, "export_depth": size + 1,
              **package_cases(design, out, cases)}
    write_pretty_json(out / "codes.json", report)
    return report
