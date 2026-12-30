"""Capture a full-depth projection using the declared seeded arithmetic."""

from pathlib import Path

from merlin.common.digest import sha256_bytes, write_pretty_json
from merlin.contracts.dialects.virtual import evaluate_virtual_tile


def capture(design, mapping, lhs, rhs, directory, *, full_reduction, row=0, column=0):
    import numpy as np
    import torch
    from m2m import convert
    from m2m.contract_tile import tile

    from merlin.compiler.quantization.anchored import (
        CalibratedMatmul,
        instruction_inputs,
        recipe,
    )
    from merlin.testgen.quantization.operand import check_codes, exponent

    model = CalibratedMatmul(design, mapping, lhs, rhs)
    m, n, k = model.m, model.n, model.step
    if lhs.shape[0] < m or rhs.shape[1] < n:
        raise ValueError("expected a complete output tile")
    if not full_reduction and (lhs.shape != (m, k) or rhs.shape != (k, n)):
        raise ValueError("single-instruction capture requires two exact panels")
    if not 0 <= row <= lhs.shape[0] - m or not 0 <= column <= rhs.shape[1] - n:
        raise ValueError("the calibrated operands must cover the requested output tile")
    maximum = design.reduction_policy(mapping)["encoding"]["finite_max"]
    exponents = model.activation, model.weights[0]
    if tuple(exponent(np.asarray(x), maximum) for x in (lhs, rhs)) != exponents:
        raise ValueError("calibrated scales differ from the complete operand peaks")
    logical = (torch.as_tensor(lhs[row:row + m]).contiguous(),
               torch.as_tensor(rhs[:, column:column + n]).contiguous())
    a, b = model.pack(*logical)
    packing = [check_codes(design, mapping, x.numpy(), scale, codes.view(torch.uint8).numpy())
               for x, scale, codes in zip((logical[0], logical[1].T), exponents, (a, b), strict=True)]
    windows = instruction_inputs(a, b, k)
    identity = model.identity

    class Chain(torch.nn.Module):
        def forward(self, *windows):
            result = None
            for i in range(0, len(windows), 2):
                result = tile(windows[i], windows[i + 1], *identity, result)
            return result

    program = torch.export.export(Chain(), windows)
    converted = convert(program, windows)
    converted.module.verify()
    if converted.opaque_calls:
        raise ValueError("unlowered operation in the contracted product")
    raw = program.module()(*windows).contiguous().view(torch.uint16).numpy()
    # Independently evaluate each window with integer shifts, including the rounded continuation.
    seed = ()
    updates = []
    for x, w in zip(windows[::2], windows[1::2], strict=True):
        operands = [v.view(torch.uint8).numpy().tobytes() for v in (x, w)]
        result = evaluate_virtual_tile(design, mapping, *operands, *seed)
        updates.append({"operands": [sha256_bytes(v) for v in operands],
                        "seed": sha256_bytes(seed[0]) if seed else None, "result": sha256_bytes(result)})
        seed = (result,)
    np.testing.assert_array_equal(raw, np.frombuffer(seed[0], "<u2").reshape(m, n), strict=True)
    restored = model(*logical).contiguous().view(torch.uint16).numpy()
    directory = Path(directory)
    directory.mkdir(parents=True)
    torch.export.save(program, directory / "program.pt2")
    (directory / "program.mlir").write_text(converted.mlir_text)
    write_pretty_json(directory / "recipe.json", recipe(design, mapping))
    np.savez(directory / "tensors.npz", lhs=logical[0].numpy(), rhs=logical[1].numpy(),
             lhs_fp8=a.view(torch.uint8).numpy(), rhs_fp8=b.view(torch.uint8).numpy(),
             lhs_exponent=np.int32(model.activation), rhs_exponent=np.int32(model.weights[0]),
             result_bf16=raw, restored_bf16=restored)
    report = {"mapping": mapping, "checked_result_words": raw.size, "scale_exponents": list(exponents),
              "physical_windows": len(windows) // 2, "depth": model.depth, "machine_execution": "unmeasured",
              "packing": packing, "updates": updates}
    write_pretty_json(directory / "verification.json", report)
    return report
