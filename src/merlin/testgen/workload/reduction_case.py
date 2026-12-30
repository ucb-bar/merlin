"""Export complete, ordered reductions over selected output tiles of a captured contraction."""

from pathlib import Path

import numpy as np

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.contracts.numerics.continuation import Segment, order
from merlin.testgen.quantization.seeded import capture
from merlin.testgen.workload.pytorch_corpus import package_cases
from merlin.testgen.workload.tile_references import reference_source


def _check_schedule(folder, design, mapping, updates):
    """Require the exported operand order and one live SSA edge for each continuation."""
    from merlin.compiler.frontend import ir
    from merlin.compiler.schedule import program

    path = folder / "program-schedule.mlir"
    interface = folder / "interface.mlir"
    scheduled = program.read(path.read_text(), ir.parse(interface.read_text())).record()
    count = scheduled["input_count"]
    if not updates or count != 2 * len(updates):
        raise ValueError("expected a pair of input ports per reduction window")
    previous = None
    for i, (step, update) in enumerate(zip(scheduled["steps"], updates, strict=True)):
        ports = [2 * i, 2 * i + 1] + ([count + i - 1] if i else [])
        if (step.get("unit") != design.name or step.get("mapping") != mapping
                or step["inputs"] != ports or step["outputs"] != [count + i] or update["seed"] != previous):
            raise ValueError(f"broken operand or seed dependency at window {i}")
        previous = update["result"]
    if scheduled["returns"] != [count + len(updates) - 1]:
        raise ValueError("expected the last accumulator as the only result")
    return {"schedule_sha256": sha256_file(path), "interface_sha256": sha256_file(interface),
            "steps": len(updates), "completion": sorted({r["completion"] for r in scheduled["steps"]})}


def build_reduction(design, mapping, signature, contraction, out, *, rows, column):
    import torch

    from merlin.compiler.quantization.anchored import instruction_inputs, recipe

    m, n, step = signature.mnk
    height, k = contraction.lhs.shape
    width = contraction.rhs.shape[1]
    rows = (0,) if rows is None else tuple(rows)
    if (not rows or any(type(i) is not int or not 0 <= i < height for i in rows)
            or len(set(rows)) != len(rows) or type(column) is not int or not 0 <= column < width or not k):
        raise ValueError("expected distinct nonempty output tiles within the source contraction")
    fold = order(signature, design.reduction_policy(mapping), design.numerics.get("policy", {}))
    if fold is None or not fold.seed_operand:
        raise ValueError("full-depth capture requires a checked seed input")
    depth = k + (-k % step)
    parts = [Segment(start, start + step, "initial" if start == 0 else "seed") for start in range(0, depth, step)]
    plan = fold.check(depth, parts)

    # Pad missing output rows and columns only. Calibrate on each complete
    # operand so choosing a different output tile cannot change its codes.
    a, b = contraction.lhs, contraction.rhs
    if max(rows) + m > height:
        a = np.pad(a, ((0, max(rows) + m - height), (0, 0)))
    if column + n > width:
        b = np.pad(b, ((0, 0), (0, column + n - width)))
    cases, panels = [], []
    for row in rows:
        name = f"row_{row}"
        path = Path(out) / "pytorch" / name
        report = capture(design, mapping, a, b, path, full_reduction=True, row=row, column=column)
        with np.load(path / "tensors.npz", allow_pickle=False) as arrays:
            x, y = (torch.from_numpy(arrays[tag]).view(torch.float8_e4m3fn) for tag in ("lhs_fp8", "rhs_fp8"))
            physical = instruction_inputs(x, y, step)
            expected = arrays["result_bf16"]
            h, w = min(m, height - row), min(n, width - column)
            if np.any(expected[h:]) or np.any(expected[:, w:]):
                raise ValueError("padded output must contain positive zero")
            data = report.pop("updates")
            if len(data) != len(parts):
                raise ValueError("reduction did not issue every operand panel")
            cases.append((name, path, physical, [expected]))
            panels.append({"program": name, "m": [row, row + h], "n": [column, column + w], "k": [0, k],
                           "updates": data, "verification": report,
                           "tensors_sha256": sha256_file(path / "tensors.npz")})

    ref = {"kind": "anchored_fp8_bf16", "unit": design.name, "output_shape": [m, n]}
    body = recipe(design, mapping)
    verified = package_cases(design, out / "bound", cases, tile_recipe=body,
                             cpu_reference=ref, reference_source=reference_source(ref["kind"]))
    for panel in panels:
        folder = out / "bound" / "lowered" / panel["program"]
        panel["schedule"] = _check_schedule(folder, design, mapping, panel["updates"])
    receipt = {"schema": "merlin.application.reduction.v1", "source": contraction.source,
               "mapping": mapping, "tile_mkn": [m, step, n], "design_sha256": design.sha256,
               "padded_depth": depth, "order": fold.record(), "continuation": plan, "panels": panels,
               "recipe": body, "bound_bundle": "bound/bundle", "verification": verified,
               "scope": "complete K for selected outputs, quantized products before host epilogues"}
    write_pretty_json(out / "application-witness.json", receipt)
    return receipt
