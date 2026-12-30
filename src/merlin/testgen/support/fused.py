"""Direct MLIR and rounding-state witnesses for single-rounding lane operations."""

from pathlib import Path

import numpy as np

from merlin.compiler.discovery import discover
from merlin.contracts.isa.policy import forbidden
from merlin.contracts.kernels import kernels
from merlin.contracts.model import Design
from merlin.contracts.views import Record
from merlin.testgen.qualification.indexed import evaluate
from merlin.verification import reference


def _program(width: int) -> str:
    tensor = f"tensor<{width}xf32>"
    maps = ", ".join(["affine_map<(d0) -> (d0)>"] * 4)
    return f"""builtin.module {{
  func.func @forward(%a: {tensor}, %b: {tensor}, %c: {tensor}) -> {tensor} {{
    %out = "tensor.empty"() : () -> {tensor}
    %r = linalg.generic {{
      indexing_maps = [{maps}], iterator_types = ["parallel"]
    }} ins(%a, %b, %c : {tensor}, {tensor}, {tensor}) outs(%out : {tensor}) {{
    ^bb0(%x: f32, %y: f32, %z: f32, %unused: f32):
      %fused = math.fma %x, %y, %z : f32
      linalg.yield %fused : f32
    }} -> {tensor}
    func.return %r : {tensor}
  }}
}}
"""


def generate_fused(root: Path, design: Design) -> list[Record]:
    """Keep fused witnesses distinct from PyTorch multiply followed by addition."""
    rows: list[Record] = []
    blocked = set(forbidden(design))
    for k in kernels(design):
        eq = k.equation
        if eq.op != "fma":
            continue
        row: Record = {"mapping": k.name, "instruction": k.instruction, "policy": eq.numerical_policy,
                       "device_executed": False, "fx_match": False}
        rows.append(row)
        if k.instruction.partition(".")[0] in blocked:
            row["status"] = "forbidden"
            continue
        if (len(eq.axes) != 1 or any(r.projection() != eq.axes for r in eq.reads)
                or len({t.name for t in eq.inputs}) != 3 or eq.axes[0].extent > 4096
                or {eq.numerical_policy, *eq.input_policies} not in ({"fp32_rne"}, {"fp32_frm"})
                or any(t.dtype != "float32" for t in (*eq.inputs, eq.output.tensor))):
            row["status"] = "unsupported_domain"
            continue
        width = eq.axes[0].extent
        dest = root / "fused" / k.name
        dest.mkdir(parents=True)
        row["directory"] = str(dest.relative_to(root))
        ulp = 2.0**-23
        a, b, c = (np.resize(np.array(vals, np.float32), width) for vals in (
            [1 + ulp, 1, -1, -0.0], [1 - ulp, 1, 1, 2], [-1, ulp / 2, -ulp / 2, -0.0],
        ))
        if eq.numerical_policy == "fp32_frm":
            # Never turn a runtime-selected operation into an unconditional MLIR match.
            modes = {f"rm{i}": evaluate(eq, (a, b, c), rounding=i) for i in range(5)}
            np.savez(dest / "tensors.npz", arg0=a, arg1=b, arg2=c, **modes)
            row.update(status="requires_live_rounding", sampled_modes=list(range(5)))
            continue
        text = _program(width)
        expected = evaluate(eq, (a, b, c))
        actual, = reference.evaluate(reference.parse(text), [a, b, c])
        if actual.tobytes() != expected.tobytes() or (a * b + c).tobytes() == expected.tobytes():
            raise ValueError("FMA must match the oracle and distinguish a split multiply and add")
        matches = discover(design, text)["indexed_candidates"]["matches"]
        if not any(w["mapping"] == k.name for w in matches):
            raise ValueError("explicit math.fma does not match the declared instruction")
        (dest / "program.mlir").write_text(text)
        np.savez(dest / "tensors.npz", arg0=a, arg1=b, arg2=c, out0=expected)
        row.update(status="checked_mlir", split_rejected=True)
    return rows
