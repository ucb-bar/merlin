"""Export a signed PyTorch convolution, expose a matrix dispatch and replay both representations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from m2m import convert

from merlin.compiler.pipeline import _run
from merlin.contracts import load_design
from merlin.testgen.eqsat import generate


class WidenedConvolution(torch.nn.Module):
    def forward(self, image, weights):
        return torch.nn.functional.conv2d(image.int(), weights.int(), padding=(1, 1))


def capture(directory):
    inputs = (torch.arange(-12, 12, dtype=torch.int8).reshape(1, 2, 4, 3),
              torch.arange(-19, 17, dtype=torch.int8).reshape(3, 2, 3, 2))
    model = WidenedConvolution()
    exported = torch.export.export(model, inputs)
    source = convert(exported, inputs, conv_lowering="direct")
    source.module.verify()
    torch.export.save(exported, directory / "program.pt2")
    (directory / "program.mlir").write_text(source.mlir_text)
    expected = model(*inputs).numpy()
    args = [v.numpy() for v in inputs]
    np.savez(directory / "tensors.npz", arg0=args[0], arg1=args[1], out0=expected)
    return args, expected


def run(directory, lean_project=None, lake="lake"):
    directory.mkdir(parents=True, exist_ok=False)
    args, expected = capture(directory)
    design = load_design(Path(__file__).resolve().parents[6] / "examples/designs/gemmini/spec")
    result = generate(design, directory / "derived", program=directory / "program.mlir", rule="padded-dot",
                      lean_project=lean_project, lake=lake)
    if result["status"] != "matched" or result["interface"]["dispatches"] != {design.name: 1}:
        raise ValueError("expected one outlined convolution product")
    for filename in ("packed.mlir", "interface.mlir"):
        actual, _ = _run((directory / "derived" / filename).read_text(), args)
        np.testing.assert_array_equal(actual[0], expected, strict=True)
    (directory / "execution.json").write_text(json.dumps({
        "source": "eager PyTorch signed-byte operands widened to i32",
        "export": "program.pt2", "capture": "program.mlir", "results": "derived/report.json",
        "packed_exact": True, "interface_exact": True, "elements": expected.size,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean-project", type=Path)
    parser.add_argument("--lake", default="lake")
    opts = parser.parse_args()
    run(opts.output, opts.lean_project, opts.lake)
