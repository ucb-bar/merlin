"""Instantiate the indexed zero-padding law on a bounded PyTorch cross-correlation."""

import numpy as np

from merlin.compiler.discovery.padded_dot import has_raw_readout
from merlin.contracts.numerics.arithmetic import signed_dot_derivation


def capture_padded(design, mapping, folder):
    from m2m.api import convert
    import torch
    from torch.nn import functional

    _, _, depth = design.software["mappings"][mapping]["tile"]
    channels = min(2, max(1, depth // 6))
    if not has_raw_readout(design, mapping) or not signed_dot_derivation(design, mapping, channels * 6):
        return False

    class CrossCorrelation(torch.nn.Module):
        def forward(self, image, weight):
            return functional.conv2d(image.int(), weight.int(), padding=(1, 1))

    # A non-square window distinguishes the two spatial coordinates in the proof;
    # the padding exercises both zero and in-bounds terms in a single capsule.
    generator = torch.Generator().manual_seed(42)
    args = tuple(torch.randint(-32, 32, dims, dtype=torch.int8, generator=generator)
                 for dims in [(1, channels, 4, 3), (3, channels, 3, 2)])
    exported = torch.export.export(CrossCorrelation(), args)
    source = convert(exported, args, conv_lowering="direct")
    source.module.verify()
    folder.mkdir(parents=True)
    torch.export.save(exported, folder / "program.pt2")
    (folder / "program.mlir").write_text(source.mlir_text)
    expected = exported.module()(*args).numpy()
    np.savez(folder / "tensors.npz", arg0=args[0].numpy(), arg1=args[1].numpy(), out0=expected)
    return True
