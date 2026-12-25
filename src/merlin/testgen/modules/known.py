"""Known bugs between PyTorch and the device, and the calls that run into them.

The tests are there to find errors in a compiler for a design. A program that model2MLIR or Merlin itself cannot handle yet
only stops a batch, so no block and no mix is made that has such a call. A bug can depend on the format of an operand or on how
it is stored in memory. For that reason ``run`` watches the calls that PyTorch really makes.

Remove an entry when its bug is fixed, and the tests come back. ``merlin design module-tests --module NAME`` captures a block
in any case, to try that. Operators that model2MLIR cannot lower at all are in ``LEFT_OUT`` of :mod:`.pool`.
"""

from __future__ import annotations

import torch
from torch.utils._python_dispatch import TorchDispatchMode

FP8 = {torch.float8_e4m3fn, torch.float8_e5m2}


def _transposed(operands, options):
    return any(not operand.is_contiguous() for operand in operands)


def _fp8(operands, options):
    return bool(FP8 & {options.get("dtype"), *(operand.dtype for operand in operands)})


BUGS = {        # ATen function -> (does a call with these tensors and keywords run into it?, what goes wrong)
    "lerp": (_transposed, "model2MLIR leaves a call to prims.copy_strided if an operand of lerp is transposed"),
    "_to_copy": (_fp8, "Merlin cannot compile a cast from or to FP8 for the host"),
}


class KnownBug(ValueError):
    """There is no way to use an operator without running into a bug."""


class _Watch(TorchDispatchMode):
    found = None

    def __torch_dispatch__(self, call, types, args=(), kwargs=None):
        hits, why = BUGS.get(call._schema.name.removeprefix("aten::"), (None, None))
        if hits and hits([one for one in args if isinstance(one, torch.Tensor)], kwargs or {}):
            self.found = why
        return call(*args, **(kwargs or {}))


def run(function, *inputs):
    """The result of a function, and what goes wrong if it is compiled, or None."""
    with _Watch() as watch:
        result = function(*inputs)
    return result, watch.found
