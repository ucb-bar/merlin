"""Upstream MLIR bufferization and CPU lowering for a tensor program."""

from xdsl.dialects import bufferization, func, tensor
from xdsl.dialects.builtin import TensorType
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Attribute, BlockArgument, SSAValue

_RESHAPES = (tensor.ExpandShapeOp, tensor.CollapseShapeOp, tensor.CastOp, tensor.ReshapeOp)
_SLICES = (tensor.ExtractSliceOp, tensor.InsertSliceOp)


def tensor_to_llvm(*, bare_pointers=False, expand_bf16=False, apfloat=False, stack_limit=None, fuse_host=False,
                   join_in_place=False, sized_results=False):
    """Use dense caller-owned result buffers and the requested memref argument convention.

    With ``join_in_place``, each part of a nested join is written into its final place, and the copy of a part
    onto itself folds after bufferization.

    With ``sized_results`` the program allocates its results and returns their descriptors through a C wrapper,
    because only the program knows their sizes.
    """
    func = "convert-func-to-llvm{use-bare-ptr-memref-call-conv}" if bare_pointers else "convert-func-to-llvm"
    results, clones = "buffer-results-to-out-params{modify-public-functions hoist-static-allocs},", ""
    if sized_results:
        func, results = "func.func(llvm-request-c-wrappers),convert-func-to-llvm", ""
        clones = "convert-bufferization-to-memref,"  # A returned view or argument gets its own buffer.
    arith = ",arith-expand{include-bf16}" if expand_bf16 else ""
    floats = "convert-arith-to-apfloat," if apfloat else ""
    promote = f"func.func(promote-buffers-to-stack{{max-alloc-size-in-bytes={stack_limit}}})," if stack_limit else ""
    # The shared normalizer limits fusion to one-to-one elementwise uses.
    # Upstream generic fusion can duplicate a nested reduction for every
    # consumer element when its result is broadcast.
    host = ("linalg-fold-into-elementwise,linalg-generalize-named-ops,canonicalize"
            if fuse_host else "linalg-generalize-named-ops,canonicalize" if join_in_place
            else "linalg-generalize-named-ops")
    empty, shared = (",eliminate-empty-tensors", "func.func(cse,canonicalize),") if join_in_place else ("", "")
    return (f"builtin.module(func.func({host}){empty},"
            "one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map},"
            f"{results}{shared}{promote}buffer-deallocation-pipeline,{clones}"
            f"func.func(convert-linalg-to-loops{arith}),{floats}convert-scf-to-cf,expand-strided-metadata,lower-affine,"
            "convert-math-to-llvm,convert-math-to-libm,finalize-memref-to-llvm,convert-arith-to-llvm,"
            "convert-index-to-llvm,convert-cf-to-llvm,"
            f"{func},reconcile-unrealized-casts)")


def _unfolded(value):
    """The tensor that ``value`` repeats once upstream folds reshape round trips and whole-tensor copies."""
    while not isinstance(value, BlockArgument):
        op = value.owner
        if isinstance(op, _RESHAPES) or isinstance(op, _SLICES) and op.operands[0].type == value.type:
            value = op.operands[0]
        elif isinstance(op, GenericOp) and isinstance(op.body.block.last_op, YieldOp):
            source = op.body.block.last_op.operands[op.results.index(value)]
            if not isinstance(source, BlockArgument) or source.index >= len(op.inputs):
                break
            value = op.inputs[source.index]
        else:
            break
    return value


def separate_results(module) -> int:
    """Give every returned tensor its own buffer, and return how many needed a copy.

    ``hoist-static-allocs`` erases a returned allocation for the first result that uses it. Before
    llvm/llvm-project#220232 it then reads the erased allocation for the next result and crashes.
    """
    copies = 0
    for op in list(module.walk()):
        if not isinstance(op, func.ReturnOp):
            continue
        seen: set[tuple[SSAValue, Attribute]] = set()
        for index, value in enumerate(op.operands):
            source = _unfolded(value)
            if (source, value.type) in seen and isinstance(value.type, TensorType):
                copy = bufferization.AllocTensorOp(value.type, copy=value)
                op.parent_block().insert_op_before(copy, op)
                op.operands[index] = copy.tensor
                copies += 1
            elif not isinstance(source, BlockArgument):
                seen.add((source, value.type))
    return copies
