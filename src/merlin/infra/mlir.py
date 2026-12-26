"""Upstream MLIR bufferization and CPU lowering for a static tensor program."""


def tensor_to_llvm(*, bare_pointers=False, expand_bf16=False, apfloat=False, stack_limit=None, fuse_host=False):
    """Use dense caller-owned result buffers and the requested memref argument convention."""
    func = "convert-func-to-llvm{use-bare-ptr-memref-call-conv}" if bare_pointers else "convert-func-to-llvm"
    arith = ",arith-expand{include-bf16}" if expand_bf16 else ""
    floats = "convert-arith-to-apfloat," if apfloat else ""
    promote = f"func.func(promote-buffers-to-stack{{max-alloc-size-in-bytes={stack_limit}}})," if stack_limit else ""
    # The shared normalizer limits fusion to one-to-one elementwise uses.
    # Upstream generic fusion can duplicate a nested reduction for every
    # consumer element when its result is broadcast.
    host = ("linalg-fold-into-elementwise,linalg-generalize-named-ops,canonicalize"
            if fuse_host else "linalg-generalize-named-ops")
    return (f"builtin.module(func.func({host}),"
            "one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map},"
            "buffer-results-to-out-params{modify-public-functions hoist-static-allocs},"
            f"{promote}buffer-deallocation-pipeline,"
            f"func.func(convert-linalg-to-loops{arith}),{floats}convert-scf-to-cf,expand-strided-metadata,lower-affine,"
            "convert-math-to-llvm,convert-math-to-libm,finalize-memref-to-llvm,convert-arith-to-llvm,"
            "convert-index-to-llvm,convert-cf-to-llvm,"
            f"{func},reconcile-unrealized-casts)")
