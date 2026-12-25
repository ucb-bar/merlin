"""Upstream MLIR bufferization and CPU lowering for a static tensor program."""


BUFFERIZE = ("func.func(linalg-generalize-named-ops),"
             "one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map},"
             "buffer-results-to-out-params{modify-public-functions hoist-static-allocs}")


def tensor_to_llvm(*, bare_pointers=False, expand_bf16=False, bufferized=False):
    """Use dense caller-owned result buffers and the requested memref argument convention."""
    func = "convert-func-to-llvm{use-bare-ptr-memref-call-conv}" if bare_pointers else "convert-func-to-llvm"
    arith = ",arith-expand{include-bf16}" if expand_bf16 else ""
    prefix = "" if bufferized else f"{BUFFERIZE},buffer-deallocation-pipeline,"
    return (f"builtin.module({prefix}"
            f"func.func(convert-linalg-to-loops{arith}),convert-scf-to-cf,expand-strided-metadata,lower-affine,"
            "convert-math-to-llvm,convert-math-to-libm,finalize-memref-to-llvm,convert-arith-to-llvm,"
            "convert-index-to-llvm,convert-cf-to-llvm,"
            f"{func},reconcile-unrealized-casts)")
