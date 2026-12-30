#!/usr/bin/env bash
# Build the pinned LLVM/MLIR (third_party/llvm-project) that Merlin's native verification and
# C++ repositories use: mlir-opt, mlir-translate, clang, FileCheck and MLIR's CMake package.
#
# The pin is LLVM main (24.0.0git), whose llvm/CMakeLists.txt requires CMake >= 3.31; an older
# CMake fails at configure time. Put a newer one on PATH (for example `pip install cmake ninja`).
#
# usage: third_party/build-llvm.sh [PREFIX]
#   PREFIX defaults to $MERLIN_OUT_ROOT/toolchains/llvm (out/toolchains/llvm). The build tree is
#   PREFIX/../llvm-build. Afterwards set MERLIN_MLIR_INSTALL=PREFIX in the root .env.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
src="$root/third_party/llvm-project"
out="${MERLIN_OUT_ROOT:-$root/out}"
prefix="$(realpath -m "${1:-$out/toolchains/llvm}")"
build="$(dirname "$prefix")/llvm-build"

pin=$(git -C "$root" rev-parse HEAD:third_party/llvm-project)
if [ ! -f "$src/llvm/CMakeLists.txt" ] || [ "$(git -C "$src" rev-parse HEAD)" != "$pin" ]; then
  git -C "$root" submodule update --init --checkout --depth 1 third_party/llvm-project
fi
if [ "$(git -C "$src" rev-parse HEAD)" != "$pin" ]; then
  echo "LLVM checkout does not match the pinned revision $pin" >&2
  exit 1
fi
ccache=OFF
command -v ccache >/dev/null && ccache=ON

cmake -G Ninja -S "$src/llvm" -B "$build" \
  -DLLVM_ENABLE_PROJECTS="mlir;clang" \
  -DLLVM_TARGETS_TO_BUILD="X86;RISCV" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_ENABLE_RTTI=OFF \
  -DMLIR_ENABLE_EXECUTION_ENGINE=ON \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DLLVM_INSTALL_UTILS=ON \
  -DLLVM_CCACHE_BUILD="$ccache" \
  -DLLVM_PARALLEL_LINK_JOBS=8 \
  -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build "$build" --target install
echo "MERLIN_MLIR_INSTALL=$prefix"
