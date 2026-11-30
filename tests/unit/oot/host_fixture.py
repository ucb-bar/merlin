"""A fixture compiler that lowers any prepared program to the host core with upstream MLIR: the reference
implementation the model families (:mod:`merlin.oot.grading.families`) are graded against in tests.

Its tile and isa levels only carry the program (base64, so no ``linalg`` op survives as a
statement); its last step lowers the original program with ``mlir-opt`` (bufferize, results
through out-parameters, loops, LLVM with bare-pointer memrefs: exactly the ``merlin.c`` ABI),
``mlir-translate`` and ``llc`` for RV64GC, and links in a small runtime for what the bare-metal
harness lacks (``malloc`` from a static arena, ``free``, MLIR's ``memrefCopy`` for strided
copies). It never uses the accelerator, so ``merlin oot offload`` rejects it; it exists to
show that a correct implementation of each family passes ``merlin oot run`` at every fidelity.

Tools: ``mlir-opt``, ``mlir-translate`` and ``llc`` from ``$MERLIN_MLIR_INSTALL/bin`` or ``PATH``.
"""

import os
import shutil
from pathlib import Path

from oot_fixtures import PASSES, make_compiler

CARRY = '''import base64
import re

PASS = "{pass_name}"


def convert(text: str) -> str:
    carried = re.search(r'program = "([^"]*)"', text)
    program = carried.group(1) if carried else base64.b64encode(text.encode()).decode()
    return '{op}() {{program = "%s"}} : () -> ()\\n' % program
'''

EMIT = '''

PIPELINE = ("builtin.module(func.func(linalg-generalize-named-ops),"
            "one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map},"
            "buffer-results-to-out-params{modify-public-functions hoist-static-allocs},buffer-deallocation-pipeline,"
            "func.func(convert-linalg-to-loops),convert-scf-to-cf,expand-strided-metadata,lower-affine,"
            "convert-math-to-llvm,finalize-memref-to-llvm,convert-arith-to-llvm,convert-index-to-llvm,"
            "convert-cf-to-llvm,convert-func-to-llvm{use-bare-ptr-memref-call-conv},reconcile-unrealized-casts)")

RUNTIME = r"""#include <stddef.h>
#include <stdint.h>
/* What lowered MLIR calls and the bare-metal harness does not provide. */
static unsigned char arena[256 << 20] __attribute__((aligned(64)));
static size_t used;
void *malloc(size_t size) {
  size_t start = (used + 63) & ~(size_t)63;
  if (start + size > sizeof arena) return 0;
  used = start + size;
  return arena + start;
}
void free(void *pointer) { (void)pointer; }
typedef struct { int64_t rank; int64_t *descriptor; } unranked;
/* descriptor: allocated, aligned, offset, sizes[rank], strides[rank] */
void memrefCopy(int64_t size, unranked *source, unranked *target) {
  int64_t rank = source->rank, *s = source->descriptor, *t = target->descriptor, index[16] = {0};
  char *from = (char *)s[1] + s[2] * size, *to = (char *)t[1] + t[2] * size;
  int64_t total = 1;
  for (int64_t d = 0; d < rank; d++) total *= s[3 + d];
  for (int64_t n = 0; n < total; n++) {
    int64_t a = 0, b = 0;
    for (int64_t d = 0; d < rank; d++) { a += index[d] * s[3 + rank + d]; b += index[d] * t[3 + rank + d]; }
    for (int64_t byte = 0; byte < size; byte++) to[b * size + byte] = from[a * size + byte];
    for (int64_t d = rank - 1; d >= 0; d--) { if (++index[d] < s[3 + d]) break; index[d] = 0; }
  }
}
"""


def emit(text, out):
    import os
    import shutil
    import subprocess
    from pathlib import Path

    def tool(name):
        install = os.environ.get("MERLIN_MLIR_INSTALL")
        found = shutil.which(name, path=str(Path(install) / "bin")) if install else None
        return found or shutil.which(name)

    program = base64.b64decode(re.search(r'program = "([^"]*)"', text).group(1)).decode()
    source, lowered, llvm, kernel = (out / n for n in ("program.mlir", "lowered.mlir", "program.ll", "program.o"))
    source.write_text(program.replace('"arith.addf"', '"arith.subf"') if WRONG else program)
    subprocess.run([tool("mlir-opt"), str(source), f"--pass-pipeline={PIPELINE}", "-o", str(lowered)], check=True)
    subprocess.run([tool("mlir-translate"), "--mlir-to-llvmir", str(lowered), "-o", str(llvm)], check=True)
    subprocess.run([tool("llc"), "-O2", "-mtriple=riscv64-unknown-elf", "-mattr=+m,+a,+f,+d,+c", "-target-abi=lp64d",
                    "-code-model=medium", "-filetype=obj", str(llvm), "-o", str(kernel)], check=True)
    (out / "runtime.c").write_text(RUNTIME)
    flags = ["-march=rv64gc", "-mabi=lp64d", "-mcmodel=medany", "-O2", "-ffreestanding", "-fno-builtin"]
    subprocess.run([shutil.which("riscv64-unknown-elf-gcc"), *flags, "-c", str(out / "runtime.c"), "-o",
                    str(out / "runtime.o")], check=True)
    subprocess.run([shutil.which("riscv64-unknown-elf-ld"), "-r", str(kernel), str(out / "runtime.o"), "-o",
                    str(out / "forward.o")], check=True)
    return "forward.o"
'''


def tools_available() -> bool:
    """Whether the upstream MLIR tools this fixture lowers with are found."""
    install = os.environ.get("MERLIN_MLIR_INSTALL")
    path = str(Path(install) / "bin") if install else None
    return all(shutil.which(n, path=path) or shutil.which(n) for n in ("mlir-opt", "mlir-translate", "llc"))


def make_host_compiler(repo: Path, accepts: list[str] | None = None, *, wrong: bool = False) -> Path:
    """The fixture compiler, lowering every program to the host core with upstream MLIR (``wrong``: every
    floating add becomes a subtraction, so bias and residual adds are wrong)."""
    import json

    make_compiler(repo)
    for directory, (pass_name, _target, op) in PASSES.items():
        text = CARRY.format(pass_name=pass_name, op=op)
        if directory == "isa_to_llvm":
            text += EMIT + f"\nWRONG = {wrong!r}\n"
        (repo / "conversion" / directory / "__init__.py").write_text(text)
    if accepts:
        raw = json.loads((repo / "merlin-oot.json").read_text())
        raw["accepts"] = accepts
        (repo / "merlin-oot.json").write_text(json.dumps(raw, indent=2))
    return repo
