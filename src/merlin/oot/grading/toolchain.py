"""The bare-metal RISC-V toolchain a harness is compiled and linked with.

From ``$RISCV`` or the chipyard checkout ``$MERLIN_EXT_CHIPYARD`` (environment or ``.env``):
GCC from ``$RISCV/bin`` or the checkout's ``.conda-env/riscv-tools/bin``, and riscv-tests'
``crt.S``, ``syscalls.c`` and ``test.ld`` from ``toolchains/riscv-tools/riscv-tests``. The
simulators that run the result are a design's declarations (:mod:`merlin.oot.engines`).
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from merlin.common.paths import env as config_env
from merlin.oot.engines.base import ToolsMissing

GCC = "riscv64-unknown-elf-gcc"
CFLAGS = (
    "-march=rv64gc", "-mabi=lp64d", "-mcmodel=medany", "-static", "-nostdlib", "-nostartfiles", "-O2", "-std=gnu99",
    "-fno-common", "-fno-builtin-printf", "-fno-tree-loop-distribute-patterns", "-DPREALLOCATE=1",
    "-Wl,--no-warn-rwx-segments",
)  # fmt: skip


@dataclass(frozen=True)
class Tools:
    """Where the toolchain and riscv-tests are on this host."""

    bin: Path
    tests: Path
    chipyard: Path | None = None

    @classmethod
    def find(cls) -> Tools:
        root = config_env("MERLIN_EXT_CHIPYARD")
        chipyard = Path(root) if root else None
        bins = [Path(r) / "bin" for r in [config_env("RISCV")] if r]
        tests = []
        if chipyard is not None:
            bins.append(chipyard / ".conda-env" / "riscv-tools" / "bin")
            tests = [chipyard / "toolchains" / "riscv-tools" / "riscv-tests"]
        found = next((b for b in bins if (b / GCC).is_file()), None)
        common = next((t for t in tests if (t / "benchmarks" / "common" / "crt.S").is_file()), None)
        if found is None or common is None:
            raise ToolsMissing(
                f"no {GCC} or riscv-tests: set MERLIN_EXT_CHIPYARD (environment or .env) to a chipyard checkout"
            )
        return cls(found, common, chipyard)

    def compile_env(self) -> dict[str, str]:
        """What a compile command sees: ``RISCV`` and the toolchain first on ``PATH``.

        The chipyard toolchain ships an older ``llc``, so ``LLVM_BIN`` names Merlin's LLVM
        (``$MERLIN_MLIR_INSTALL/bin``) for compilers that generate code with it, unless set.
        """
        env = {"RISCV": str(self.bin.parent), "PATH": f"{self.bin}{os.pathsep}{os.environ.get('PATH', '')}"}
        mlir = config_env("MERLIN_MLIR_INSTALL")
        if not os.environ.get("LLVM_BIN") and mlir and (Path(mlir) / "bin" / "llc").exists():
            env["LLVM_BIN"] = str(Path(mlir) / "bin")
        return env

    def link(self, sources: list[Path], elf: Path) -> str:
        common = self.tests / "benchmarks" / "common"
        command = [
            str(self.bin / GCC), *CFLAGS, f"-I{self.tests / 'env'}", f"-I{common}", "-T", str(common / "test.ld"),
            *map(str, sources), str(common / "crt.S"), str(common / "syscalls.c"), "-lgcc", "-o", str(elf),
        ]  # fmt: skip
        proc = subprocess.run(command, capture_output=True, text=True)
        return "" if proc.returncode == 0 else " | ".join(proc.stderr.strip().splitlines()[-3:])


__all__ = ["CFLAGS", "GCC", "Tools"]
