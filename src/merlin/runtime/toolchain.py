"""The bare-metal RISC-V toolchain a harness is compiled and linked with.

From ``$RISCV`` or the chipyard checkout ``$MERLIN_EXT_CHIPYARD`` (environment or ``.env``):
GCC from ``$RISCV/bin`` or the checkout's ``.conda-env/riscv-tools/bin``, and riscv-tests'
``crt.S``, ``syscalls.c`` and ``test.ld`` from ``toolchains/riscv-tools/riscv-tests``. The
simulators that run the result are a design's declarations (:mod:`merlin.oot.engines`).

``crt.S`` and ``syscalls.c`` are the same for every harness, so they are compiled once per
toolchain, flags and riscv-tests sources into the cache (``builds/riscv-runtime-*``,
:mod:`merlin.common.cache`) and every link uses those objects (:meth:`Tools.runtime`).
"""

from __future__ import annotations

import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

from merlin.common import cache, cpu_pool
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

    def _includes(self) -> list[str]:
        return [f"-I{self.tests / 'env'}", f"-I{self.tests / 'benchmarks' / 'common'}"]

    def runtime(self) -> list[Path]:
        """``crt.o`` and ``syscalls.o``: compiled once per toolchain, flags and sources, then reused from the cache.

        Falls back to the sources (compiled into every link) when they cannot be compiled alone.
        """
        common = self.tests / "benchmarks" / "common"
        sources = [common / "crt.S", common / "syscalls.c"]
        memo_key = (self, str(cache.root()))
        with _RUNTIME_LOCK:
            if memo_key in _RUNTIME and all(path.is_file() for path in _RUNTIME[memo_key]):
                return _RUNTIME[memo_key]
            inputs = {"gcc": str(self.bin / GCC), "gcc_sha256": cache.sha256(self.bin / GCC),
                      "version": _version(self.bin / GCC), "cflags": list(CFLAGS),
                      "env": cache.tree_digest(self.tests / "env"), "common": cache.tree_digest(common)}  # fmt: skip

            def build(directory: Path) -> None:
                for source in sources:
                    command = [str(self.bin / GCC), *CFLAGS, *self._includes(), "-c", str(source), "-o",
                               str(directory / f"{source.stem}.o")]  # fmt: skip
                    subprocess.run(command, capture_output=True, text=True, check=True, env=cpu_pool.child_env())

            try:
                entry = cache.memo("builds", "riscv-runtime", inputs, build)
                _RUNTIME[memo_key] = [entry / f"{source.stem}.o" for source in sources]
            except (OSError, subprocess.CalledProcessError):
                _RUNTIME[memo_key] = sources
            return _RUNTIME[memo_key]

    def link(self, sources: list[Path], elf: Path) -> str:
        common = self.tests / "benchmarks" / "common"
        command = [
            str(self.bin / GCC), *CFLAGS, *self._includes(), "-T", str(common / "test.ld"), *map(str, sources),
            *map(str, self.runtime()), "-lgcc", "-o", str(elf),
        ]  # fmt: skip
        proc = subprocess.run(command, check=False, capture_output=True, text=True, env=cpu_pool.child_env())
        return "" if proc.returncode == 0 else " | ".join(proc.stderr.strip().splitlines()[-3:])


_RUNTIME_LOCK = threading.Lock()
_RUNTIME: dict[tuple[Tools, str], list[Path]] = {}  # (tools, cache root) -> the objects every link uses


def _version(gcc: Path) -> str:
    """``gcc -v``'s last line: the version and build configuration of the toolchain it drives."""
    try:
        proc = subprocess.run([str(gcc), "-v"], check=False, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return (proc.stderr.strip().splitlines() or [""])[-1]


__all__ = ["CFLAGS", "GCC", "Tools"]
