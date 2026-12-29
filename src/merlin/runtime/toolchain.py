"""The bare-metal RISC-V toolchain a harness is compiled and linked with.

From ``$RISCV`` or the chipyard checkout ``$MERLIN_EXT_CHIPYARD`` (environment or ``.env``):
GCC from ``$RISCV/bin`` or the checkout's ``.conda-env/riscv-tools/bin``, and riscv-tests'
``crt.S``, ``syscalls.c`` and ``test.ld`` from ``toolchains/riscv-tools/riscv-tests``. The
simulators that run the result are a design's declarations (:mod:`merlin.oot.engines`).

The default startup uses the shared runtime cache. A provider's startup and helper sources
are built for each link with the provider's tools in a fresh temporary directory.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from merlin.common import cache, cpu_pool
from merlin.infra import phase_usage
from merlin.common.paths import env as config_env
from merlin.oot.engines.base import ToolsMissing

if TYPE_CHECKING:
    from .host_phase import HostProfile

GCC = "riscv64-unknown-elf-gcc"
CFLAGS = (
    "-march=rv64gc", "-mabi=lp64d", "-mcmodel=medany", "-static", "-nostdlib", "-nostartfiles", "-O2", "-std=gnu99",
    "-fno-common", "-fno-builtin-printf", "-fno-tree-loop-distribute-patterns", "-DPREALLOCATE=1",
    "-Wl,--no-warn-rwx-segments",
)  # fmt: skip

# libm needs __errno, and libc would bring a heap with it.
DEVICE_LIBRARIES = (Path(__file__).with_name("errno.c"), "-lm", "-lgcc")


def host_link_inputs(profile, *, include_device=False):
    """Link platform-provided host services and any additional device dependencies."""
    support = [Path(__file__).with_name("memref_copy.c")]
    host = profile.link_inputs or ()
    if profile.toolchain is None and profile.link_inputs is None:
        support += [Path(__file__).with_name(name) for name in ("rv64_libc.c", "bf16.c")]
        host = ("-lm", "-lc", "-lgcc")
    device = (profile.device_link_inputs or ()) if include_device else ()
    return (*support, *device, *host)


@dataclass(frozen=True)
class NativeToolchain:
    """Compiler-repository choices for assembling and linking a native session."""

    cc: str
    objcopy: str
    bin_dir: str
    runtime_root: str
    cflags: tuple[str, ...]
    includes: tuple[str, ...]
    startup: tuple[str, ...]
    linker_script: str
    checkout: Path | None = Path(".")


@dataclass(frozen=True)
class Tools:
    """Where the toolchain and its runtime sources are on this host."""

    bin: Path
    tests: Path
    chipyard: Path | None = None
    native: NativeToolchain | None = None
    profile: HostProfile | None = None

    @classmethod
    def find(cls, native: NativeToolchain | None = None, *, repo: Path | None = None) -> Tools:
        from .host_phase import HostProfile

        profile = HostProfile.load(repo or Path(".")) if native is None else None
        if native is None:
            native = profile.toolchain
        if native is not None:
            if native.checkout is None:
                raise ToolsMissing("the provider's toolchain checkout is unset")
            bin_dir = native.checkout / native.bin_dir
            runtime = native.checkout / native.runtime_root
            tools = (bin_dir / native.cc, bin_dir / native.objcopy)
            if (all(tool.is_file() and os.access(tool, os.X_OK) for tool in tools)
                    and all((runtime / path).is_file() for path in (*native.startup, native.linker_script))):
                return cls(bin_dir, runtime, native=native, profile=profile)
            raise ToolsMissing(f"no executable {native.cc} and {native.objcopy} in {bin_dir} or runtime sources in {runtime}")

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
        return cls(found, common, chipyard, profile=profile)

    @property
    def cc(self) -> Path:
        return self.bin / (self.native.cc if self.native is not None else GCC)

    @property
    def objcopy(self) -> Path:
        return self.bin / (self.native.objcopy if self.native is not None else "riscv64-unknown-elf-objcopy")

    @property
    def cflags(self) -> tuple[str, ...]:
        return self.native.cflags if self.native is not None else CFLAGS

    def compile_env(self) -> dict[str, str]:
        """Put Merlin's LLVM, unless overridden, and the selected tools first on ``PATH``."""
        env = {"PATH": f"{self.bin}{os.pathsep}{os.environ.get('PATH', '')}"}
        if self.native is None:
            env["RISCV"] = str(self.bin.parent)
        mlir = config_env("MERLIN_MLIR_INSTALL")
        if mlir:
            env["MERLIN_MLIR_INSTALL"] = str(mlir)
        llvm_bin = config_env("LLVM_BIN")
        if not llvm_bin and mlir and (Path(mlir) / "bin" / "llc").is_file():
            llvm_bin = str(Path(mlir) / "bin")
        if llvm_bin:
            env["LLVM_BIN"] = llvm_bin
            if self.native is None:  # Chipyard's tools include an older LLVM
                env["PATH"] = f"{llvm_bin}{os.pathsep}{env['PATH']}"
        return env

    def child_env(self) -> dict[str, str]:
        """Preserve the parent environment and prioritize the provider's sibling tools."""
        return cpu_pool.child_env(os.environ | self.compile_env() if self.native is not None else None)

    def _includes(self) -> list[str]:
        includes = self.native.includes if self.native is not None else ("env", "benchmarks/common")
        return [f"-I{self.tests / path}" for path in includes]

    def runtime(self) -> list[Path]:
        """Return the declared provider inputs or the cached default startup objects.

        Falls back to the sources (compiled into every link) when they cannot be compiled alone.
        """
        if self.native is not None:
            return [self.tests / path for path in self.native.startup]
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

    def link(self, sources: list[Path], elf: Path, *, host: bool = False,
             link_inputs: tuple[str | Path, ...] | None = None, far_session: bool = False, map_file: Path | None = None) -> str:
        """Link the harness with shared host support and any supplied runtime inputs in order. The linker writes to
        ``map_file`` which bytes came from which input."""
        script = (self.tests / self.native.linker_script if self.native is not None
                  else self.tests / "benchmarks" / "common" / "test.ld")
        scripts = [*([f"-Wl,-Map={map_file}"] if map_file else []), "-T", str(script)]
        if far_session:
            if self.native is not None:
                raise ValueError("far session arguments require the built-in RV64 linker and startup")
            scripts[:0] = ["-T", str(Path(__file__).with_name("rv64_session.ld"))]
        support = [Path(__file__).with_name("memref_copy.c")] if host else []
        if link_inputs is None:
            link_inputs = DEVICE_LIBRARIES if self.native is None else ()
        runtime = self.runtime()
        inputs = [*support, *runtime, *link_inputs]
        if self.native is None:
            # Keep the default startup's short jump to _init within range even
            # when the compiler emits a large .text section.
            sources = [*runtime, *sources]
            inputs = [*support, *link_inputs]
        driver = [str(self.cc), *self.cflags, *self._includes()]
        env = self.child_env()
        elf.unlink(missing_ok=True)
        stage = "compile"
        scratch = (tempfile.TemporaryDirectory(prefix="merlin-runtime-", dir=elf.absolute().parent)
                   if self.native is not None else nullcontext())
        try:
            with scratch as work:
                output = elf
                if work is not None:
                    output = Path(work) / "linked.elf"
                    for i, source in enumerate(inputs):
                        if isinstance(source, Path) and source.suffix in _SOURCE_SUFFIXES:
                            obj = Path(work) / f"{i}.o"
                            phase_usage.run("link", [*driver, "-c", str(source), "-o", str(obj)],
                                           check=True, text=True, env=env)
                            inputs[i] = obj
                stage = "link"
                phase_usage.run("link", [*driver, *scripts, *map(str, sources), *map(str, inputs), "-o", str(output)],
                               check=True, text=True, env=env)
                if work is not None:
                    output.replace(elf)
        except subprocess.CalledProcessError as error:
            if self.native is None:
                elf.unlink(missing_ok=True)
            detail = " | ".join((error.stderr or "").strip().splitlines()[-3:])
            return f"{stage} failed (exit {error.returncode})" + (f": {detail}" if detail else "")
        return ""


_SOURCE_SUFFIXES = {".c", ".cc", ".cp", ".cpp", ".CPP", ".cxx", ".c++", ".C", ".i", ".ii", ".s", ".S", ".sx"}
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
