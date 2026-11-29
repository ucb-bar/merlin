"""gsim: the same elaborated RTL as the Verilator simulation, compiled to C++ by gsim.

gsim (``github.com/copparihollmann/gsim``) emits a C++ model from the SoC's FIRRTL; the
chipyard harness in that repository links it with the test chip's TSI loader, UART and
``mm_magic`` memory. The binary for a target is ``$MERLIN_<TARGET>_GSIM``, else the older
spelling ``$MERLIN_GSIM_EMU_<TARGET>`` (environment, else ``.env``). It runs
``emulator <elf> +loadmem=<elf> +max-cycles=N``: the UART goes to stdout, the guest's exit
code becomes the process's, and a run out of cycles exits 124.

The builder writes ``build_receipt.json`` beside the binary (``merlin.gsim-model-build.v<N>``):
the FIRRTL, emitter and compiler digests behind those bytes. A receipt that names another
binary refuses the engine; ``MERLIN_GSIM_REQUIRE_RECEIPT=1`` refuses a binary without one.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from merlin.common.paths import env as config_env
from merlin.common.paths import target_env_name
from merlin.oot.engines import Engine, ToolsMissing, register

RECEIPT = "build_receipt.json"
REQUIRE_RECEIPT = "MERLIN_GSIM_REQUIRE_RECEIPT"
MAX_CYCLES = 200_000_000


def env_names(target: str) -> tuple[str, str]:
    """The variables naming a target's emulator, in order: ``MERLIN_<TARGET>_GSIM``, ``MERLIN_GSIM_EMU_<TARGET>``."""
    return target_env_name(target, "gsim"), f"MERLIN_GSIM_EMU_{target.upper()}"


@lru_cache(maxsize=8)
def _receipt(path: Path, mtime_ns: int) -> dict[str, Any]:
    return json.loads(path.read_text())


def receipt(binary: Path) -> dict[str, Any] | None:
    """The build receipt beside ``binary``, or None."""
    path = binary.parent / RECEIPT
    if not path.is_file():
        return None
    try:
        return _receipt(path, path.stat().st_mtime_ns)
    except (OSError, ValueError) as exc:
        raise ToolsMissing(f"gsim: unreadable {path}: {exc}") from exc


class Gsim(Engine):
    name = "gsim"
    fidelity = "rtl"

    def emulator(self, target: str) -> Path:
        """This target's emulator, checked against its receipt; raises ToolsMissing."""
        from merlin.oot.engines.pins import sha256

        names = env_names(target)
        configured = next((value for value in map(config_env, names) if value), None)
        if not configured or not Path(configured).is_file():
            raise ToolsMissing(f"no gsim emulator for {target}: set {names[0]} (or {names[1]})")
        binary = Path(configured)
        found = receipt(binary)
        if found is None:
            if (config_env(REQUIRE_RECEIPT) or "").strip().lower() in ("1", "true", "yes", "on"):
                raise ToolsMissing(f"gsim: no {RECEIPT} beside {binary} and {REQUIRE_RECEIPT} is set")
            return binary
        bound = (found.get("artifacts") or {}).get("binary", {}).get("sha256") or found.get("binary_sha256")
        if bound != sha256(binary):
            raise ToolsMissing(f"gsim: {binary.parent / RECEIPT} describes another binary (sha256 {bound})")
        return binary

    def command(self, tools, elf: Path, target: str, *, isa: str | None = None) -> list[str]:
        binary = self.emulator(target)
        return [str(binary), str(elf), f"+loadmem={elf}", f"+max-cycles={MAX_CYCLES}"]

    def binaries(self, tools, target: str) -> dict[str, Path]:
        return {target: self.emulator(target)}

    def observed_build(self, tools, target: str) -> dict[str, Any]:
        found = receipt(self.emulator(target)) or {}
        artifacts, emitters = found.get("artifacts") or {}, found.get("tools") or {}
        flags = next((c["argv"][1:-1] for c in found.get("commands", []) if c.get("stage") == "emit"), [])
        observed = {
            "firrtl_sha256": found.get("firrtl_sha256") or artifacts.get("firrtl", {}).get("sha256"),
            "emitter_sha256": emitters.get("gsim_emitter", {}).get("sha256"),
            "cxx_compiler_sha256": emitters.get("cxx_compiler", {}).get("sha256"),
            "emitter_flags": [f for f in flags if not f.startswith("--dir=")],
            "inputs_sha256": found.get("inputs_sha256"),
            "receipt_schema": found.get("schema_version"),
        }
        return {k: v for k, v in observed.items() if v}


register(Gsim())
