"""The sandbox an OOT compiler is invoked in.

``CompileSandbox`` is verbatim from this file on ``refactor/incremental-migration``;
resolve a merge by taking that file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class CompileSandbox:
    denied: tuple[Path, ...]
    writable: tuple[Path, ...] = ()

    def with_scratch(self, scratch: Path) -> CompileSandbox:
        """Expose only this case's generated source and outputs inside a masked temp root."""
        return replace(self, writable=(*self.writable, scratch.resolve()))

    def argv(self) -> list[str]:
        access = {p.resolve(): "write" for p in self.writable}
        access.update((path, "deny") for path in self.denied)
        entries = ", ".join(f'{json.dumps(str(path))}="{mode}"' for path, mode in access.items())
        profile = f'{{extends=":workspace", filesystem={{{entries}}}, network={{enabled=false}}}}'
        return [
            "codex",
            "sandbox",
            "-c",
            f"permissions.merlin-grade={profile}",
            "-c",
            'default_permissions="merlin-grade"',
            "--",
        ]
