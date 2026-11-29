"""Imports flow one way: codex, prompts <- nodes/experiments/subagents <- loops <- architect <- study <- cli."""

import ast
from pathlib import Path

AGENT = Path(__file__).resolve().parents[3] / "src" / "merlin" / "agent"

# package -> merlin.agent modules it must not import
RULES = {
    "codex": ("merlin.agent.",),
    "prompts": ("merlin.agent.",),
    "nodes": ("merlin.agent.architect", "merlin.agent.loops", "merlin.agent.cli", "merlin.agent.experiments"),
    "experiments": ("merlin.agent.architect", "merlin.agent.loops", "merlin.agent.cli", "merlin.agent.subagents"),
    "loops": ("merlin.agent.architect", "merlin.agent.cli"),
}


def _imports(path: Path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
        elif isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)


def test_imports_flow_one_way():
    offenders = []
    for package, banned in RULES.items():
        own = f"merlin.agent.{package}"
        for path in sorted((AGENT / package).rglob("*.py")):  # prompts/ holds one loader module
            for name in _imports(path):
                if name.startswith(banned) and not name.startswith(own):
                    offenders.append(f"{path.relative_to(AGENT)} imports {name}")
    assert not offenders
