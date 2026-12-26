"""Resolve inputs and RTL selectors from a design's CIRCT declaration."""

from __future__ import annotations

import json
from pathlib import Path

from merlin.common import paths
from merlin.infra.toolchains import ToolNotFound, env_var, resolve
from merlin.oot import designs
from merlin.tools.circt.facts import FactSet


def _declaration(target: str, design: Path | None) -> tuple[Path, dict]:
    config, checked = designs.find(target, "circt.json", design)
    if config is None:
        raise FileNotFoundError("CIRCT declaration missing: " + ", ".join(map(str, checked)))
    declaration = json.loads(config.read_text())
    if not isinstance(declaration, dict):
        raise ValueError(f"{config}: expected an object")
    for key in ("name", "top"):
        if not isinstance(declaration.get(key), str) or not declaration[key]:
            raise ValueError(f"{config}: expected a nonempty {key}")
    if Path(declaration["name"]).name != declaration["name"] or declaration["name"] in (".", ".."):
        raise ValueError(f"{config}: name must be a directory component")
    if "env_target" in declaration and (
        not isinstance(declaration["env_target"], str) or not declaration["env_target"].isidentifier()
    ):
        raise ValueError(f"{config}: env_target must be an identifier")
    for key in ("commands", "packed_inputs", "register_arrays"):
        selectors = declaration.get(key, [])
        if not isinstance(selectors, list) or not all(isinstance(item, str) and ":" in item for item in selectors):
            raise ValueError(f"{config}: {key} must be a list of PATH:PORT selectors")
    return config.parent, declaration


def _env(design: Path, declaration: dict, key: str) -> str | None:
    canonical = design.name
    alias = declaration.get("env_target", canonical)
    # `env_target` is an earlier spelling of the target's variables, kept as an alias.
    for origin in designs.ORIGINS:
        for target in dict.fromkeys((canonical, alias)):
            value, found = designs.lookup(paths.target_env_name(target, key), design)
            if found == origin:
                return value
    return None


def _facts_dir(design: Path, declaration: dict) -> Path:
    if configured := _env(design, declaration, "FACTS"):
        return Path(configured)
    root = designs.env("MERLIN_CIRCT_FACTS", design)
    return (Path(root) if root else paths.tools_dir() / "circt") / declaration["name"]


def facts_dir(target: str, design: Path | None = None) -> Path:
    """Resolve the durable facts directory for a configured target."""
    return _facts_dir(*_declaration(target, design))


def extraction_options(
    target: str,
    *,
    design: Path | None = None,
    fir: Path | None = None,
    hw: Path | None = None,
    source_root: Path | None = None,
    mode: str | None = None,
    firtool: str | Path | None = None,
    circt_opt: str | Path | None = None,
) -> dict:
    """Resolve an elaboration or location-bearing HW input and its tool paths."""
    if fir is not None and hw is not None:
        raise ValueError("pass only one of fir or hw")
    design, declaration = _declaration(target, design)
    cached = _facts_dir(design, declaration)
    receipt = cached / "facts.json"
    previous = FactSet.read(receipt).inputs if receipt.is_file() else {}
    mode = mode or designs.env("MERLIN_CIRCT_INPUT", design) or designs.env("MERLIN_TUTORIAL_CIRCT_INPUT", design)
    if mode not in (None, "auto", "fir", "hw"):
        raise ValueError("CIRCT input mode must be auto, fir, or hw")
    if (fir is not None and mode == "hw") or (hw is not None and mode == "fir"):
        raise ValueError("the explicit RTL input conflicts with the selected input mode")
    explicit = fir is not None or hw is not None
    configured_fir = fir if explicit else _env(design, declaration, "FIR")
    configured_hw = hw if explicit else _env(design, declaration, "GENERIC_HW")
    fir = configured_fir or (None if explicit or configured_hw else previous.get("firrtl", {}).get("path"))
    hw = Path(configured_hw or cached / "top.generic.mlir")
    settings = {
        "top": declaration["top"],
        "name": declaration["name"],
        "commands": declaration.get("commands", []),
        "packed_inputs": declaration.get("packed_inputs", []),
        "register_arrays": declaration.get("register_arrays", []),
        "source_root": Path(source_root or _env(design, declaration, "SOURCE_ROOT")
                            or previous.get("source_root") or paths.repo_root()),
    }

    if mode != "hw" and fir and (configured_fir or Path(fir).is_file()):
        tools = {}
        for tool, override in (("firtool", firtool), ("circt-opt", circt_opt)):
            configured = override or designs.env(env_var(tool), design)
            pinned = previous.get("tools", {}).get(tool, {}).get("path")
            selected = configured or (pinned if pinned and Path(pinned).is_file() else None)
            try:
                tools[tool.replace("-", "_")] = resolve(tool, selected).path
            except ToolNotFound:
                if configured or configured_fir or mode == "fir":
                    raise
                break
        else:
            return settings | tools | {"fir": Path(fir)}

    env_target = declaration.get("env_target", design.name)
    if mode == "fir":
        raise FileNotFoundError(f"Set {paths.target_env_name(env_target, 'FIR')} to elaborated {declaration['top']} FIRRTL")
    if not hw.is_file():
        raise FileNotFoundError(f"CIRCT input is missing: {hw}. Set {paths.target_env_name(env_target, 'FIR')}"
                                f" and CIRCT tools or set {paths.target_env_name(env_target, 'GENERIC_HW')}")
    return settings | {"hw": hw}
