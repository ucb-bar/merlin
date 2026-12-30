"""Resolve inputs and RTL selectors from a design's CIRCT declaration."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from merlin.common import paths
from merlin.infra.toolchains import ToolNotFound, env_var, resolve
from merlin.oot import designs
from merlin.tools.circt.facts import FactSet


def _rtl_record(node):
    """Parse only the two public constructors. Never execute code from a supplied config."""
    from merlin.contracts.hardware.configuration import ControllerStream, RTL

    def fields(call, name):
        if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                or call.func.id != name or call.args or any(not k.arg for k in call.keywords)
                or len({k.arg for k in call.keywords}) != len(call.keywords)):
            raise ValueError(f"expected {name} with named literal arguments")
        return {k.arg: k.value for k in call.keywords}

    if not isinstance(node, ast.Call):
        return ast.literal_eval(node)
    options = fields(node, "RTL")
    controller = options.pop("controller", None)
    stream = None
    if controller is not None:
        pins = fields(controller, "ControllerStream")
        stream = ControllerStream(**{key: ast.literal_eval(value) for key, value in pins.items()})
    return RTL(controller=stream, **{k: ast.literal_eval(v) for k, v in options.items()}).record()


def rtl_declaration(target: str, design: Path | None = None) -> tuple[Path, dict]:
    """Read the data-only CIRCT assignment without importing an external design."""
    checked = [root / name for root in designs.candidates(target, design)
               for name in ("spec/config.py", "config.py")]
    for config in checked:
        if not config.is_file():
            continue
        tree = ast.parse(config.read_text(), filename=str(config))
        values = [node.value for node in tree.body if isinstance(node, ast.Assign)
                  and any(isinstance(k, ast.Name) and k.id == "CIRCT" for k in node.targets)]
        if not values:
            continue
        if len(values) != 1:
            raise ValueError(f"{config}: expected a single CIRCT declaration")
        try:
            declaration = _rtl_record(values[0])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{config}: CIRCT must contain literal data") from exc
        break
    else:
        raise FileNotFoundError("CIRCT declaration missing: " + ", ".join(map(str, checked)))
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
    return (config.parent.parent if config.parent.name == "spec" else config.parent), declaration


def _env(design: Path, declaration: dict, key: str) -> str | None:
    canonical = design.name
    alias = declaration.get("env_target", canonical)
    # `env_target` names a second prefix under which the design's variables may be set.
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
    return _facts_dir(*rtl_declaration(target, design))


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
    design, declaration = rtl_declaration(target, design)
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
