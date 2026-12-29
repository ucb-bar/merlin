# Migrated from merlin-refactored@2451b8134: src/merlin/compiler/schedule/export.py
"""Export canonical shared compiler sources for explicit host review."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from importlib.metadata import distribution
from importlib.metadata import version as package_version
from pathlib import Path

from merlin.common.paths import module_source_path, python_source_dir
from merlin.compiler.target.common.library_sources import (
    library_modules,
    shared_library_sources,
)

# ---- export ------------------------------------------------------------------------------------

SCHEMA = "merlin.shared_scheduling_library"

# Public entry points must also be on the reviewed source roster.
PUBLIC_MODULES = (
    "merlin.compiler.lower.quant.requantization",
    "merlin.compiler.schedule.blocks",
    "merlin.compiler.target.systolic.shared_operands.shared_inputs",
    "merlin.compiler.target.systolic.panels.transfers",
    "merlin.compiler.target.common.loops.configuration_loops",
    "merlin.compiler.target.systolic.dense.compact",
    "merlin.compiler.target.systolic.dense.loaded_sums",
    "merlin.compiler.target.systolic.dense.source",
    "merlin.compiler.target.common.loops.configuration",
    "merlin.compiler.target.common.storage.spills",
    "merlin.compiler.target.systolic.elementwise.fusion",
    "merlin.compiler.target.common.library_sources",
    "merlin.compiler.schedule.commands.counted_loops",
    "merlin.compiler.target.systolic.elementwise.pointwise_source",
    "merlin.compiler.target.common.pipeline.program_limits",
    "merlin.compiler.target.systolic.elementwise.row_softmax_checks",
    "merlin.compiler.target.common.pipeline.stages",
    "merlin.compiler.target.systolic.dense.staged",
    "merlin.compiler.target.common.pipeline.selected_contracts",
    "merlin.compiler.target.common.storage.temporaries",
    "merlin.compiler.target.systolic.convolution.windows",
    "merlin.compiler.schedule.commands.ir",
    "merlin.compiler.schedule.commands.parse",
    "merlin.compiler.semantic.allocation_types",
    "merlin.compiler.hardware.isa.dialect_generation",
    "merlin.compiler.hardware.isa.spec",
    "merlin.compiler.dialects.dense_schedule",
    "merlin.compiler.target.systolic.planning",
    "merlin.compiler.ir.pipeline_state",
    "merlin.compiler.target.systolic.spatial.producer",
    "merlin.compiler.target.systolic.spatial.readouts",
    "merlin.compiler.lower.host.writers",
    "merlin.compiler.lower.host.borrowed_effects",
    "merlin.compiler.target.systolic.dense.plans",
    "merlin.compiler.dialects.schedule",
    "merlin.compiler.target.systolic.panels.pipeline",
    "merlin.compiler.target.systolic.panels.construction",
    "merlin.compiler.target.systolic.panels.retained",
    "merlin.compiler.target.common.loops.scf_commands",
    "merlin.compiler.target.systolic.panels.readouts",
    "merlin.compiler.target.systolic.panels.load_coalescing",
    "merlin.compiler.target.systolic.panels.tile_loads",
    "merlin.compiler.target.systolic.panels.segmented_pipeline",
    "merlin.compiler.target.systolic.panels.array_retention",
    "merlin.compiler.target.systolic.spatial.rolling_window",
    "merlin.compiler.lower.host.builder",
    "merlin.compiler.target.systolic.shared_operands.projections",
    "merlin.compiler.target.systolic.panels.ready_readout",
    "merlin.compiler.target.systolic.panels.ready_schedule",
    "merlin.compiler.target.common.loops.completion_events",
    "merlin.compiler.schedule.commands.loops",
    "merlin.compiler.target.systolic.convolution.exploration",
    "merlin.compiler.target.systolic.convolution.choices",
    "merlin.compiler.target.systolic.shared_operands.shared_rhs",
    "merlin.compiler.global_opt.transforms.exploration.branch_policy",
    "merlin.compiler.global_opt.transforms.exploration.pass_orders",
    "merlin.compiler.target.systolic.panels.epochs",
    "merlin.compiler.target.systolic.convolution.dense_views",
    "merlin.compiler.target.systolic.dense.batched",
    "merlin.compiler.target.systolic.convolution.output_groups",
    "merlin.compiler.target.systolic.panels.loaded_sums",
    "merlin.compiler.target.systolic.spatial.rolling_lookahead",
    "merlin.compiler.target.systolic.convolution.input_rows",
    "merlin.compiler.target.systolic.shared_operands.shared_lhs",
    "merlin.compiler.target.common.pipeline.contracts",
)
_NAMESPACE = b'"""Shared scheduling export. Import the selected leaf modules directly."""\n'


def public_modules():
    """The library's public API modules."""
    return PUBLIC_MODULES


def _namespaces(modules):
    """Isolate every package, including parents outside the explicit leaf roster."""
    for module in modules:
        while "." in module:
            module = module.rpartition(".")[0]
            yield module


def _license_root(source_root):
    """Resolve the actual checkout or installed distribution's license resources."""
    project = source_root.parent
    if source_root.name == "src" and (project / "pyproject.toml").is_file():
        return project
    selected = distribution("merlin")
    directories = {}
    for member in selected.files or ():
        if member.name in {"LICENSE", "NOTICE"} and "licenses" in member.parts:
            path = Path(selected.locate_file(member))
            if path.is_file() and not any(item.is_symlink() for item in (path, *path.parents)):
                directories.setdefault(path.parent, set()).add(path.name)
    matches = [path for path, names in directories.items() if names == {"LICENSE", "NOTICE"}]
    if len(matches) != 1:
        raise ValueError("installed shared export requires unambiguous LICENSE and NOTICE resources")
    return matches[0]


def export_shared_scheduling(
    directory: Path,
    *,
    license_directory: Path | None = None,
) -> dict:
    """Write one declared source set, without granting candidate import access.

    The host must review the members and separately select its existing
    CompilerLibraryContract. No target, provider, grader, reference output or
    calibration record is discovered or included. Namespace glue is the only
    source replacement; every algorithm/checker file is copied byte for byte.

    Import closure and candidate grants still need independent host review.
    """
    modules = library_modules()
    missing = set(PUBLIC_MODULES) - set(modules)
    if missing:
        raise ValueError(f"public modules missing from the reviewed library: {sorted(missing)}")
    namespaces = set(_namespaces(modules))
    directory = Path(directory).absolute()
    if any(p.is_symlink() for p in (directory, *directory.parents)):
        raise ValueError("shared compiler export requires an unlinked output directory")
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("shared compiler export requires an empty output directory")
    exporter = Path(__file__).read_bytes()
    source_root = python_source_dir().resolve()
    sources = shared_library_sources()
    if license_directory is None:
        license_directory = _license_root(source_root)
    resources = {name: (Path(license_directory) / name).read_bytes() for name in ("LICENSE", "NOTICE")}
    members, namespace_changes = [], {}
    for module in modules:
        stem = source_root.joinpath(*module.split("."))
        source = stem.with_suffix(".py")
        if not source.is_file():
            source = stem / "__init__.py"
        payload = source.read_bytes()
        if hashlib.sha256(payload).hexdigest() != sources[module]:
            raise ValueError("shared compiler sources changed during export; regenerate in a fresh directory")
        if source.name == "__init__.py":
            namespace_changes[module] = sources[module]
            payload = _NAMESPACE
        relative = source.relative_to(source_root)
        destination = directory / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        members.append({"module": module, "path": relative.as_posix(), "sha256": hashlib.sha256(payload).hexdigest()})
    for name in sorted(namespaces - set(modules)):
        relative = Path(*name.split(".")) / "__init__.py"
        (directory / relative).write_bytes(_NAMESPACE)
        members.append({"module": name, "path": relative.as_posix(), "sha256": hashlib.sha256(_NAMESPACE).hexdigest()})
    for name, payload in resources.items():
        (directory / name).write_bytes(payload)
        members.append({"module": None, "path": name, "sha256": hashlib.sha256(payload).hexdigest()})
    manifest = {
        "schema": SCHEMA,
        "public_modules": list(PUBLIC_MODULES),
        "members": members,
        "replaced_namespace_source_sha256": namespace_changes,
        "external_package_versions": {name: package_version(name) for name in ("xdsl", "numpy", "PyYAML", "z3-solver")},
        "dependency_qualification": "versions_only; external implementations and optional native resources unqualified",
        "admission": "requires_separate_host_review_and_explicit_compiler_library_contract",
        "review_resources": ["shared-library.json"],
    }
    from merlin.compiler.dialects.schedule import get_dialect

    dialect = get_dialect()
    manifest["scheduling_capabilities"] = {
        "dialect": dialect.name,
        "operations": sorted(op.name for op in dialect.operations),
        "attributes": sorted(attr.name for attr in dialect.attributes),
    }
    if (
        sources != shared_library_sources()
        or exporter != Path(__file__).read_bytes()
    ):
        raise ValueError("shared compiler sources changed during export; regenerate in a fresh directory")
    if any((Path(license_directory) / name).read_bytes() != payload for name, payload in resources.items()):
        raise ValueError("shared compiler resources changed during export; regenerate in a fresh directory")
    manifest["library_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    (directory / "shared-library.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def export_dense_planner(directory: Path, *, include_block_schedule: bool = False) -> dict:
    """Write exact public sources and return identities for the complete release."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ("dense_planning", "dense_ir"):
        source = module_source_path(
            {
                "dense_planning": "merlin.compiler.target.systolic.planning",
                "dense_ir": "merlin.compiler.dialects.dense_schedule",
            }[name]
        ).read_bytes()
        destination = directory / ("common_" + name + ".py")
        destination.write_bytes(source)
        files[destination.name] = hashlib.sha256(source).hexdigest()
    if include_block_schedule:
        source = block_schedule_source()
        destination = directory / "common_block_schedule.py"
        destination.write_bytes(source)
        files[destination.name] = hashlib.sha256(source).hexdigest()
    return {
        "schema": "merlin.dense_planner",
        "files_sha256": files,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-block-schedule", action="store_true")
    parser.add_argument(
        "--shared-library", action="store_true", help="export all shared scheduling families for host review"
    )
    parser.add_argument(
        "--license-directory", type=Path, help="selected LICENSE and NOTICE directory for installed sources"
    )
    args = parser.parse_args(argv)
    if args.shared_library and args.include_block_schedule:
        parser.error("--shared-library and --include-block-schedule select different export formats")
    if args.license_directory is not None and not args.shared_library:
        parser.error("--license-directory requires --shared-library")
    if args.shared_library:
        identity = export_shared_scheduling(
            args.output_dir,
            license_directory=args.license_directory,
        )
    else:
        identity = export_dense_planner(args.output_dir, include_block_schedule=args.include_block_schedule)
    print(json.dumps(identity, sort_keys=True))


# ---- standalone --------------------------------------------------------------------------------
# Assemble a stdlib-only scheduling artifact from the actual editable owners.
#
# Generated packages may vendor this derived module without depending on Merlin.
# The artifact contains the original definitions, with only internal imports and
# owner docstrings removed. Source hashes identify every contributing owner;
# the generated file is not a second editable implementation.

OWNERS = (
    "merlin.compiler.schedule.nests.model",
    "merlin.compiler.schedule.nests.construction",
    "merlin.compiler.schedule.nests.execution",
)


def block_schedule_source() -> bytes:
    """Return one closed, inspectable module with no Merlin runtime imports."""
    pieces = [
        '"""Generated shared block schedule; edit the recorded source owners."""\n',
        "from __future__ import annotations\n",
        "from dataclasses import dataclass, field, replace\n",
        "from typing import Any\n",
    ]
    for owner in OWNERS:
        source = module_source_path(owner).read_bytes()
        text = source.decode("utf-8")
        lines = text.splitlines(keepends=True)
        pieces.append(f"\n# Owner: {owner}; sha256={hashlib.sha256(source).hexdigest()}\n")
        for node in ast.parse(text).body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue
            first = min([node.lineno, *(item.lineno for item in getattr(node, "decorator_list", ()))])
            pieces.append("\n" + "".join(lines[first - 1 : node.end_lineno]) + "\n")
    return "".join(pieces).encode("utf-8")


if __name__ == "__main__":
    main()
