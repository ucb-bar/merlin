"""Prepare pinned source checkouts and assemble instruction words for CCA."""

from __future__ import annotations

import argparse
import json
import runpy
import subprocess
import tarfile
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path

try:
    from builtins import ExceptionGroup
except ImportError:  # Python 3.10
    _ASSEMBLY_ERRORS = (ValueError, KeyError)
else:
    _ASSEMBLY_ERRORS = (ValueError, KeyError, ExceptionGroup)


def unpack_revision(checkout: Path, revision: str, destination: Path, *files: str) -> None:
    """Export selected paths from a commit without changing the checkout."""
    archive = subprocess.check_output(["git", "-C", checkout, "archive", revision, "--", *files])
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=BytesIO(archive)) as source:
        source.extractall(destination, filter="data")


def prepare_header_roots(
    destination: Path,
    *,
    include: Path,
    checkouts: Mapping[str, tuple[Path, str]],
    source: tuple[Path, str],
) -> tuple[Path, dict[Path, str]]:
    """Link verified source and dependency trees for a host kernel build."""
    pins: dict[Path, str] = {}
    for checkout, revision in (source, *checkouts.values()):
        checkout = Path(checkout).resolve(strict=True)
        current = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
        if current != revision:
            raise ValueError(f"Use {checkout} at {revision}, got {current}")
        changes = subprocess.check_output(
            ["git", "--no-optional-locks", "-C", checkout, "status", "--porcelain", "--ignore-submodules=dirty"],
            text=True,
        )
        if changes:
            raise ValueError(f"Build dependency contains changes: {checkout}\n{changes.rstrip()}")
        pins[checkout] = revision
    include = include.resolve(strict=True)
    if not include.is_dir():
        raise ValueError(f"Expected a header directory: {include}")
    if any(not name or name in (".", "..", "include") or Path(name).name != name for name in checkouts):
        raise ValueError("Header dependencies need distinct local names")
    destination.mkdir(parents=True)
    (destination / "include").symlink_to(include, target_is_directory=True)
    for name, (checkout, _) in checkouts.items():
        (destination / name).symlink_to(Path(checkout).resolve(), target_is_directory=True)
    return destination, pins


def assemble_directory(assembler: Path, assembly: Path, output: Path) -> dict[str, str]:
    """Execute a trusted assembler's Python entry point and record per-file failures."""
    programs = sorted(assembly.glob("*.S"))
    if not programs:
        raise ValueError(f"No assembly files in {assembly}")
    encode = runpy.run_path(str(assembler))["assemble"]
    output.mkdir(parents=True)
    failures = {}
    for source in programs:
        try:
            words = tuple(encode(source.read_text()))
            if not words:
                raise ValueError("no instruction words")
            text = "".join(f"{word & 0xffffffff:08x}\n" for word in words)
        except _ASSEMBLY_ERRORS as error:
            failures[source.name] = str(error)
        else:
            (output / source.with_suffix(".hex").name).write_text(text)
    (output / "assembly-errors.json").write_text(json.dumps(failures, indent=2) + "\n")
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assembler", type=Path)
    parser.add_argument("assembly", type=Path)
    parser.add_argument("output", type=Path)
    assemble_directory(**vars(parser.parse_args()))
