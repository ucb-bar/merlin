"""Publish paired PyTorch and model2MLIR programs with their numerical fixtures."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def _convert(exported, args):
    try:
        from m2m import convert
    except ImportError as exc:
        raise ValueError(
            "capturing and reimporting PyTorch programs requires model2MLIR"
        ) from exc

    converted = convert(exported, args)
    converted.module.verify()
    if converted.opaque_calls or any(
        op.name == "func.call" for op in converted.module.walk()
    ):
        raise ValueError(
            f"expected a closed model2MLIR program, found calls: {converted.opaque_calls}"
        )
    return converted


@contextmanager
def capture_program(directory: Path, model, args, *, allow_empty=False):
    """Publish a capture only after the caller writes and checks its case-specific files.

    Yield the staging directory, torch export and verified IR module. The original
    floating tile API also accepts a pre-created empty directory.
    """
    import torch

    if directory.is_symlink() or (
        directory.exists()
        and (not allow_empty or not directory.is_dir() or any(directory.iterdir()))
    ):
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as scratch:
        folder = Path(scratch) / "case"
        folder.mkdir()
        exported = torch.export.export(model, args)
        converted = _convert(exported, args)
        torch.export.save(exported, folder / "program.pt2")
        (folder / "program.mlir").write_text(converted.mlir_text)
        yield folder, exported, converted.module
        folder.rename(directory)


def reimport_program(directory: Path, args):
    """Load a frozen export and reject any drift in the generated source SSA."""
    import torch

    exported = torch.export.load(directory / "program.pt2")
    converted = _convert(exported, args)
    if converted.mlir_text != (directory / "program.mlir").read_text():
        raise ValueError(
            f"{directory}: model2MLIR output differs from the frozen program"
        )
    return exported, converted.module
