"""Check frozen capsule inputs before either source replay or machine execution."""

from pathlib import Path

from merlin.common.digest import sha256_file


def validate_sample(root: Path, case: dict, sample: dict | None = None) -> Path:
    """Validate the indexed program and the selected input set, including nested row samples."""
    path = case["directory"]
    if sample is None:
        sample = case
    else:
        path += "/" + sample["directory"]
    relative = Path(path)
    folder = root / relative
    if (
        not relative.parts
        or str(relative) != path
        or relative.is_absolute()
        or ".." in relative.parts
        or not folder.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError(f"invalid indexed capsule path: {path}")
    hashes = {"program.mlir": case["program_sha256"]}
    if case["origin"]["kind"] == "declared_float_matmul":
        hashes["test.json"] = case["origin"]["test_sha256"]
    if "export_sha256" in sample:
        hashes["program.pt2"] = sample["export_sha256"]
    if "tensors_sha256" in sample:
        hashes["tensors.npz"] = sample["tensors_sha256"]
    for file, digest in hashes.items():
        source = folder / file
        if source.is_symlink() or sha256_file(source) != digest:
            raise ValueError(f"{path}/{file}: capsule differs from the frozen index")
    return folder


def summarize_cases(manifest: Path, design, cases: dict, excluded: dict) -> dict:
    """Keep verified logical results separate from any padded device work."""
    return {
        "cases": cases,
        "checked_words": sum(case["checked_words"] for case in cases.values()),
        "suite_sha256": sha256_file(manifest),
        "design_sha256": design.sha256,
        "excluded": excluded,
    }
