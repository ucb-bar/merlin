"""Logical inputs and replay for backend-owned matrix quantization captures.

The reduction-tail geometry comes from TAIL_ISOLATION_SHAPES in
merlin-full-model e7df771e8, src/merlin/targetgen/corpus_synth.py.
Copyright 2025-2026 UC Berkeley Architecture Research (UCB-BAR), Apache-2.0.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from merlin.common.digest import sha256_file
from merlin.oot.repository.quantization import QuantizationProvider

_FROZEN_FILES = ("parent-inputs.npz", "recipe.json", "tensors.npz")


def read_section_inputs(path: Path, design):
    """Read logical A[M,K] and B[K,N] from an NPZ or a generated matrix case."""

    if path.suffix != ".json":
        with np.load(path, allow_pickle=False) as inputs:
            if not {"lhs", "rhs"} <= set(inputs.files):
                raise ValueError("section inputs must contain lhs and rhs")
            return inputs["lhs"], inputs["rhs"]

    record = json.loads(path.read_text())
    if (
        not isinstance(record, dict)
        or record.get("schema") != "merlin.design_test"
        or record.get("design_sha256") != design.sha256
    ):
        raise ValueError("expected a generated matrix test from the selected design")
    case = record.get("case")
    if case not in design.application["matmuls"]:
        raise ValueError(
            "generated matrix inputs must name a declared case with its original dimensions and seed"
        )
    inputs = record.get("inputs")
    if not isinstance(inputs, dict) or not {"lhs", "rhs"} <= inputs.keys():
        raise ValueError("generated matrix inputs must contain lhs and rhs")
    operands = []
    for key, shape in (
        ("lhs", (case["m"], case["k"])),
        ("rhs", (case["k"], case["n"])),
    ):
        value = np.asarray(inputs[key])
        if value.shape != shape or value.dtype.kind not in "fiu":
            raise ValueError(f"{key} must be a numerical matrix with shape {shape}")
        with np.errstate(over="ignore", invalid="ignore"):
            array = value.astype(np.float32)
            exact = np.isfinite(array).all() and np.array_equal(
                value, array.astype(value.dtype)
            )
        if not exact:
            raise ValueError(
                f"{key} must be exactly representable as finite float32 section operands"
            )
        operands.append(array)
    return tuple(operands)


def _isolated_k_extents(accumulation, tile, logical_mnk):
    """Select the aligned sibling and one ragged reduction from an aligned parent."""
    rows, columns, depth = logical_mnk
    m, n, k = tile
    if (
        accumulation.get("instruction_k") != k
        or accumulation.get("tail") != "positive_zero"
    ):
        return ()
    if (
        k <= 1
        or rows < m
        or columns < n
        or depth < 2 * k
        or rows % m
        or columns % n
        or depth % k
    ):
        return ()
    return (("aligned", k), ("k_tail", 2 * k - 1))


def capture_provider_sections(
    design, provider_root: Path, mapping: str, inputs: Path, directory: Path
):
    """Capture the supplied operands and applicable reduction-boundary cases with the selected OOT."""
    provider = QuantizationProvider(provider_root, design)
    if mapping not in design.software["mappings"]:
        raise ValueError(f"unknown section mapping {mapping!r}")
    lhs, rhs = read_section_inputs(inputs, design)
    if lhs.ndim != 2 or rhs.ndim != 2 or lhs.shape[1] != rhs.shape[0]:
        raise ValueError(
            "section inputs must be compatible logical matrices A[M,K] and B[K,N]"
        )
    tile = design.software["mappings"][mapping]["tile"]
    m, n, k = tile
    samples = [("source", lhs, rhs)]
    policy = design.reduction_policy(mapping).get("accumulation", {})
    for name, extent in _isolated_k_extents(
        policy, tile, (lhs.shape[0], rhs.shape[1], lhs.shape[1])
    ):
        samples.append((name, lhs[:m, :extent].copy(), rhs[:extent, :n].copy()))
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    cases = []
    with TemporaryDirectory(dir=directory.parent) as scratch:
        parents = Path(scratch) / "parent-inputs.npz"
        group = Path(scratch) / "cases"
        for name, a, b in samples:
            full = a.shape != (m, k) or b.shape != (k, n)
            origin = _freeze_section(
                provider, mapping, a, b, group / name, parents, full
            )
            origin.update(sample=name, logical_mnk=[a.shape[0], b.shape[1], a.shape[1]])
            cases.append((directory / name, origin))
        group.rename(directory)
    return cases


def _freeze_section(provider, mapping, lhs, rhs, directory, parents, full):
    # Capture can slice or mutate the parents after using them for calibration.
    np.savez(parents, lhs=lhs, rhs=rhs)
    provider.capture(mapping, lhs, rhs, directory, full_reduction=full)
    if not all(
        (directory / name).is_file() for name in ("program.mlir", "tensors.npz")
    ):
        raise ValueError(
            "a replayable provider section must publish program.mlir and tensors.npz"
        )
    if (directory / parents.name).exists() or (directory / parents.name).is_symlink():
        raise ValueError(
            f"provider section already contains the reserved file {parents.name}"
        )
    parents.rename(directory / parents.name)
    return {
        "kind": "oot_quantization_section",
        "mapping": mapping,
        "full_reduction": full,
        "capture_sha256": sha256_file(
            provider.root / "global-opt/quantization/capture.py"
        ),
        "files": {name: sha256_file(directory / name) for name in _FROZEN_FILES},
    }


def replay_provider_section(
    design, provider_root: Path, directory: Path, origin: dict, destination: Path
):
    """Repeat the admitted capture and compare its IR, policy and every recorded tensor bit."""
    if (
        sha256_file(provider_root / "global-opt/quantization/capture.py")
        != origin["capture_sha256"]
    ):
        raise ValueError(
            "quantization capture provider differs from the recorded provider"
        )
    for name in _FROZEN_FILES:
        if sha256_file(directory / name) != origin["files"].get(name):
            raise ValueError(f"frozen quantization section differs at {name}")
    provider = QuantizationProvider(provider_root, design)
    lhs, rhs = read_section_inputs(directory / "parent-inputs.npz", design)
    provider.capture(
        origin["mapping"],
        lhs,
        rhs,
        destination,
        full_reduction=origin["full_reduction"],
    )
    if (destination / "program.mlir").read_bytes() != (
        directory / "program.mlir"
    ).read_bytes():
        raise ValueError("replayed section changed its frontend program")
    if json.loads((destination / "recipe.json").read_text()) != json.loads(
        (directory / "recipe.json").read_text()
    ):
        raise ValueError("replayed section changed its numerical recipe")
    with (
        np.load(directory / "tensors.npz", allow_pickle=False) as saved,
        np.load(destination / "tensors.npz", allow_pickle=False) as actual,
    ):
        if not saved.files or set(actual.files) != set(saved.files):
            raise ValueError("replayed section differs in its recorded tensors")
        for name in saved.files:
            left, right = saved[name], actual[name]
            if (
                left.shape != right.shape
                or left.dtype != right.dtype
                or left.tobytes() != right.tobytes()
            ):
                raise ValueError(
                    f"replayed section tensor {name} differs from the frozen capture"
                )
