"""Prepare captured contraction panels and save checked PyTorch tile programs."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from merlin.api import load_bundle
from merlin.compiler.frontend import Bundle
from merlin.contracts.dialects.virtual import VirtualTileSignature
from merlin.testgen.workload.contraction_operands import source_operands
from merlin.testgen.workload.pytorch_corpus import package_cases
from merlin.verification.numerical import FloatPolicy, compare


@dataclass(frozen=True)
class ContractionTile:
    lhs: np.ndarray
    rhs: np.ndarray
    rows: tuple[int, int]
    columns: tuple[int, int]
    reduction: tuple[int, int]

    @property
    def intervals(self):
        """Half-open source intervals in M, N, K order."""
        return [list(interval) for interval in (self.rows, self.columns, self.reduction)]

    def compare_float(self, result, *, policy=FloatPolicy()):
        """Measure the quantized result against the same FP32 source panel."""
        if self.lhs.dtype != np.float32:
            raise ValueError("float comparison requires an FP32 source")
        return compare(result, self.lhs @ self.rhs, policy)


@dataclass(frozen=True)
class CapturedContraction:
    lhs: np.ndarray
    rhs: np.ndarray
    source: dict

    def panels(
        self, signature: VirtualTileSignature, *, rows=(0,), column=0, reduction=0, full_depth=False,
    ) -> tuple[ContractionTile, ...]:
        """Select output tiles sharing RHS, with one K window or the entire logical K."""
        m, n, physical_k = signature.mnk
        if min(m, n, physical_k) < 1:
            raise ValueError("tile dimensions must be positive")
        if full_depth and reduction:
            raise ValueError("a complete reduction starts at K=0")
        k = self.lhs.shape[1] if full_depth else physical_k
        intervals = []
        for row in rows:
            if (not 0 <= row <= self.lhs.shape[0] - m or not 0 <= column <= self.rhs.shape[1] - n
                    or not 0 <= reduction <= self.lhs.shape[1] - k):
                raise ValueError(f"the source contraction lacks a complete {m}×{n}×{k} panel at "
                                 f"M={row}, N={column}, K={reduction}")
            intervals.append((row, row + m))
        if not intervals:
            raise ValueError("select at least one contraction panel")
        columns, depth = (column, column + n), (reduction, reduction + k)
        rhs = np.ascontiguousarray(self.rhs[slice(*depth), slice(*columns)])
        return tuple(ContractionTile(
            np.ascontiguousarray(self.lhs[slice(*interval), slice(*depth)]),
            rhs, interval, columns, depth,
        ) for interval in intervals)


def captured_contraction(bundle: Bundle | str | Path, program, **selector):
    """Load and check a capture before selecting its logical contraction operands."""
    admitted = bundle if isinstance(bundle, Bundle) else load_bundle(bundle)
    return CapturedContraction(*source_operands(admitted, program, **selector))


def check_exported_product(path, identity, inputs, operands, expected):
    """Check both packed arguments at the actual tile call in a saved TorchAO graph."""
    import torch
    from merlin.common.digest import sha256_file

    class CheckTile(torch.fx.Interpreter):
        calls = 0

        def call_function(self, target, args, kwargs):
            if target == torch.ops.merlin_contract.tile.default:
                if args[2:] != identity or kwargs:
                    raise ValueError("exported product uses a different tile contract")
                for actual, reference in zip(args[:2], operands, strict=True):
                    if actual.dtype != reference.dtype or not torch.equal(actual, reference):
                        raise ValueError("exported product changed the packed operands")
                self.calls += 1
            return super().call_function(target, args, kwargs)

    check = CheckTile(torch.export.load(path).module())
    actual = check.run(*inputs)
    if check.calls != 1:
        raise ValueError("expected one exported tile call")
    if actual.dtype != torch.bfloat16 or not np.array_equal(actual.view(torch.uint16).numpy(), expected):
        raise ValueError("exported product differs from the BF16 reference")
    return {"program_sha256": sha256_file(path), "operand_bytes": sum(arg.nbytes for arg in operands)}


def export_tile_case(name, folder, identity, inputs, goldens, *, calls, depth=1):
    """Export explicit tile calls using ordinal pairs into the physical input tuple.

    Shared RHS uses calls such as ((0, 2), (1, 2)); a single tile uses ((0, 1),).
    For a full reduction each index starts a run of depth consecutive K windows.
    The caller supplies independent CPU goldens and registers the reference before export.
    """
    import torch
    from m2m.contract_tile import tile

    calls = tuple(calls)
    if (depth < 1 or not calls or len(calls) != len(goldens)
            or any(len(pair) != 2 or any(not 0 <= i <= len(inputs) - depth for i in pair) for pair in calls)):
        raise ValueError("tile calls must identify two physical inputs and one golden per result")

    class TileProgram(torch.nn.Module):
        def forward(self, *operands):
            def product(left, right):
                result = tile(operands[left], operands[right], *identity)
                for i in range(1, depth):
                    result = tile(operands[left + i], operands[right + i], *identity, result)
                return result

            outputs = tuple(product(left, right) for left, right in calls)
            return outputs[0] if len(outputs) == 1 else outputs

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.export.save(torch.export.export(TileProgram().eval(), inputs), folder / "program.pt2")
    return name, folder, inputs, goldens


def shared_rhs_inputs(encoded):
    """Bind several encoded pairs to one RHS, after checking their physical bytes."""
    import torch

    pairs = tuple(encoded)
    if not pairs:
        raise ValueError("at least one encoded panel is required")
    rhs = pairs[0][1]
    for _, weight in pairs[1:]:
        if (weight.dtype != rhs.dtype or weight.shape != rhs.shape
                or not torch.equal(weight.contiguous().view(torch.uint8), rhs.contiguous().view(torch.uint8))):
            raise ValueError("the encoder changed the shared weight across activation panels")
    return (*(lhs for lhs, _ in pairs), rhs)


def capture_contraction_case(design, destination, program, folder, identity, panels, *,
                             encode, golden, recipe, reference, reference_source):
    """Return the lowering receipt, physical operand pairs, and independent goldens.

    The backend callback receives a logical panel and returns its two physical
    operands. The golden callback receives those physical operands. Panels
    with byte-identical RHS use one RHS argument in the exported graph.
    """
    pairs = tuple(encode(panel) for panel in panels)
    inputs = shared_rhs_inputs(pairs)
    goldens = [golden(*pair) for pair in pairs]
    calls = tuple((index, len(pairs)) for index in range(len(pairs)))
    case = export_tile_case(program, folder, identity, inputs, goldens, calls=calls)
    record = package_cases(design, destination, [case], tile_recipe=recipe, cpu_reference=reference,
                           reference_source=reference_source)
    return record, pairs, goldens
