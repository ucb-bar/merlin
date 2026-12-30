"""Find equivalent FP32 source operators for the floating tile mappings."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir.affine import AffineMap

from merlin.common.digest import write_pretty_json
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.verification import reference
from merlin.verification.tile import exact_words


def _identity_source(value):
    """Look through shape-preserving parallel copies emitted for ATen expand."""
    owner = value.owner
    if not isinstance(owner, GenericOp) or len(owner.inputs) != 1 or len(owner.outputs) != 1:
        return value
    source = owner.inputs[0]
    if source.type != value.type or owner.outputs[0].type != value.type:
        return value
    rank = len(value.type.get_shape())
    identity = AffineMap.identity(rank)
    body = owner.body.block
    if ([entry.data for entry in owner.indexing_maps] == [identity, identity]
            and [iterator.data.value for iterator in owner.iterator_types] == ["parallel"] * rank
            and len(list(body.ops)) == 1 and body.last_op.name == "linalg.yield"
            and tuple(body.last_op.operands) == (body.args[0],)):
        return source
    return value


def _probe(op, shape, batched, folder):
    import torch
    from m2m.api import convert

    class MatrixProduct(torch.nn.Module):
        def __init__(self, operator):
            super().__init__()
            self.operator = operator

        def forward(self, lhs, rhs):
            return self.operator(lhs, rhs)

    m, k, n = shape
    batch = (2,) if batched else ()
    rng = np.random.default_rng(42)
    operands = [rng.integers(-9, 10, size=(*batch, *dims), dtype=np.int64)
                for dims in ((m, k), (k, n))]
    # Integer products and every partial sum are exactly representable in binary32.
    expected = (operands[0] @ operands[1]).astype(np.float32)
    args = tuple(torch.from_numpy(operand.astype(np.float32)) for operand in operands)
    model = MatrixProduct(op)
    stage = "cpu"
    try:
        with torch.no_grad():
            actual = model(*args).numpy()
        if not exact_words(actual, expected):
            return {"status": "different_numerics"}, None
        stage = "frontend"
        exported = torch.export.export(model, args)
        compiled = convert(exported, args)
        compiled.module.verify()
        if compiled.opaque_calls:
            return {"status": "opaque", "calls": sorted(compiled.opaque_calls)}, None
        recognize = ir.fp32_batched_matmul if batched else ir.fp32_matmul
        function = ir.entry_function(compiled.module)
        matches = [(i, inst) for i, inst in enumerate(function.body.block.ops) if recognize(inst)]
        if len(matches) != 1:
            return {"status": "no_canonical_product"}, None
        index, inst = matches[0]
        block = function.body.block
        if (tuple(map(_identity_source, inst.inputs)) != tuple(block.args)
                or tuple(block.last_op.operands) != tuple(inst.results)
                or any(getattr(step.properties.get("fastmath"), "data", ()) for step in inst.body.block.ops)):
            return {"status": "noncanonical_product_boundary"}, None
        site, = compiled.original_aten_sites
        if site["site"] not in {attr.data for attr in inst.attributes.get("prov.original_sites", ())}:
            return {"status": "missing_source_binding"}, None
        stage = "mlir_execution"
        result, = reference.evaluate(compiled.module, [arg.numpy() for arg in args])
        if not exact_words(result, expected):
            return {"status": "different_mlir_numerics"}, None
    except (AssertionError, RuntimeError, TypeError, ValueError, NotImplementedError) as error:
        return {"status": f"{stage}_refused", "error": type(error).__name__}, None

    folder.mkdir(parents=True)
    torch.export.save(exported, folder / "program.pt2")
    from merlin.testgen.workload.aten_source import write_declaration

    write_declaration(exported, folder / "program.py")
    (folder / "program.mlir").write_text(compiled.mlir_text)
    return {"status": "checked", "ssa_operation": index, "aten_site": site["site"]}, (args, [expected])


def float_registry_cases(design, destination):
    """Generate source-equivalent PyTorch cases without changing the precision contract."""
    import torch

    from merlin.testgen.support.registry import functional_schemas, matrix_calls

    destination = Path(destination)
    tiles = defaultdict(list)
    for name, signature in virtual_tile_signatures(design).items():
        if signature.element == "f8E4M3FN" or signature.lane_precision:
            m, n, k = signature.mnk
            tiles[m, k, n].append(name)
    if not tiles:
        raise ValueError(f"{design.name}: no ordered or packed floating tile mappings")
    inventory, schemas, _ = functional_schemas()
    tail = (3, 5, 7)  # unequal M, K and N rule out accidental alignment and broadcasts
    cases, rows, excluded = [], [], {}
    for batched, rank in ((False, "matrix"), (True, "batched")):
        candidates, excluded[rank] = matrix_calls(schemas, tail, batched, torch.float32, torch.float32)
        for op in candidates:
            for shape in (tail, *tiles):
                label = str(op).removeprefix("aten.").replace(".", "_")
                name = f"{rank}_{label}_{'x'.join(map(str, shape))}"
                folder = destination / "sources" / name
                result, tensors = _probe(op, shape, batched, folder)
                if tensors is not None:
                    cases.append((name, folder, *tensors))
                    result["program"] = name
                rows.append({
                    "overload": str(op), "rank": rank, "shape_mkn": shape,
                    "matching_tile_geometries": tiles.get(shape, []), **result,
                })
    report = {
        "schema": "merlin.tutorial.float_source_registry.v1",
        "design_sha256": design.sha256,
        "registry_overloads": len(inventory),
        "functional_schemas": len(schemas),
        "abstract_refusals": excluded,
        "cases": rows,
        "precision": "logical_fp32",
        "device_status": "requires_separate_precision_authorization",
    }
    write_pretty_json(destination / "registry.json", report)
    return cases


def main():
    import torch

    from merlin.testgen.workload.pytorch_corpus import package_cases

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    design = load_design(args.design)
    cases = float_registry_cases(design, args.out)
    receipt = package_cases(design, args.out, cases)
    if not all(row["final_check"] for row in receipt["programs"]):
        raise ValueError(f"{design.name}: failed FP32 source interface check")
    write_pretty_json(args.out / "package.json", receipt)


if __name__ == "__main__":
    main()
