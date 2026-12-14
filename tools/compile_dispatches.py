"""Compile an all-Atlas MXU0 selection to an ordered list of raw images.

A raw-image consumer must run every entry in launches.json in order and preserve
DRAM between launches. The legacy single-image ABI stays on tools/compile.py.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import _repo
_repo.install()
from xdsl.dialects.builtin import IntegerAttr, ModuleOp, i64
from atlas_mlir.conversion import input_to_tile, tile_to_isa
from atlas_mlir.conversion.tile_to_isa import region
from atlas_mlir.dialect.tile import tile


def selected_roots(selection, candidates):
    matrices = candidates.get("conditional_matrices", [])
    owners = {}
    for index, entry in enumerate(selection["regions"]):
        reg = entry["region"]
        if entry["unit"] != "atlas" or reg["mapping"] != "mxu0_matmul":
            raise ValueError("only selected MXU0 product and vector regions are supported")
        if set(reg["parameters"]) - {"stages", "block", "batch_products"}:
            raise ValueError("unsupported regional lowering parameter")
        grouped = "product_group" in reg
        rows = reg["product_group"] if grouped else [reg["matrix"]]
        stages = reg["parameters"]["stages"]
        if reg["parameters"].get("block") not in (None, [1, 1]):
            raise ValueError("only one-output-tile blocking is implemented")
        if grouped and (reg["parameters"].get("batch_products") != len(rows) or stages != ["product"]):
            raise ValueError("expected a batch of independent products")
        roots = []
        for row in rows:
            matrix = next((m for m in matrices if all(row.get(k) == v for k, v in m.items())), None)
            if matrix is None:
                raise ValueError("selected matrix differs from the discovered source candidate")
            chain = ["product", *filter(None, matrix.get("epilogue", "").split("_"))]
            if not stages or not any(chain[i:i+len(stages)] == stages for i in range(len(chain))):
                raise ValueError("selected stages are not contiguous in source order")
            for stage in stages:
                root = matrix["source_steps"][-1] if stage == "product" else matrix[
                    "activation_op" if stage == "relu" else stage + "_op"]
                if root in owners:
                    raise ValueError("overlapping selected roots")
                owners[root] = index
                roots.append(root)
        if roots != reg["roots"]:
            raise ValueError("selection roots differ from source stages")
    return owners


class SelectedTiles(input_to_tile.Lowering):
    def __init__(self, source, abi, candidates, roots):
        super().__init__(source, abi, candidates)
        self.source_regions = {self.at(i): owner for i, owner in roots.items()}
        self.owners = {}

    def core(self, value, batch, row, col):
        result = super().core(value, batch, row, col)
        if value in self.source_regions:
            self.owners[result.owner] = self.source_regions[value]
        return result


def partition(tiles, count, scratch_base, capacity):
    if scratch_base % 2048 or capacity < 0 or not 0 <= scratch_base <= scratch_base + capacity <= 2**32:
        raise ValueError("invalid scratch range")
    regions = [[] for _ in range(count)]
    copies = [{} for _ in regions]
    scratch = {}

    def new_copy(op, args):
        return type(op).create(operands=args, result_types=[v.type for v in op.results],
                               attributes=dict(op.attributes))

    def value_at(value, index):
        local = copies[index]
        if value not in local:
            if isinstance(value.owner, tile.Load):
                load = new_copy(value.owner, [])
            else:
                owner = tiles.owners[value.owner]
                if owner >= index:
                    raise ValueError("region order violates an SSA dependency")
                if value not in scratch:
                    address = scratch_base + len(scratch) * 2048
                    if address + 2048 > scratch_base + capacity or value.type != tile.BF16:
                        raise ValueError("insufficient scratch or unsupported intermediate type")
                    scratch[value] = IntegerAttr(address, i64)
                    store = tile.Store.create(operands=[copies[owner][value]],
                                              attributes={"address": scratch[value]})
                    regions[owner].append(store)
                load = tile.Load.create(result_types=[value.type], attributes={"address": scratch[value]})
            regions[index].append(load)
            local[value] = load.results[0]
        return local[value]

    for op in tiles.ops:
        if isinstance(op, (tile.Load, tile.Store)):
            address = op.address.value.data
            extent = tile_to_isa.TILE_BYTES[op.value.type]
            if capacity and max(address, scratch_base) < min(address + extent, scratch_base + capacity):
                raise ValueError("scratch overlaps tensor storage")
        if isinstance(op, tile.Load):
            continue
        if isinstance(op, tile.Store):
            index = tiles.owners[op.value.owner]
        else:
            if op not in tiles.owners:
                raise ValueError(f"missing selected source stage for {op.name}")
            index = tiles.owners[op]
        copy = new_copy(op, [value_at(v, index) for v in op.operands])
        regions[index].append(copy)
        copies[index].update(zip(op.results, copy.results, strict=True))
    if any(not ops for ops in regions):
        raise ValueError("selection contains an empty region")
    return [ModuleOp(ops) for ops in regions], len(scratch)*2048


def compile_selection(source, abi, candidates, selection, out, scratch_base, capacity, forward=True):
    digest = sha256(source.encode()).hexdigest()
    if selection["input_sha256"] != digest or candidates["input_sha256"] != digest:
        raise ValueError("prepared source digest mismatch")
    if abi["abi"] != tile_to_isa.ABI or not selection["regions"]:
        raise ValueError("expected tiled tensor ABI and at least one selected Atlas region")
    roots = selected_roots(selection, candidates)
    tiles = SelectedTiles(input_to_tile.entry_function(source), abi, candidates, roots)
    try:
        tiles.lower()
        modules, size = partition(tiles, len(selection["regions"]), scratch_base, capacity)
    finally:
        input_to_tile.body.cache_clear()
    launches = []
    out.mkdir()
    for i, module in enumerate(modules):
        module.verify()
        path = out / str(i)
        path.mkdir()
        (path / "tile.mlir").write_text(str(module))
        isa = region.lower(module, forward=forward)
        (path / "isa.mlir").write_text(isa)
        image = path / tile_to_isa.emit(isa, path)
        launches.append({"sites": selection["regions"][i]["sites"], "image": str(image.relative_to(out)),
                         "sha256": sha256(image.read_bytes()).hexdigest()})
    record = {"input_sha256": digest, "dispatch_trial_sha256": selection["trial_sha256"],
              "launches": launches, "scratch_address": scratch_base, "scratch_bytes": size}
    (out / "launches.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "abi", "candidates", "selection", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--scratch-base", required=True, type=lambda s: int(s,0))
    parser.add_argument("--scratch-bytes", required=True, type=lambda s: int(s,0))
    parser.add_argument("--materialize", action="store_true", help="keep VMEM writes within a region")
    args = parser.parse_args()
    compile_selection(args.source.read_text(), json.loads(args.abi.read_bytes()),
                      json.loads(args.candidates.read_bytes()), json.loads(args.selection.read_bytes()),
                      args.out, args.scratch_base, args.scratch_bytes, forward=not args.materialize)
