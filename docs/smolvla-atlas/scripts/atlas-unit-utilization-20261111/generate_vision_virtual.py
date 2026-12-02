"""Regenerate compiler-owned full-vision virtual IR (route from atlas_mlir_native policy / ATLAS_QLOOP_REUSE)."""

import json
import os
import runpy
from pathlib import Path

from atlas_mlir_native.already_quantized import prepare_source
from atlas_mlir_native.quantized_loop import execution_layout, virtual_source

from merlin.compile.semantic_regions import outline_semantic_regions
from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options

root = Path(__file__).resolve().parents[1]
ns = runpy.run_path(str(root / ".tmp/vision_full_native_probe.py"))
outlined = outline_semantic_regions(ns["request"], entry="vision_qproj_full", plan=ns["plan"])
for key, region in outlined.regions:
    selected = next(item for item in ns["plan"].selected if item.id == key)
    if dict(selected.metadata)["kind"] == "already_quantized":
        plan = prepare_source(region)
        with codegen_options(CodegenOptions(program_size_limit_bytes=65536, io_memory_bytes=1 << 26)):
            layout = execution_layout(plan)
            source = virtual_source(plan, layout)
        target = Path(os.environ["VISION_VIRTUAL_OUT"])
        target.write_text(source)
        target.with_suffix(".layout.json").write_text(json.dumps(layout, indent=1))
        print(target, len(source), layout["operand_reuse"], layout.get("operand_reuse_rows"))
        break
