"""Generate virtual IR for a scalar-exponent MXU1 qlinear with a selected reuse route."""

import json
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.join(os.environ["T"], "atlas-mlir/test"))
from atlas_mlir_native.already_quantized import prepare_source
from atlas_mlir_native.quantized_loop import execution_layout, operand_reuse, virtual_source
from test_already_quantized import source_request

from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
from merlin.semantic_compiler.model import TensorType

m, n, k = (int(x) for x in sys.argv[1:4])
out = sys.argv[4]
source = source_request(m=m, n=n, k=k, batch=())
source = replace(
    source,
    nodes=tuple(
        replace(node, type=TensorType((), "i32", "raw-bit-pattern")) if node.id == "sw" else node
        for node in source.nodes
    ),
)
plan = prepare_source(source)
with codegen_options(CodegenOptions(program_size_limit_bytes=65536, io_memory_bytes=1 << 26)):
    layout = execution_layout(plan)
    text = virtual_source(plan, layout)
open(out, "w").write(text)
json.dump(layout, open(out.replace(".mlir", "-layout.json"), "w"), indent=1)
print(operand_reuse(plan), len(text.splitlines()), "lines")
