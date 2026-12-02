"""Print the session-hoisting frontier (ids, types, bytes) exactly as native-compile prepares it."""

import json
import sys
from math import prod

from merlin.semantic_compiler.codegen import codegen_options, options_from_args
from merlin.semantic_compiler.target_binding import load_native_target_binding
from merlin.targetgen.cli import build_parser
from merlin.targetgen.native_application import _source

args = build_parser().parse_args(["native-compile", *sys.argv[1:]])
binding = load_native_target_binding(args.support)
WIDTH = {"f32": 4, "bf16": 2, "i8": 1, "i32": 4, "i64": 8, "i1": 1}
with codegen_options(options_from_args(args)):
    staged, source, adapter, state, folding, params = _source(args, binding, binding.profile().target_identity)
record = folding
while record.get("schema") != "merlin.source_preparation.v10":
    record = record["prepared"]
nodes = {n.id: n for n in source.nodes}
rows = [
    {
        "id": k,
        "dtype": nodes[k].type.dtype,
        "shape": list(nodes[k].type.shape),
        "bytes": prod(nodes[k].type.shape) * WIDTH[nodes[k].type.dtype],
    }
    for k in record["session"]["frontier"]
]
print(json.dumps({"frontier": rows, "total_bytes": sum(r["bytes"] for r in rows)}, indent=1))
