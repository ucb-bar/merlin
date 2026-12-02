import collections
import json
import sys

from merlin.semantic_compiler.codegen import codegen_options, options_from_args
from merlin.semantic_compiler.target_binding import load_native_target_binding
from merlin.targetgen.cli import build_parser
from merlin.targetgen.native_application import _source

args = build_parser().parse_args(["native-compile", *sys.argv[1:]])
binding = load_native_target_binding(args.support)
with codegen_options(options_from_args(args)):
    staged, source, adapter, state, folding, params = _source(args, binding, binding.profile().target_identity)
open(".tmp/dry-flow-source-request.json", "w").write(json.dumps(source.record()))
users = collections.defaultdict(list)
for n in source.nodes:
    for i in n.inputs:
        users[i].append(n)
for n in [source.node(k) for k in sys.argv[0:0] or ("op19r0", "op23r0")]:
    print("T", n.id, n.inputs, n.type.shape, [(u.id, u.op) for u in users[n.id]])
    src = source.node(n.inputs[0])
    print("   src", src.id, src.op, src.type.shape, [i for i in src.inputs])
    for u in users[n.id]:
        print("   user", u.id, u.op, [(v.id, v.op) for v in users[u.id]])
sel = None
