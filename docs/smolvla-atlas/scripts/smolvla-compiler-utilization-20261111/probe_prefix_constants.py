import collections
import json
import sys

from merlin.semantic_compiler.constant_folding import fold_source_constants
from merlin.semantic_compiler.model import KernelRequest

s = KernelRequest.from_record(json.load(open(sys.argv[1])))
folded, receipt = fold_source_constants(s, eliminate_dead=True, include_tensor_ops=True, element_budget=1 << 22)
print("folds", len(receipt["folds"]), "deferred", receipt["deferred"][:10], "dead", len(receipt["dead_computations"]))
nodes = {n.id: n for n in folded.nodes}
constish = [n for n in folded.nodes if n.effect == "pure" and all(nodes[i].effect == "constant" for i in n.inputs)]
print("remaining all-constant pure nodes", collections.Counter(n.op for n in constish))
print("ops", collections.Counter(n.op for n in folded.nodes if n.effect == "pure").most_common(40))
