"""Prepare a staged application exactly as native-compile does and report the planned host regions."""

import collections
import json
import sys
import time

from merlin.semantic_compiler.codegen import codegen_options, options_from_args
from merlin.semantic_compiler.target_binding import load_native_target_binding
from merlin.targetgen.cli import build_parser
from merlin.targetgen.native_application import _source

args = build_parser().parse_args(["native-compile", *sys.argv[1:]])
binding = load_native_target_binding(args.support)
with codegen_options(options_from_args(args)):
    t = time.time()
    staged, source, adapter, state, folding, params = _source(args, binding, binding.profile().target_identity)
    print("prepared", round(time.time() - t), "s", folding.get("schema"), flush=True)
    ops = collections.Counter(n.op for n in source.nodes if n.effect == "pure")
    print(
        "transposes",
        ops["transpose"],
        "gathers",
        ops["gather"],
        "f32_to_bf16",
        ops["f32_to_bf16"],
        "mask",
        ops["mask"],
        "concat",
        ops["concat"],
        "select",
        ops["select"],
    )
    plan = adapter.plan(source)
    rows = plan.selected if hasattr(plan, "selected") else plan
    kinds = collections.Counter(dict(r.metadata).get("kind") if hasattr(r, "metadata") else str(r) for r in rows)
    print("regions", len(rows), kinds.most_common())
    pure = [n for n in source.nodes if n.effect == "pure"]
    host = [r for r in rows if getattr(r, "placement", None) == "host"]
    print("host regions", len(host))
    for r in host[:80]:
        print(
            " ",
            dict(r.metadata).get("kind"),
            [(pure[i].id, pure[i].op, pure[i].type.shape, pure[i].type.dtype) for i in r.nodes][:2],
        )
