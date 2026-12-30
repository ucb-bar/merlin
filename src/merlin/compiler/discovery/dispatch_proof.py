"""Project discovered dispatch candidates to replayable arithmetic and partition obligations."""

from pathlib import Path

from merlin.compiler.frontend import ir


def dispatch_evidence(design, module, report):
    """Project a fresh discovery report on this verified module; the emitter never chooses a plan."""
    block = ir.entry_function(module).body.block
    ops = list(block.ops)
    positions = {op: i for i, op in enumerate(ops)}

    def reference(value):
        if value.owner is block:
            return {"argument": value.index}
        return {"op": positions[value.owner], "result": value.index}

    evidence = {"regions": [], "grouped_products": [], "partitions": []}
    for section, prefix in (("regions", "region"), ("grouped_products", "group")):
        for i, region in enumerate(report.get(section, [])):
            mapping = region["mapping"]
            params = region["parameters"]
            members = region["ops"]
            grouped = any(key in params for key in ("retain", "row_stack", "column_stack", "batch_products", "row_batches"))
            roots = region.get("derivation", {}).get("constituent_roots", members) if grouped else members[:1]
            spec = design.software["mappings"][mapping]
            reduction = design.numerics["reductions"][spec["reduction"]]
            fmts = design.numerics["formats"]
            widths = {role: fmts[reduction[role]]["bits"] for role in ("operand", "partial_sum", "accumulator")}
            products = []
            for root in roots:
                lhs, rhs = ops[root].inputs
                products.append({"op": root, "lhs": reference(lhs), "rhs": reference(rhs),
                                 "lhs_shape": list(lhs.type.get_shape()), "rhs_shape": list(rhs.type.get_shape())})
            capacities = [{"memory": name, "required": size, "available": design.memory(name)["bytes"]}
                          for name, size in region["tile_storage"]["bytes"].items()]
            binding = design.software["readout_bindings"][mapping][region["exit"]]
            facts = {"mapped_reduction": spec["reduction"], "exit": region["exit"], "binding": binding,
                     "widths": widths, "tile_k": spec["tile"][2], "products": products, "capacity": capacities}
            laws = ["prefix_bounds", "panel_accumulation", "capacity"]
            assumptions = ["The source and design scalar equations and signed index maps match the compiler's normalized recurrence.",
                           "The backend implements the declared memory and instruction semantics."]
            if "bias_argument" in params:
                laws.append("bias_preload")
                facts["bias_argument"] = params["bias_argument"]
                facts["preload_binding"] = params["preload"]
            if params.get("relu"):
                laws.append("relu_after_narrow")
                facts["scale"] = params["scale"]
                assumptions.append("The bound, calibrated readout on signed accumulators is monotone and fixes integer zero.")
            if "scale" in params:
                facts["scale"] = params["scale"]
                assumptions.append("Scaled conversion, multiply, rounding and saturation follow the bound readout contract.")
            if grouped:
                facts["intervening_ops"] = [{"op": j, "name": ir.op_name(ops[j])}
                                            for j in range(min(roots), max(roots)) if j not in roots]
                facts["consumer_positions"] = [[positions.get(use.operation) for use in ops[r].results[0].uses]
                                               for r in roots]
            if "retain" in params:
                role = params["retain"]
                if (role not in spec.get("retained_inputs", ()) or len(products) < 2
                        or any(product[role] != products[0][role] for product in products)):
                    raise ValueError("retained operand lacks a binding or a shared SSA definition")
                laws.append("immutable_read")
                facts["retained_operand"] = {"role": role, "value": products[0][role]}
                assumptions.append("Effect analysis excludes a write to the retained tile across the recorded interval.")
            if "row_stack" in params:
                if any(p["rhs"] != products[0]["rhs"] for p in products):
                    raise ValueError("row packing requires one immutable RHS")
                laws.append("row_stack")
            if "column_stack" in params:
                if any(p["lhs"] != products[0]["lhs"] for p in products):
                    raise ValueError("column packing requires one immutable LHS")
                laws.append("column_stack")
            if params.keys() & {"batch_products", "row_batches"}:
                if any((p["lhs_shape"], p["rhs_shape"]) != (products[0]["lhs_shape"], products[0]["rhs_shape"])
                       for p in products):
                    raise ValueError("batch packing requires equal operand shapes")
                laws.append("batch_products")
            if "row_batches" in params:
                from merlin.compiler.discovery.matrix_views import matrix_key

                sizes = params["row_batches"]
                if len(sizes) < 2 or sum(sizes) != len(products) or len(set(sizes)) != 1 or sizes[0] < 2:
                    raise ValueError("row batches require equal-sized groups")
                width = sizes[0]
                weights = [matrix_key(ops[r].inputs[1]) for r in roots]
                for start in range(0, len(products), width):
                    if any(key != weights[start] for key in weights[start:start + width]):
                        raise ValueError("a row batch requires one shared RHS per group")
                facts["row_batches"] = sizes
                assumptions.append("The bounded coordinate comparison establishes the identical RHS within each batch.")
                laws.append("row_stack")
            evidence[section].append({"definition": f"{prefix}{i}", "mapping": mapping, "ops": list(members),
                                      "laws": laws, "obligations": facts, "assumptions": assumptions})
    for i, selected in enumerate(report.get("partitions", [])):
        covered = [op for j in selected for op in evidence["regions"][j]["ops"]]
        if len(covered) != len(set(covered)):
            raise ValueError("overlapping dispatches in partition")
        evidence["partitions"].append({"definition": f"partition{i}", "regions": list(selected), "ops": covered,
                                      "anchors": [max(evidence["regions"][r]["ops"]) for r in selected],
                                      "laws": ["disjoint_members", "sequential_composition"],
                                      "assumptions": ["Each outlined segment preserves its boundary state and effects."]})
    return evidence


def _region_terms(row):
    facts = row["obligations"]
    widths = facts["widths"]
    w = widths["operand"]
    a = widths["accumulator"]
    magnitude = 1 << (w-1)
    ks = sorted({p["lhs_shape"][-1] for p in facts["products"]})
    bounds = {(k, a) for k in ks} | {(min(k, facts["tile_k"]), widths["partial_sum"]) for k in ks}
    for length, bits in sorted(bounds):
        yield f"ExactPrefix {length} {magnitude} {bits}", f"exactPrefix {length} {magnitude} {bits} (by decide) (by decide)"
    for cap in facts["capacity"]:
        yield f"({cap['required']} : Nat) ≤ {cap['available']}", "by decide"
    bias = "bias_preload" in row["laws"]
    variables = (f"(bias : BitVec {a}) " if bias else "") + f"(chunks : List (List (BitVec {a})))"
    init = "bias" if bias else "0"
    yield (f"∀ {variables}, acc {init} (chunks.map (acc 0)) = {init} + acc 0 chunks.flatten",
           "panels" if bias else "panels 0")
    if "relu_after_narrow" in row["laws"]:
        yield ("∀ (f : Int → Int), (∀ a b, a ≤ b → f a ≤ f b) → f 0 = 0 → ∀ x, f (max x 0) = max (f x) 0",
               "reluAfter")
    if "immutable_read" in row["laws"]:
        yield ("∀ (memory : Nat → BitVec " + str(w) + ") (key : Nat) (writes : List (Nat × BitVec " + str(w)
               + ")), (∀ s ∈ writes, s.1 ≠ key) → (writes.foldl update memory) key = memory key",
               "fun memory key writes => retained writes memory key")
    p = facts["products"][0]
    m,k = p["lhs_shape"][-2:]
    n = p["rhs_shape"][-1]
    f = f"orderedRow {k} {n} {w} {a}"
    wt = f"Weights {k} {n} {w}"
    rt = f"Row {k} {w}"
    if "row_stack" in row["laws"]:
        yield (f"∀ (weight : {wt}) (groups : List (List ({rt}))), groups.flatten.map ({f} weight) = "
               f"(groups.map (List.map ({f} weight))).flatten", f"fun weight groups => rowStack ({f} weight) groups")
    if "column_stack" in row["laws"]:
        scalar = f"(fun col => orderedRow {k} 1 {w} {a} (fun _ => col) row 0)"
        yield (f"∀ (row : {rt}) (groups : List (List ({rt}))), groups.flatten.map {scalar} = "
               f"(groups.map (List.map {scalar})).flatten", f"fun row groups => rowStack {scalar} groups")
    if "batch_products" in row["laws"]:
        dot = f"(fun (x : Fin {m} → {rt}) (weight : {wt}) (r : Fin {m}) => {f} weight (x r))"
        yield (f"∀ (pairs : List ((Fin {m} → {rt}) × {wt})), "
               f"List.zipWith {dot} (pairs.map Prod.fst) (pairs.map Prod.snd) = pairs.map (fun p => {dot} p.1 p.2)",
               f"batched {dot}")


def dispatch_certificate(evidence):
    """Create one kernel-checkable conjunction per record, generated from its concrete widths and bounds."""
    law = Path(__file__).with_name("proofs").joinpath("Dispatch.lean").read_text()
    lines = [law, "namespace Merlin.Replay", "open Merlin.Dispatch", "set_option maxRecDepth 10000"]
    for row in (*evidence["regions"], *evidence["grouped_products"], *evidence["partitions"]):
        if "regions" in row:
            covered = row["ops"]
            indices = row["anchors"]
            terms = [(f"({covered} : List Nat).Nodup", "by decide"),
                     (f"∀ (State : Type) (steps : List (State → State)) (replacement : Nat → State → State), "
                      f"(∀ i ∈ ({indices} : List Nat), ∀ f, steps[i]? = some f → ∀ s, replacement i s = f s) → "
                      f"∀ initial, (steps.zipIdx.map (fun p => if p.2 ∈ ({indices} : List Nat) then replacement p.2 "
                      f"else p.1)).foldl (fun s f => f s) initial = steps.foldl (fun s f => f s) initial",
                      f"fun _ steps replacement => composition steps {indices} replacement")]
        else:
            terms = list(_region_terms(row))
        name = row["definition"]
        lines.append(f"theorem {name} : " + " ∧\n  ".join(f"({goal})" for goal, _ in terms) + " := by")
        for _, proof in terms[:-1]:
            lines.append(f"  refine And.intro ({proof}) ?_")
        lines.extend([f"  exact {terms[-1][1]}", f"#print axioms {name}"])
    lines.append("end Merlin.Replay")
    return "\n".join(lines) + "\n"


def prefix_certificate(design, mapping, *, smaller_k, larger_k):
    """Certify reuse of the signed dot bound over a subdomain of one mapping."""
    from merlin.compiler.discovery.certificate import projected_certificate
    from merlin.contracts.numerics.arithmetic import signed_dot_derivation

    if type(smaller_k) is not int or type(larger_k) is not int or not 0 < smaller_k <= larger_k:
        raise ValueError("expected positive reduction lengths with smaller K ≤ larger K")
    larger = signed_dot_derivation(design, mapping, larger_k)
    if larger is None:
        raise ValueError(f"{mapping}: K={larger_k} has no bounded signed dot derivation")
    row = design.software["mappings"][mapping]
    reduction = design.numerics["reductions"][row["reduction"]]
    magnitude = 1 << (design.numerics["formats"][reduction["operand"]]["bits"] - 1)
    panel_k = min(smaller_k, row["tile"][2])
    terms = []
    for name, small, large, width in (
        ("wholeReduction", smaller_k, larger_k, larger["accumulator_signed_bits"]),
        ("partialReduction", panel_k, larger["panel_length"], larger["partial_signed_bits"]),
    ):
        terms.extend((
            f"theorem {name} : ExactPrefix {small} {magnitude} {width} :=",
            f"  restrictPrefix (by decide : {small} ≤ {large}) (exactPrefix {large} {magnitude} {width} (by decide) (by decide))",
            f"#print axioms {name}",
        ))
    return projected_certificate(["Dispatch.lean"], terms, open_namespace="Merlin.Dispatch")


def dispatch_egraph(design, module, report, *, entries=None):
    """Offer complete functions as e-class members, keeping all outputs and effects together.

    Each entry carries its Lean definition. When requested, entries maps that definition
    to the generated MLIR symbol even when a source declaration reserves its usual name.
    """
    from xdsl.dialects import builtin, equivalence, func
    from xdsl.ir import Block, Region
    from merlin.compiler.interface.materialize import outline
    from merlin.compiler.placement.outlined import dispatches

    original = ir.entry_function(module)
    functions = [op.clone() for op in module.ops]
    reserved = {op.attributes["sym_name"].data for op in module.ops if "sym_name" in op.attributes}
    reserved.update(op.properties["sym_name"].data for op in module.ops if "sym_name" in op.properties)

    def fresh(name):
        while name in reserved:
            name += "_"
        reserved.add(name)
        return name

    source = original.sym_name.data
    rendered = {}
    # These two upstream Func operations lack Python classes in xDSL 0.80.
    # The function type comes from the same verified source for every outlined clone.
    context = ir.context()
    constant_op = context.get_op("func.constant")
    call_indirect = context.get_op("func.call_indirect")
    signature = original.function_type

    def emit_entry(definition, variant):
        symbols = [source] if source == variant else [source, variant]
        refs = [constant_op.create(properties={"value": builtin.SymbolRefAttr(name)}, result_types=[signature])
                for name in symbols]
        choice = equivalence.ClassOp(*(ref.results[0] for ref in refs))
        graph = equivalence.GraphOp([signature], Region(Block([choice, equivalence.YieldOp(choice.result)])))
        entry = Block(arg_types=signature.inputs)
        apply = call_indirect.create(operands=[graph.outputs[0], *entry.args], result_types=signature.outputs)
        entry.add_ops([*refs, graph, apply, func.ReturnOp(*apply.results)])
        name = fresh("candidate_" + definition)
        wrapper = func.FuncOp(name, signature, Region(entry))
        wrapper.attributes["merlin.proof_definition"] = builtin.StringAttr(definition)
        functions.append(wrapper)
        rendered[definition] = name

    def outlined(definition, regions):
        clone = original.clone()
        symbol = fresh("outlined_" + definition)
        clone.properties["sym_name"] = builtin.StringAttr(symbol)
        selections = [(design.name, region, [str(i) for i in region["ops"]]) for region in regions]
        variant = builtin.ModuleOp([clone])
        outline(clone, selections, {}, module=variant)
        # Every variant numbers its dispatches from the same start, so each name takes its variant's.
        for index, dispatch in enumerate(dispatches(variant)):
            name = fresh(f"{symbol}_dispatch{index}")
            dispatch.function.properties["sym_name"] = builtin.StringAttr(name)
            dispatch.call.properties["callee"] = builtin.SymbolRefAttr(name)
        for function in list(variant.ops):
            function.detach()
            functions.append(function)
        return symbol

    regions = report["regions"]
    variants = {(): source}
    for i, region in enumerate(regions):
        definition = f"region{i}"
        symbol = outlined(definition, [region])
        variants[(i,)] = symbol
        emit_entry(definition, symbol)
    for i, group in enumerate(report.get("grouped_products", ())):
        definition = f"group{i}"
        emit_entry(definition, outlined(definition, [group]))
    for i, selected in enumerate(report.get("partitions", ())):
        definition = f"partition{i}"
        key = tuple(selected)
        if key not in variants:
            variants[key] = outlined(definition, [regions[j] for j in selected])
        emit_entry(definition, variants[key])
    result = builtin.ModuleOp(functions, attributes=dict(module.attributes), sym_name=module.sym_name)
    result.verify()
    if entries is not None:
        entries.update(rendered)
    return ir.print_generic(result)
