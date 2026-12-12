"""Store the proofs instantiated for each OOT capsule, keyed by their exact source."""

from hashlib import sha256
from pathlib import Path

from merlin.common.digest import sha256_file
from merlin.compiler.discovery.certificate import certificate, check_certificate, projected_certificate


class ProofStore:
    def __init__(self, directory, lean_project=None, lake="lake"):
        self.directory = Path(directory)
        self.lean_project = lean_project
        self.lake = lake
        self.records = {}

    def add(self, source):
        digest = sha256(source.encode()).hexdigest()
        if digest in self.records:
            return digest
        proof = self.directory / "proofs" / f"{digest}.lean"
        proof.parent.mkdir(exist_ok=True)
        proof.write_text(source)
        verification = {"status": "emitted", "certificate_sha256": digest}
        if self.lean_project is not None:
            verification = check_certificate(proof, Path(self.lean_project), self.lake)
        self.records[digest] = {"file": str(proof.relative_to(self.directory)), **verification}
        return digest


def program_proofs(design, module, report, directory, store):
    from merlin.compiler.discovery.dispatch_proof import dispatch_certificate, dispatch_egraph
    from merlin.compiler.discovery.readout_chain import readout_graph, readout_terms

    obligations = report["proof_obligations"]
    dispatch = obligations["dispatch"]
    links = []
    if dispatch["regions"] or dispatch["grouped_products"] or dispatch["partitions"]:
        digest = store.add(dispatch_certificate(dispatch))
        graph = "dispatch.mlir"
        entries = {}
        (directory / graph).write_text(str(dispatch_egraph(design, module, report, entries=entries)) + "\n")
        for section in ("regions", "grouped_products", "partitions"):
            for i, item in enumerate(dispatch[section]):
                links.append({"section": section, "index": i, "definition": item["definition"],
                              "proof": digest, "graph": graph, "entry": entries[item["definition"]]})
    for item in obligations["readouts"]:
        i, witness = item["region"], item["witness"]
        name = f"scaledReadout{i}"
        terms = readout_terms(witness, name)
        source = projected_certificate(["MerlinEqSat.lean", "ReadoutChain.lean"], terms.splitlines())
        graph = f"readout-{i}.mlir"
        (directory / graph).write_text(str(readout_graph(witness)) + "\n")
        links.append({"section": "regions", "index": i, "definition": name,
                      "proof": store.add(source), "graph": graph})
    for i, witness in enumerate(report.get("rewrite_candidates", ())):
        if witness["rule"] == "padded-dot":
            from merlin.compiler.global_opt.padded_dot import transform
            from merlin.compiler.frontend import ir

            original = ir.print_generic(module)
            graph_text, _ = transform(design, original, witness["mapping"], as_graph=True)
            packed, _ = transform(design, original, witness["mapping"])
            (directory / f"packed-{i}.mlir").write_text(packed)
            source = certificate({"kind": "padded-dot", "regions": [witness]})
            name = "paddedWindow0"
        elif witness["rule"] == "tile-rows":
            from merlin.testgen.eqsat.rows import tile_row_experiment

            path = directory / f"tile-{i}"
            data = tile_row_experiment(design, witness["mapping"], path, source_path=directory / "program.mlir")
            if [list(pair) for pair in witness["row_ranges"]] not in [
                    [list(pair) for pair in match] for match in data["row_ranges"]]:
                raise ValueError("tile rewrite disagrees with core discovery")
            graph_text = (path / "egraph.mlir").read_text()
            data["row_ranges"] = [witness["row_ranges"]]
            source = certificate({"kind": "row_pack", **data})
            name = "packedRows0"
        else:
            raise ValueError(f"missing proof projection for {witness['rule']}")
        graph = f"rewrite-{i}.mlir"
        (directory / graph).write_text(graph_text)
        links.append({"section": "rewrite_candidates", "index": i, "definition": name,
                      "proof": store.add(source), "graph": graph})
    for i, witness in enumerate(report.get("conditional_candidates", ())):
        from merlin.compiler.discovery.finite_dot import finite_dot_graph

        graph = f"ordered-{i}.mlir"
        (directory / graph).write_text(finite_dot_graph(design, module, witness))
        definition = f"ordered{i}"
        depth = witness["tile_mnk"][2]
        terms = [f"theorem {definition} {{A : Type}} (s t : Nat → A → A) (h : ∀ i a, s i a = t i a) (a : A) :",
                 f"    (List.range {depth}).foldl (fun acc i => s i acc) a =",
                 f"    (List.range {depth}).foldl (fun acc i => t i acc) a := ordered s t h _ a",
                 f"#print axioms {definition}"]
        from merlin.compiler.discovery.finite_operand import finite_operand_terms
        for side, carrier in enumerate(witness["operand_proofs"]):
            if carrier:
                terms.extend(finite_operand_terms(carrier, f"carrier{i}_{side}").splitlines())
        source = projected_certificate(["FiniteDot.lean", "FiniteOperand.lean"], terms, open_namespace="Merlin.FiniteDot")
        links.append({"section": "conditional_candidates", "index": i, "definition": definition,
                      "proof": store.add(source), "graph": graph, "requirements": witness["requirements"]})
    graph_hashes = {name: sha256_file(directory / name) for name in {link["graph"] for link in links}}
    for link in links:
        link["graph_sha256"] = graph_hashes[link["graph"]]
    return links


def write_program_evidence(design, source, limit, out, lean_project, lake):
    """Emit ordinary discovery's evidence for a supplied program without running a workload search."""
    from tempfile import TemporaryDirectory

    from merlin.common.digest import sha256_text, write_pretty_json
    from merlin.compiler.discovery import discover
    from merlin.compiler.frontend import ir
    from merlin.testgen.capsules.finite_projections import projection_evidence

    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"proof output already exists: {out}")
    module = ir.parse(source)
    report = discover(design, module, limit=limit)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".program-proofs-") as tmp:
        folder = Path(tmp) / "evidence"
        folder.mkdir()
        store = ProofStore(folder, lean_project, lake)
        (folder / "program.mlir").write_text(source)
        links = program_proofs(design, module, report, folder, store)
        index = {"program_sha256": sha256_text(source), "design_sha256": design.sha256,
                 "links": links, "proofs": store.records}
        if projections := projection_evidence(design, module, report, folder, store):
            index["projections"] = projections
        write_pretty_json(folder / "index.json", index)
        write_pretty_json(folder / "candidates.json", report)
        folder.rename(out)
    return report
