"""Publish an index of prepared compiler inputs in each OOT repository."""

import json
from os.path import relpath
from pathlib import Path
from urllib.parse import quote

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.common.paths import model2mlir_dir, repo_root
from merlin.contracts import load_design
from merlin.oot.designs import root as design_root
from merlin.oot.repository.aten_witnesses import publish_aten, publish_source, registry_bundle
from merlin.oot.repository.dispatch_catalog import choices
from merlin.oot.repository.manifest import MANIFEST, load
from merlin.oot.repository.prepared_kernels import KERNEL_FIXTURE_POLICY, batch_index, publish_kernels
from merlin.oot.repository.torchao_adapter import integer_operands


def _read(path):
    return json.loads(path.read_text())


def _link(label, path, start):
    return f"[{label}]({quote(relpath(path, start))})"


def _files_page(directory, title, entries, *, introduction=None):
    directory.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", ""]
    if introduction:
        lines.extend([introduction, ""])
    lines += [f"- {_link(label, path, directory)}" for label, path in entries]
    (directory / "README.md").write_text("\n".join(lines) + "\n")


def _tree(directory):
    omitted = {".git", "build", "__pycache__", ".pytest_cache", ".venv"}

    def branches(folder, prefix):
        children = sorted(p for p in folder.iterdir() if p.name not in omitted)
        for index, path in enumerate(children):
            last = index == len(children) - 1
            subdir = path.is_dir() and not path.is_symlink()
            yield f"{prefix}{'└── ' if last else '├── '}{path.name}{'/' if subdir else ''}"
            if subdir:
                yield from branches(path, prefix + ("    " if last else "│   "))

    return "\n".join([directory.name + "/", *branches(directory, "")]) + "\n"


TEST_SCOPES = {
    "aten": "Individual ATen overloads and their input signatures.",
    "op": "Individual logical operators, including their conversions and exits.",
    "kernel": "Bound tiles, numerical formats and dispatch-level device programs.",
    "layer": "Application layers and connected sections of the captured graph.",
    "model": "Whole models and complete declared phase programs.",
}


def _test_scope(root, target, bundle):
    bundle = Path(bundle)
    if root / bundle == registry_bundle(root, target)[1]:
        return "aten"
    if {"pytorch-sections", "linked-sections"} & set(bundle.parts):
        return "layer"
    if {"applications", "resnet50-recipe-validation"} & set(bundle.parts):
        return "model"
    if bundle.parts[:2] == ("numerical", "application"):
        return "op"
    return "kernel"


def _functional_cases(root, repository, rows, target, evidence):
    directory = repository / "tests"
    directory.mkdir(parents=True, exist_ok=True)
    groups = {scope: [] for scope in TEST_SCOPES}
    for row in rows:
        groups[_test_scope(root, target, row["bundle"])].append(row)
    measurements = {scope: [] for scope in groups}
    measurements["kernel"].extend(evidence.get("native_checks", ()))
    catalogs = {row["sha256"]: row["path"] for row in evidence.get("catalogs", ())}
    for item in evidence.get("catalog_tuning", ()):
        receipt = _read(root / item["path"])
        catalog = catalogs.get(receipt.get("catalog_sha256"))
        scope = "kernel"
        if catalog:
            source = root / catalog
            bundle = (source.parent / _read(source)["bundle"]).resolve() / "bundle.json"
            scope = _test_scope(root, target, relpath(root / bundle, root))
        if scope != "aten":
            measurements[scope].append(item)

    cases = []
    lines = ["# Compiler tests", "",
             "Checked Merlin interfaces live in the preparation run. "
             "Tile and machine tests verify the generated dialects directly.", ""]
    for scope, group in groups.items():
        folder = directory / scope
        lines.append(f"- [{scope} ({len(group)})]({scope}/README.md) — {TEST_SCOPES[scope]}")
        if scope == "aten":
            publish_aten(root, repository, target, group)
            indexed = _read(folder / "index.json")["cases"]
        else:
            indexed = _scope_index(root, folder, group, target, scope, measurements[scope])
        common = {"program", "group", "sha256", "overloads"}
        cases.extend({"scope": scope, **{key: value if key in common else relpath(folder / value, directory)
                                         for key, value in case.items()}} for case in indexed)
    write_pretty_json(directory / "index.json", {"target": target, "programs": cases})
    (directory / "README.md").write_text("\n".join(lines) + "\n")


def _scope_index(root, folder, rows, target, scope, performance):
    folder.mkdir(parents=True, exist_ok=True)
    cases = []
    lines = [f"# {scope.capitalize()} tests", "", TEST_SCOPES[scope], "",
             "| Program | PyTorch source | Export | CPU golden | Cached interface |",
             "| --- | --- | --- | --- | --- |"]
    for row in rows:
        keys = ("bundle", "pytorch", "golden", "interface", "verification", "model", "lowering")
        paths = {key: relpath(root / row[key], folder) for key in keys if key in row}
        if "pytorch_source" in row:
            source_dir = folder / "cases" / Path(row["group"]).parent
            paths["pytorch_source"] = publish_source(
                root, source_dir, row, folder, name=f"functional_{row['program']}.py",
            )
        cases.append({"program": row["program"], "group": row["group"], "sha256": row["sha256"], **paths})
        labels = {"pytorch_source": "Python", "pytorch": "Export", "golden": "Expected", "interface": "IR"}
        links = [f"[{label}]({quote(paths[key])})" if key in paths else "—" for key, label in labels.items()]
        lines.append("| " + " | ".join([f"`{row['program']}`", *links]) + " |")
    write_pretty_json(folder / "functional.json", {"target": target, "programs": cases})
    perf = [{**item, "path": relpath(root / item["path"], folder)} for item in performance]
    write_pretty_json(folder / "perf.json", {"target": target, "measurements": perf})
    lines.extend(["", "[Functional cases](functional.json) · [Performance evidence](perf.json)"])
    if not performance:
        lines.extend(["", "This run contains no performance measurements at this scope."])
    (folder / "README.md").write_text("\n".join(lines) + "\n")
    return cases


def publish(root, *, config=None, quantization=None, cca=None):
    """Index a finished prep run, with optional Notebook 01a and 07 evidence."""
    root = Path(root).resolve(strict=True)
    handoff = _read(root / "experiment-inputs.json")
    corpus = handoff["functional_corpus"]
    if sha256_file(root / corpus["path"]) != corpus["sha256"]:
        raise ValueError("functional corpus differs from the experiment handoff")
    if config is not None and sha256_file(config) != handoff["preparation_sha256"]:
        raise ValueError("study preparation config differs from the experiment handoff")
    cases = {target: [] for target in handoff["targets"]}
    for row in _read(root / corpus["path"])["programs"]:
        record = _read((root / row["interface"]).with_name("lowering.json"))
        for target in record["units"]:
            if target in cases:
                cases[target].append(row)

    checkout = repo_root()
    entries = []
    kernels = {}
    manifests = (root / "oot").glob(f"*/{MANIFEST}")
    for path in sorted(manifests, key=lambda path: (path.parent.name not in cases, path.parent.name)):
        repository = path.parent
        target = load(repository).target
        if target not in cases:
            continue
        evidence = handoff["targets"][target]
        _functional_cases(root, repository, cases[target], target, evidence)
        _fusion_page(root, repository, evidence)
        _files_page(repository / "spec", "Spec snapshot", [(Path(row["path"]).name, root / row["path"])
                                                            for row in evidence["spec"]])
        rtl = root / "rtl" / target
        rtl_files = [(item.name, item) for item in sorted(rtl.iterdir()) if item.is_file()]
        _files_page(repository / "rtl", "RTL facts and source IR", rtl_files)
        _frontend_page(repository, root, target, evidence, quantization)
        if cca is not None:
            if target not in kernels:
                kernels[target] = publish_kernels(repository, target, Path(cca).resolve(strict=True))
            else:
                _files_page(repository / "kernels", "Lifted kernel fixtures",
                            [("Prepared kernel collection", kernels[target])], introduction=KERNEL_FIXTURE_POLICY)
        _cca_page(repository, target, cca)
        scheduling = [
            ("Scheduling dialect walkthrough", checkout / "examples/tutorials/05-scheduling-dialect.ipynb"),
            ("Machine derivation from spec and RTL", checkout / "src/merlin/compiler/schedule/derive.py"),
            ("Prepared machine description", rtl / "machine.json"),
            ("Backend tile-to-ISA stage", repository / "conversion/tile_to_isa"),
        ]
        _files_page(repository / "dialect/transforms/scheduling", "Scheduling and command realization",
                    [(name, path) for name, path in scheduling if path.exists()])
        study = [("Experiment inputs", root / "experiment-inputs.json"), ("Preflight", root / "prep.json")]
        if config is not None:
            study.extend((name, path) for name in ("preparation.json", "study.json", "run.json")
                         if (path := Path(config).with_name(name)).is_file())
        _files_page(repository / "experiment/study", "Study inputs", study)
        _overview(repository, root, evidence, len(cases[target]))
        entries.append(repository / "PREPARED.md")
    return entries


def _frontend_page(repository, root, target, evidence, quantization):
    entries = [("Accepted recipe contracts", repository / "global-opt/quantization/schemes.json")]
    checkout = repo_root()
    entries.append(("TorchAO walkthrough", checkout / "examples/tutorials/01a-nums-to-torchao.ipynb"))
    entries.append(("Design-to-TorchAO adapter", checkout / "src/merlin/compiler/quantization/torchao.py"))
    frontend = model2mlir_dir() or checkout.parent / "model2mlir"
    spec = design_root() / target / "spec"
    integer = spec.is_dir() and integer_operands(load_design(spec))
    source = frontend / "m2m/quantize" / ("pt2e.py" if integer else "authored.py")
    if source.is_file():
        entries.append(("TorchAO quantizer class", source))
    if evidence["spec"]:
        snapshot = (root / evidence["spec"][0]["path"]).parent
        schemes = _read(entries[0][1])
        digest = load_design(snapshot).sha256
        # Only offer the adapter when the pinned snapshot matches this compiler's admission contract.
        if schemes.get("design_sha256") == digest or digest in schemes.get("designs", {}):
            module = repository / "frontend/torchao_quantizer.py"
            module.parent.mkdir(parents=True, exist_ok=True)
            module.write_text(_TORCHAO.format(spec=relpath(snapshot, module.parent), digest=digest))
            entries.insert(0, ("Build the TorchAO quantizer", module))
    if quantization is not None:
        base = Path(quantization).resolve(strict=True)
        folders = [path for path in sorted(base.iterdir()) if path.is_dir() and path.name.partition("-")[0] == target]
        if not folders:
            raise FileNotFoundError(base / target)
        for folder in folders:
            entries.extend((str(path.relative_to(folder)), path) for path in sorted(folder.rglob("*"))
                           if path.name in ("annotations.json", "recipe.json", "torchao.fx.py", "deployed.fx.py")
                           and "physical" not in path.relative_to(folder).parts)
    _files_page(repository / "frontend", "TorchAO capture and recipe admission", entries)


_TORCHAO = '''"""Construct the TorchAO quantizer from this prepared numerical spec."""

from pathlib import Path

from merlin.oot.repository.torchao_adapter import build_quantizer, quantization_profile

SPEC = Path(__file__).resolve().parent / {spec!r}
DESIGN_SHA256 = {digest!r}


def profile(mapping, **options):
    """Show the numerical parameters that configure the quantizer."""
    return quantization_profile(SPEC, mapping, design_sha256=DESIGN_SHA256, **options)


def quantizer(mapping, **options):
    """Build the quantizer for a mapping declared in the spec."""
    return build_quantizer(SPEC, mapping, design_sha256=DESIGN_SHA256, **options)
'''


def _fusion_page(root, repository, evidence):
    directory = repository / "global-opt/fusion"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in evidence.get("catalogs", ()):
        catalog = root / item["path"]
        record = _read(catalog)
        for program, entry in record["programs"].items():
            candidates, _ = choices(catalog.parent, record, program)
            rows.append({"catalog": relpath(catalog, directory), "program": program, "choices": candidates,
                         **{key: relpath(catalog.parent / entry[key], directory)
                            for key in ("discovery", "search", "interface")}})
    write_pretty_json(directory / "candidates.json", {"programs": rows})
    (directory / "candidates.py").write_text('''"""Inspect the exact choice IDs stored in the prepared dispatch catalogs."""

import json
from pathlib import Path


def candidates(program=None, *, kind=None):
    """List recorded choices. Filter kind with 'cover' or 'residency'."""
    if kind not in (None, "cover", "residency"):
        raise ValueError(f"unknown choice kind: {kind}")
    rows = json.loads(Path(__file__).with_suffix(".json").read_text())["programs"]
    return [
        {**row, "choices": [choice for choice in row["choices"] if kind is None or choice["kind"] == kind]}
        for row in rows if program is None or row["program"] == program
    ]
''')


def _cca_page(repository, target, cca):
    design = design_root() / target
    entries = [(name, design / name) for name in ("cca.json", "cca-sources.json") if (design / name).is_file()]
    if cca is not None:
        base = Path(cca).resolve(strict=True)
        artifact = next((path for path in (batch_index(base, target), base / "reuse/lifted.json") if path.is_file()), None)
        if artifact is None:
            raise FileNotFoundError(batch_index(base, target))
        entries.append(("Saved CCA results", artifact))
    _files_page(repository / "experiment/cca", "CCA kernel fixtures", entries,
                introduction=KERNEL_FIXTURE_POLICY)


def _overview(repository, root, evidence, count):
    links = [
        ("Compiler manifest", "merlin-oot.json"), ("Spec snapshot", "spec/README.md"),
        ("Tile and ISA dialects", "dialect/"), ("Conversion passes", "conversion/"),
        ("Shared transforms and placement", "global-opt/plan.json"),
        ("Shared pass order", "global-opt/pipeline.json"),
        ("Fusion and placement policy", "global-opt/fusion/policy.json"),
        ("Target pass pipeline", load(repository).pipeline),
        ("Heuristics and knobs", "global-opt/heuristics/knobs.json"),
        ("Fusion and dispatch choices", "global-opt/fusion/candidates.py"),
        ("Scheduling and command realization", "dialect/transforms/scheduling/README.md"),
        ("TorchAO and recipe admission", "frontend/README.md"),
        ("RTL facts and CIRCT", "rtl/README.md"), (f"Functional cases ({count})", "tests/README.md"),
        ("ATen operator tests", "tests/aten/README.md"), ("Lifted kernel fixtures", "kernels/README.md"),
        ("Study configuration and handoff", "experiment/study/README.md"),
        ("CCA kernels and lifts", "experiment/cca/README.md"), ("File tree", "experiment/repository-tree.txt"),
    ]
    page = ["# Prepared compiler inputs", "", *(
        f"- [{label}]({name})" for label, name in links if name.endswith("repository-tree.txt") or (repository / name).exists()
    ), "", "## Candidate catalogs", ""]
    for role in ("catalogs", "admission_indexes", "source_operator_registry", "promoted_plans", "catalog_tuning"):
        for item in evidence.get(role, ()):
            path = root / item["path"]
            scope = path.parent.name if role == "catalogs" else path.relative_to(root).as_posix()
            label = f"{role.replace('_', ' ').capitalize()} · {scope}"
            page.append(f"- {_link(label, path, repository)}")
    (repository / "PREPARED.md").write_text("\n".join(page) + "\n")
    readme = repository / "README.md"
    pointer = "[Prepared compiler inputs and full file tree](PREPARED.md)"
    text = readme.read_text()
    if pointer not in text:
        readme.write_text(text.rstrip() + f"\n\n{pointer}\n")
    tree = repository / "experiment/repository-tree.txt"
    tree.touch()
    tree.write_text(_tree(repository))
