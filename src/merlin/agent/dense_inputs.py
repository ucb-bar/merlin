"""Prepare the explicit dense test panels in a study document."""

import json
from pathlib import Path

from merlin.agent.config import ConfigError
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.contracts import load_design
from merlin.testgen.workload.public_tests import publish
from merlin.testgen.workload.study_panel import emit_dense_cases, validate_dense_cases

PUBLIC_TESTS = "MERLIN_PUBLIC_STUDY_TESTS"


def _seed_role(config):
    name = config.get("seed_compiler_env")
    if "seed_compiler_env" in config and (not isinstance(name, str) or not name):
        raise ConfigError("dense_cases.seed_compiler_env must name an input role")
    return name


def _cohorts(config):
    if type(config.get("seed_output_tile_only", True)) is not bool:
        raise ConfigError("dense_cases.seed_output_tile_only must be a boolean")
    if config.keys() - {"seed_compiler_env", "seed_output_tile_only"} != {"spec", "development", "held_out"}:
        raise ConfigError("preparation.dense_cases needs spec, development and held_out")
    seen = set()
    for split in ("development", "held_out"):
        row = config[split]
        if not isinstance(row, dict) or set(row) != {"panel_env", "bundle_env", "seed", "cases"}:
            raise ConfigError(f"dense_cases.{split} needs panel_env, bundle_env, seed and cases")
        if type(row["seed"]) is not int or row["seed"] < 0 or not isinstance(row["cases"], list) or not row["cases"]:
            raise ConfigError(f"dense_cases.{split} needs a nonnegative seed and a nonempty case list")
        cases = {}
        for case in row["cases"]:
            mapping, separator, shape = case.partition(":") if isinstance(case, str) else ("", "", "")
            dims = shape.split("x")
            if (not separator or not mapping.isidentifier() or len(dims) != 3
                    or any(not dim.isascii() or not dim.isdecimal() or int(dim) <= 0 or str(int(dim)) != dim
                           for dim in dims)):
                raise ConfigError(f"invalid dense case {case!r}, expected mapping:MxKxN with positive extents")
            signature = tuple(map(int, dims))
            if signature in seen:
                raise ConfigError(f"dense case {case!r} repeats a shape in the development or held-out cohort")
            seen.add(signature)
            cases[case] = mapping, signature
        yield split, row, cases


def validate_dense_inputs(config, design):
    """Validate both cohorts without allocating tensors or accessing private inputs."""
    for split, _, cases in _cohorts(config):
        try:
            validate_dense_cases(design, cases)
        except ValueError as exc:
            raise ConfigError(f"dense_cases.{split}: {exc}") from exc


def generated_files(config):
    """The prepared input roles used to bind dense cases to graders."""
    if not isinstance(config, dict) or not isinstance(config.get("spec"), str) or not config["spec"]:
        raise ConfigError("dense_cases.spec must be a path relative to the study")
    if Path(config["spec"]).is_absolute():
        raise ConfigError("dense_cases.spec must be a path relative to the study")
    files = {PUBLIC_TESTS: None}
    if name := _seed_role(config):
        if name in files:
            raise ConfigError("dense_cases.seed_compiler_env must name a distinct input role")
        files[name] = "seed.json"
    for split, row, _ in _cohorts(config):
        for field in ("panel_env", "bundle_env"):
            name = row[field]
            if not isinstance(name, str) or name in files:
                raise ConfigError(f"dense_cases.{split}.{field} must name a distinct input role")
            files[name] = None
    return files


def materialize(config, source, output):
    """Capture the declared cases through PyTorch and publish only the development inputs."""
    from importlib.util import find_spec

    if find_spec("torch") is None or find_spec("m2m") is None:
        raise ConfigError("dense preparation requires the Merlin frontend environment with PyTorch and model2MLIR")
    import torch

    spec = (source.parent / config["spec"]).resolve()
    design = load_design(spec)
    torch.set_num_threads(1)
    bindings = {}
    for split, row, cases in _cohorts(config):
        folder = output / split
        package = emit_dense_cases(design, cases, folder, seed=row["seed"])
        if not all(program["final_check"] for program in package["programs"]):
            raise ConfigError(f"the {split} cohort failed its independent interface checks")
        package_path = folder / "package.json"
        write_pretty_json(package_path, package)
        panel = folder / "panel.json"
        write_pretty_json(panel, {
            "schema": "merlin.dense_panel.v1",
            "target": design.name,
            "design_sha256": design.sha256,
            "selected_cases": list(cases),
            "package_sha256": sha256_file(package_path),
        })
        bindings.update({row["panel_env"]: panel, row["bundle_env"]: folder / "bundle"})
        if split == "development":
            public = output / "public"
            publish(folder / "bundle", public)
            bindings[PUBLIC_TESTS] = public
    if name := _seed_role(config):
        from merlin.oot.repository import scaffold, versions

        root = output / "seed"
        source = root / "compiler"
        scaffold.create(source, target=design.name, flavor="xdsl", levels=["commands", "isa"],
                        design=spec, input="merlin.placed", accepts=("dispatch",), split_pipeline=True,
                        output_tile_only=(one_tile := config.get("seed_output_tile_only", True)))
        history = root / "oot.git"
        versions.init(history)
        commit = versions.commit(history, source, "Generated single-output-tile compiler" if one_tile else "Generated compiler")
        write_pretty_json(root / "seed.json", {"commit": commit, "design_sha256": design.sha256})
        bindings[name] = root
    return bindings


def check_inputs(config, source, environment):
    """Check the declared selection, numerical contract, and immutable seed history."""
    from merlin.api import load_bundle
    from merlin.oot.repository import versions

    design = load_design(source.parent / config["spec"])
    for split, row, cases in _cohorts(config):
        path = Path(environment[row["panel_env"]])
        bundle = Path(environment[row["bundle_env"]])
        package_path = bundle.parent / "package.json"
        panel = json.loads(path.read_text())
        package = json.loads(package_path.read_text())
        if (panel.get("target"), panel.get("design_sha256"), panel.get("selected_cases"),
            panel.get("package_sha256"), package.get("bundle_sha256")) != (
            design.name, design.sha256, list(cases), sha256_file(package_path), sha256_file(bundle / "bundle.json")
        ):
            raise ConfigError(f"the {split} panel or bundle differs from the declared dense cases")
        load_bundle(bundle)
    if name := _seed_role(config):
        root = Path(environment[name])
        record = json.loads((root / "seed.json").read_text())
        if record["design_sha256"] != design.sha256 or versions.head(root / "oot.git") != record["commit"]:
            raise ConfigError("the generated compiler seed or design has changed since preparation")
