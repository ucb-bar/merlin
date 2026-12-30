"""Prepare the explicit test panels in a study document."""

import json
from pathlib import Path

from merlin.agent.config import ConfigError
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.contracts import load_design
from merlin.testgen.workload.public_tests import publish
from merlin.testgen.workload.study_panel import emit_dense_cases, validate_dense_cases
from merlin.testgen.workload.study_timing import SCHEMA, emit_window_cases, validate_window_cases

PUBLIC_TESTS = "MERLIN_PUBLIC_STUDY_TESTS"


def case_inputs(roles):
    """Select one panel generator. Both publish the same public input role."""
    kinds = roles.keys() & {"dense_cases", "window_cases"}
    if len(kinds) > 1:
        raise ConfigError("choose one of dense_cases and window_cases")
    if not kinds:
        return None
    key = kinds.pop()
    config = roles[key]
    if not isinstance(config, dict):
        raise ConfigError(f"{key} must be a mapping")
    return key.removesuffix("_cases"), config


def _seed_role(config):
    name = config.get("seed_compiler_env")
    if "seed_compiler_env" in config and (not isinstance(name, str) or not name):
        raise ConfigError("dense_cases.seed_compiler_env must name an input role")
    return name


def _cohorts(kind, config):
    window = kind == "window"
    dimensions = "BxHxWxCxFxR" if window else "MxKxN"
    if window and any(name.startswith("seed_") for name in config):
        raise ConfigError("window_cases requires a frozen compiler")
    if type(config.get("seed_output_tile_only", True)) is not bool:
        raise ConfigError("dense_cases.seed_output_tile_only must be a boolean")
    if config.keys() - {"seed_compiler_env", "seed_output_tile_only"} != {"spec", "development", "held_out"}:
        raise ConfigError(f"preparation.{kind}_cases needs spec, development and held_out")
    seen = set()
    for split in ("development", "held_out"):
        row = config[split]
        if not isinstance(row, dict) or set(row) != {"panel_env", "bundle_env", "seed", "cases"}:
            raise ConfigError(f"{kind}_cases.{split} needs panel_env, bundle_env, seed and cases")
        if type(row["seed"]) is not int or row["seed"] < 0 or not isinstance(row["cases"], list) or not row["cases"]:
            raise ConfigError(f"{kind}_cases.{split} needs a nonnegative seed and a nonempty case list")
        cases = {}
        for case in row["cases"]:
            mapping, separator, shape = case.partition(":") if isinstance(case, str) else ("", "", "")
            dims = shape.split("x")
            if (not separator or not mapping.isidentifier() or len(dims) != len(dimensions.split("x"))
                    or any(not dim.isascii() or not dim.isdecimal() or int(dim) <= 0 or str(int(dim)) != dim
                           for dim in dims)):
                raise ConfigError(f"invalid {kind} case {case!r}, expected mapping:{dimensions} with positive extents")
            signature = tuple(map(int, dims))
            if signature in seen:
                raise ConfigError(f"{kind} case {case!r} repeats a shape in the development or held-out cohort")
            seen.add(signature)
            cases[case] = mapping, signature
        yield split, row, cases


def validate_cases(kind, config, design):
    """Validate both cohorts without allocating tensors or accessing private inputs."""
    for split, _, cases in _cohorts(kind, config):
        try:
            validate = validate_window_cases if kind == "window" else validate_dense_cases
            validate(design, cases)
        except ValueError as exc:
            raise ConfigError(f"{kind}_cases.{split}: {exc}") from exc


def generated_files(kind, config):
    """The prepared input roles used to bind cases to graders."""
    if not isinstance(config, dict) or not isinstance(config.get("spec"), str) or not config["spec"]:
        raise ConfigError(f"{kind}_cases.spec must be a path relative to the study")
    if Path(config["spec"]).is_absolute():
        raise ConfigError(f"{kind}_cases.spec must be a path relative to the study")
    files = {PUBLIC_TESTS: None}
    if name := _seed_role(config):
        if name in files:
            raise ConfigError("dense_cases.seed_compiler_env must name a distinct input role")
        files[name] = "seed.json"
    for split, row, _ in _cohorts(kind, config):
        for field in ("panel_env", "bundle_env"):
            name = row[field]
            if not isinstance(name, str) or name in files:
                raise ConfigError(f"{kind}_cases.{split}.{field} must name a distinct input role")
            files[name] = None
    return files


def materialize(kind, config, source, output):
    """Capture the declared cases through PyTorch and publish only the development inputs."""
    from importlib.util import find_spec

    if find_spec("torch") is None or find_spec("m2m") is None:
        raise ConfigError("case preparation requires the Merlin frontend environment with PyTorch and model2MLIR")
    import torch

    spec = (source.parent / config["spec"]).resolve()
    design = load_design(spec)
    torch.set_num_threads(1)
    bindings = {}
    for split, row, cases in _cohorts(kind, config):
        folder = output / split
        emit = emit_window_cases if kind == "window" else emit_dense_cases
        package = emit(design, cases, folder, seed=row["seed"])
        if not all(program["final_check"] for program in package["programs"]):
            raise ConfigError(f"the {split} cohort failed its independent interface checks")
        package_path = folder / "package.json"
        write_pretty_json(package_path, package)
        panel = folder / "panel.json"
        record = {
            "schema": "merlin.dense_panel.v1",
            "target": design.name,
            "design_sha256": design.sha256,
            "selected_cases": list(cases),
            "package_sha256": sha256_file(package_path),
        }
        if kind == "window":
            record.update(schema=SCHEMA, bundle_sha256=package["bundle_sha256"], minimum_groups={},
                          families={"convolution": [program["name"] for program in package["programs"]]})
        write_pretty_json(panel, record)
        bindings.update({row["panel_env"]: folder if kind == "window" else panel, row["bundle_env"]: folder / "bundle"})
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


def check_inputs(kind, config, source, environment):
    """Check the declared selection, numerical contract, and immutable seed history."""
    from merlin.api import load_bundle
    from merlin.oot.repository import versions

    design = load_design(source.parent / config["spec"])
    for split, row, cases in _cohorts(kind, config):
        path = Path(environment[row["panel_env"]])
        bundle = Path(environment[row["bundle_env"]])
        if kind == "window":
            if path.resolve() != bundle.resolve().parent:
                raise ConfigError(f"{split} panel and bundle must share the same directory")
            path = path / "panel.json"
        package_path = bundle.parent / "package.json"
        panel = json.loads(path.read_text())
        package = json.loads(package_path.read_text())
        if (panel.get("target"), panel.get("design_sha256"), panel.get("selected_cases"),
            panel.get("package_sha256"), package.get("bundle_sha256")) != (
            design.name, design.sha256, list(cases), sha256_file(package_path), sha256_file(bundle / "bundle.json")
        ):
            raise ConfigError(f"the {split} panel or bundle differs from the declared {kind} cases")
        if kind == "window":
            expected = [f"window_{mapping}_" + "x".join(map(str, shape)) for mapping, shape in cases.values()]
            if (panel.get("schema") != SCHEMA or panel.get("families") != {"convolution": expected}
                    or package.get("probe_seed") != row["seed"] or panel.get("bundle_sha256") != package["bundle_sha256"]
                    or [p["name"] for p in package["programs"] if p["final_check"]] != expected):
                raise ConfigError(f"{split} convolution panel does not match its declared shapes or seed")
        load_bundle(bundle)
    if name := _seed_role(config):
        root = Path(environment[name])
        record = json.loads((root / "seed.json").read_text())
        if record["design_sha256"] != design.sha256 or versions.head(root / "oot.git") != record["commit"]:
            raise ConfigError("the generated compiler seed or design has changed since preparation")
