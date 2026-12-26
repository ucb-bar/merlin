"""Find the run shared by the experiment-prep notebooks."""

import os
from pathlib import Path

from merlin.common import paths
from merlin.common.digest import sha256_file
from merlin.contracts import load_design, providers
from merlin.oot import designs

from ..artifacts import Run, read_json

TARGETS = providers.designs()


def prep_run(root, *, requires):
    """Open the newest local run with the required receipt, or an explicit run."""
    runs = root / "out/tutorials/experiment-prep"
    if setting := paths.env("MERLIN_PREP_RUN"):
        candidates = [root / setting]
    else:
        candidates = sorted(runs.glob("20*T*Z"), reverse=True)
    for directory in candidates:
        if (directory / requires).is_file():
            return directory.resolve()
    raise FileNotFoundError(f"Run the preceding preparation notebook or set MERLIN_PREP_RUN ({requires})")


def open_prep_run(root, *, requires):
    """Use the selected run for commands and links in a companion notebook."""
    return Run("experiment-prep", directory=prep_run(root, requires=requires))


def oot_paths(out):
    """Locate the exported specs and generated repositories for all targets."""
    return ({target: out / "oot/specs" / target for target in TARGETS},
            {target: out / "oot" / target for target in TARGETS})


def open_specs(out):
    specs, repositories = oot_paths(out)
    return specs, repositories, {target: load_design(path) for target, path in specs.items()}


def backend_source(root, target):
    return designs.backend_source(target, checkout=root)


def mxquant_source(root):
    return Path(paths.env("MERLIN_PREP_MXQ") or paths.env("MERLIN_CCA_MX_QUANT")
                or root / "out/tutorials/prep-dependencies/mxquant-47f6ba3.tar.gz")


class Frontend:
    """Configuration for commands that use the isolated PyTorch environment."""

    def __init__(self, run):
        self.run = run
        root = run.root
        self.python = Path(paths.env("MERLIN_TUTORIAL_M2M_PYTHON") or root / ".venv/frontend/bin/python")
        self.model2mlir = paths.model2mlir_dir() or root.parent / "model2mlir"
        packages = [paths.python_source_dir(), self.model2mlir]
        for target in TARGETS:
            if subdir := getattr(providers.provider(target, "references"), "python_path", None):
                packages.append(backend_source(root, target) / subdir)
        self.env = {
            "PYTHONPATH": os.pathsep.join(map(str, packages)),
            "ATEN_CPU_CAPABILITY": "default",
            "PYTHONWARNINGS": "ignore::FutureWarning",
        }

    def module(self, label, module, *args, extra=None, timeout=600):
        return self.run.command(label, self.python, "-m", module, *args,
                                extra={**self.env, **(extra or {})}, timeout=timeout)


def parent_capture(run):
    """Resolve the original model capture from the section census and its cache pin."""
    numerical = run.out / "numerical"
    census = numerical / "application/section-coverage.json"
    capture = (census.parent / read_json(census)["bundle"]).resolve()
    inputs = read_json(numerical / "cache.json")["inputs"]
    if sha256_file(capture / "bundle.json") != inputs["parent_bundle"]:
        raise ValueError(f"Parent capture changed since preparation ({capture})")
    return capture


def source_export(run, capture):
    """Locate the forward export whose digest the corpus recorded."""
    candidates = (paths.env("MERLIN_PREP_FORWARD_EXPORT"), capture / "programs/forward/source.pt2",
                  run.root / "out/tutorials/prep-resnet-source/forward.pt2")
    digest = read_json(run.out / "numerical/cache.json")["inputs"]["source_exports"].get("forward")
    for name in filter(None, candidates):
        path = Path(name)
        if path.is_file() and sha256_file(path) == digest:
            return path
    return None
