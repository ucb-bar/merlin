"""Load translation verification from an evaluator-owned target checkout."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from merlin.contracts import load_design
from merlin.oot import designs


def evaluator(design, *, candidate=None):
    """Resolve the maintained verifier independently of candidate manifests and imports."""
    if designs.constructing_compiler():
        raise ValueError("compiler construction requires an independent translation proof")
    root = designs.backend_source(design.name).resolve()
    if candidate is not None:
        candidate = Path(candidate).resolve()
        if root.is_relative_to(candidate) or candidate.is_relative_to(root):
            raise ValueError("translation validation requires a separate evaluator backend checkout")
    path = root / "verification" / "translation.py"
    if not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError(f"no maintained translation verifier for {design.name}; checked {path}")
    spec = spec_from_file_location(f"_merlin_{design.name}_translation_verifier", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load the translation verifier for {design.name}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "validate", None)):
        raise ValueError(f"{path} must implement validate")
    return module


def validate(design_path, facts, binding, source, build, destination, *, lean_project, lake="lake", candidate=None):
    """Run the selected backend verifier on staged artifacts."""
    verifier = evaluator(load_design(design_path), candidate=candidate)
    return verifier.validate(design_path, facts, binding, source, build, destination,
                             lean_project=lean_project, lake=lake)
