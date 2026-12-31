"""Merlin's Python API for captured programs.

    bundle = load_bundle("out/models/tiny_llama/int8/bundle")  # an m2m.bundle directory
    programs = prepare(bundle)                     # admitted, checked and prepared programs
    normalized = normalize(bundle)                 # the exact rewrites every program receives
    lowered = lower(bundle, [load_design(spec)])   # placed MLIR per program (docs/05-lower-a-program/README.md)
    report = verify(bundle)                        # independent numerical checks
    inspect(bundle, verify=True)                   # out/models/<workload>/<format>/inspect/REPORT.md

Default output locations follow docs/12-output-directories-and-cache/README.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from merlin.common.paths import model_dir
from merlin.compiler.frontend import Bundle, FrontendProgram, open_bundle
from merlin.compiler.frontend import prepare as _prepare
from merlin.runtime.native import run_host_session, run_oot_session


def load_bundle(path: str | Path, *, dialects=()) -> Bundle:
    """Admit a bundle: manifest, file hashes, argument/result and session bindings."""
    return open_bundle(path, dialects=dialects)


def _bundle(bundle: Bundle | str | Path, *, dialects=()) -> Bundle:
    return bundle if isinstance(bundle, Bundle) else open_bundle(bundle, dialects=dialects)


def prepare(bundle: Bundle | str | Path, *, design: Any = None) -> list[FrontendProgram]:
    """Check and prepare every program; raises ``FrontendRefusal`` for a program that breaks a rule.
    An as-authored program may also have tensors of the short floats that ``design`` declares."""
    from merlin.compiler.interface.tiles import float_elements

    bundle = _bundle(bundle)
    authored = design is not None and bundle.format == "as_authored"
    return _prepare(bundle, elements=float_elements(design) if authored else frozenset())


def normalize(bundle: Bundle | str | Path, *, check: bool = False) -> list[Any]:
    """Prepare and normalize every program (``merlin.compiler.normalize``); the input of
    global-opt and target passes. With ``check``, each is compared bit for bit with its
    prepared program by the independent interpreter and a disagreement raises."""
    from merlin.compiler.normalize import normalize as _normalize

    bundle = _bundle(bundle)
    results = []
    for program in _prepare(bundle):
        normalized = _normalize(program)
        if check:
            from merlin.compiler.normalize.check import check as _check

            report = _check(bundle.path, program, normalized)
            if not report["ok"]:
                raise ValueError(f"{program.name}: normalization changed a value: {report}")
        results.append(normalized)
    return results


def lower(bundle: Bundle | str | Path, designs: list[Any], plan: Any = None, *, check: str = "final",
          elements: frozenset[str] = frozenset(), dialects=(), storage_type=None, structured=False,
          outlined=None) -> list[Any]:
    """Lower every program to placed MLIR for the units ``designs`` describe, steered by a
    ``merlin.plan`` plan (``merlin.compiler.pipeline``); each result is checked bit for bit
    against its prepared program unless ``check`` is ``"none"``."""
    from merlin.compiler.pipeline import lower as _lower

    return _lower(bundle, designs, plan, check_level=check, elements=elements,
                  dialects=dialects, storage_type=storage_type, structured=structured, outlined=outlined)


def verify(bundle: Bundle | str | Path, *, min_cosine: float = 0.9999, max_rel_l2: float = 1e-3,
           native: bool = False, workdir: str | Path | None = None,
           require_unanchored: bool = False) -> dict[str, Any]:
    """Prepare and run the independent numerical checks of every program and binding.

    With ``native``, each program is also compiled for the host CPU with upstream MLIR/LLVM
    (into ``workdir``, default ``out/models/<workload>/<format>/native``), executed, timed and checked.
    With ``require_unanchored``, the natural outputs must meet the capture tolerance as well as
    the isolated conversion checks. Use this when admitting a capture to full-program grading.
    """
    from merlin.verification.numerical import FloatPolicy, binding_consistency, verify_program

    bundle = _bundle(bundle)
    policy = FloatPolicy(min_cosine=min_cosine, max_rel_l2=max_rel_l2)
    prepared = _prepare(bundle)
    programs = {p.name: verify_program(bundle.path, p.name, p.received_text, p.prepared_text, policy=policy)
                for p in prepared}
    if native:
        from merlin.verification.native import native_check

        root = Path(workdir) if workdir is not None else model_dir(bundle.workload, bundle.format) / "native"
        for p in prepared:
            programs[p.name]["native"] = native_check(bundle.path, p.name, p.prepared_text, root / p.name,
                                                      policy=policy)
            programs[p.name]["ok"] = programs[p.name]["ok"] and programs[p.name]["native"]["ok"]
    session = binding_consistency(bundle.path)
    if require_unanchored:
        for report in programs.values():
            report["unanchored_ok"] = all(row["ok"] for row in report["capture"]) and (
                "native" not in report or all(row["ok"] for row in report["native"]["outputs"])
            )
            report["ok"] &= report["unanchored_ok"]
    return {"ok": all(r["ok"] for r in programs.values()) and all(r["ok"] for r in session),
            "programs": programs, "session": session}


def inspect(bundle: Bundle | str | Path, **options: Any) -> Path:
    """Write the inspection directory (see ``merlin.compiler.frontend.inspect``); returns it."""
    from merlin.compiler.frontend.inspect import inspect_bundle

    return inspect_bundle(_bundle(bundle).path, **options)


__all__ = ["inspect", "load_bundle", "lower", "normalize", "prepare", "run_host_session", "run_oot_session", "verify"]
