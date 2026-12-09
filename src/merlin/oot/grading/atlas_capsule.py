"""Grade one Atlas MXU0 device image through the candidate manifest and Penguin."""
import json
import os
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from merlin.oot import designs, engines
from merlin.oot.engines import declarations
from merlin.oot.grading.probe import _jail
from merlin.oot.repository.driver import run_command
from merlin.oot.repository.manifest import load


def execute_tile(binary, dest, a, w, expected, design):
    """Penguin DRAM ABI of quantized_tile._virtual. Return the actual dense BF16 words."""
    dest.mkdir()
    (dest / "a.bin").write_bytes(a)
    (dest / "w.bin").write_bytes(w)
    words = np.frombuffer(expected, "<u2").reshape(32, 2, 16)
    guard = bytes([0xa5]) * 32
    (dest / "initial.bin").write_bytes(guard + bytes([0xa5]) * 2048 + guard)
    (dest / "expected.bin").write_bytes(guard + words.transpose(1, 0, 2).tobytes() + guard)
    option = declarations.option(design / "sims", "penguin-functional")
    option = replace(option, run=option.run | {
        "args": [*option.run["args"], "--dram", "a.bin@0x90000000", "--dram", "w.bin@0x90000800",
                 "--dram", "initial.bin@0x90000fe0", "--dump-dram", "actual.bin@0x90000fe0:2112"],
        "outputs": [{"actual": "actual.bin", "expected": "expected.bin"}],
    })
    engine = engines.build(option)
    pin = declarations.check(engine, None)
    outcome = engines.Outcome("mxu0_matmul", "matmul", {"m": 32, "n": 32, "k": 32}, False)
    with engine.hold():
        engine.execute(None, [engines.Job(binary, dest, "atlas", outcome)], timeout_s=30)
    if not outcome.passed:
        raise ValueError(outcome.detail)
    sim = outcome.profile["simulator"]
    if sim["utilization"].get("Matrix0", 0) <= 0:
        raise ValueError("no MXU0 activity recorded")
    raw = (dest / "actual.bin").read_bytes()[32:-32]
    observed = np.frombuffer(raw, "<u2").reshape(2, 32, 16).transpose(1, 0, 2).copy().tobytes()
    (dest / "readback.bf16le").write_bytes(observed)
    return observed, {"engine_build": pin, "program_sha256": declarations.sha256(binary),
                      "checked_words": len(observed) // 2, "guard_bytes": 64, "model_cycles": outcome.cycles,
                      "instructions": sim["instructions"]}


def grade(repo, capsule, out, sandbox):
    from merlin.contracts import load_design
    from merlin.contracts.numerics.recipes import floating_recipe

    spec_path, _ = designs.find("atlas", "spec")
    if spec_path is None:
        raise ValueError("missing Atlas design spec")
    design = spec_path.parent
    spec = load_design(spec_path)
    recipe = json.loads((capsule / "recipe.json").read_text())
    mapping = "mxu0_matmul"
    if recipe != dict(floating_recipe(spec, mapping), mapping=mapping, design_sha256=spec.sha256):
        raise ValueError("expected the selected Atlas MXU0 capsule recipe")
    with np.load(capsule / "tensors.npz", allow_pickle=False) as data:
        a, w, expected = (data[k] for k in ("lhs_fp8", "rhs_fp8", "result_bf16"))
        for tensor, dtype in ((a, np.uint8), (w, np.uint8), (expected, np.uint16)):
            if tensor.shape != (32, 32) or tensor.dtype != dtype:
                raise ValueError("wrong capsule tensor shape or dtype")
        operands = a.tobytes(), w.tobytes(), expected.astype("<u2").tobytes()

    out.mkdir(parents=True, exist_ok=False)
    manifest = load(repo)
    if manifest.target != "atlas" or manifest.kind != "compiler":
        raise ValueError("expected an Atlas OOT compiler")
    # Give the compiler the source and discovery context. Keep the saved tensors grader-side.
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp).resolve()
        source = scratch / "input.mlir"
        shutil.copyfile(capsule / "program.mlir", source)
        dest = scratch / "build"
        dest.mkdir()
        jail = _jail((capsule, out)) if sandbox else None
        env = {"MERLIN_OOT_DESIGN": str(design / "spec")}
        values = {"input": str(source), "out": str(dest)}
        for command in (manifest.build, manifest.compile):
            if command and (error := run_command(command, repo, values, 90, jail, env)):
                raise ValueError(error)
        record = json.loads((dest / "compile.json").read_text())
        if not isinstance(record, dict) or record.get("schema") != "merlin.oot.compile" or record.get("abi") != "atlas.mxu0.dram":
            raise ValueError("expected compile.json with the atlas.mxu0.dram device ABI")
        artifact = record.get("artifact")
        if not isinstance(artifact, str) or not artifact or Path(artifact).is_absolute():
            raise ValueError("compile.json needs a relative artifact path")
        image = (dest / artifact).resolve()
        if not image.is_relative_to(dest) or not image.is_file():
            raise ValueError("device image missing from the compiler output")
        size = image.stat().st_size
        if not 0 < size <= 131072 or size % 4:
            raise ValueError("expected a nonempty word-aligned device image of at most 128 KiB")
        binary = out / "program.bin"
        shutil.copyfile(image, binary)
    _, report = execute_tile(binary, out / "penguin", *operands, design)
    return report


def cli(args):
    repo = Path(args.repo or os.environ.get("MERLIN_LOOP_WORKSPACE", ".")).resolve()
    capsule = args.capsule or os.environ.get("MERLIN_ATLAS_CAPSULE")
    if not capsule:
        raise ValueError("supply --capsule or set MERLIN_ATLAS_CAPSULE")
    root = Path(os.environ.get("MERLIN_LOOP_RUN_DIR", "."))
    out = args.out or root / ("mxu0-" + os.environ.get("MERLIN_LOOP_ROUND", "grade"))
    metrics = {}
    try:
        metrics = grade(repo, Path(capsule).resolve(), out.resolve(), args.sandbox)
        passed, detail = True, "1024 BF16 words and both guards match on MXU0"
    except (declarations.ToolsMissing, FileExistsError) as exc:
        print(f"grader setup failed: {exc}", file=sys.stderr)
        return 2
    except (ValueError, OSError, KeyError) as exc:
        passed, detail = False, str(exc)
    verdict = {"passed": passed, "summary": detail, "checks": [{"name": "mxu0", "passed": passed, "detail": detail}],
               "metrics": metrics}
    print(json.dumps(verdict) if args.verdict else detail)
    return 0 if args.verdict or passed else 1
