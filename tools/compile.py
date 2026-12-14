"""The compiler driver Merlin runs: ``compile.py INPUT --out DIR``.

It runs, in order: this repository's global pipeline (global-opt/pipeline.json),
its conversions down to its last dialect level, then, when it extends a base, the
base's own pipeline and whole chain on whatever is left, and finally this
repository's final conversion. The IR after every step goes to ``DIR/ir/``
and the record of what ran to ``DIR/compile.json``. A conversion module exposes
``convert(text: str) -> str``; a global pass module exposes ``run(text: str) -> str``.

When the last conversion also exposes ``emit(text: str, out: Path) -> str | None``,
its code generation, the driver calls it on the final IR and records the file it
wrote in ``out`` as the ``artifact``. With encoded_isa the last conversion must
provide ``ABI`` and return a relative binary image path from ``emit``.
"""

import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo  # noqa: E402


def plan(root: Path) -> list:
    """(kind, package, entry) in run order, across this repository and its bases."""
    manifest = json.loads((root / "merlin-oot.json").read_text())
    package = _repo.install(root, manifest["target"])
    pipeline = json.loads((root / manifest["global_opt"]["pipeline"]).read_text())
    passes = [("pass", package, entry) for entry in pipeline["passes"]]
    conversions = [("conversion", package, entry) for entry in manifest["conversions"]]
    base = manifest.get("extends")
    if not base:
        return passes + conversions
    return passes + conversions[:-1] + plan(root / base["path"]) + conversions[-1:]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=Path, help="merlin.oot.context: knobs, quantization recipe")
    args = parser.parse_args()
    context = json.loads(args.context.read_text()) if args.context else {}
    steps = plan(_repo.ROOT)
    text = args.input.read_text()
    selected = os.environ.get("MERLIN_DISPATCH_SELECTION")
    if selected:
        from compile_dispatches import compile_selection

        selection = json.loads(Path(selected).read_text())
        if len(selection["regions"]) != 1:
            raise ValueError("multi-launch selections require tools/compile_dispatches.py and a launch-list runner")
        if [kind for kind, _, _ in steps] != ["conversion", "conversion"]:
            raise ValueError("regional lowering requires the direct input-to-tile-to-ISA pipeline")
        args.out.mkdir(parents=True, exist_ok=True)
        abi = json.loads(Path(os.environ["ATLAS_TENSOR_ABI"]).read_text())
        candidates = json.loads(Path(os.environ["MERLIN_DISPATCH_CANDIDATES"]).read_text())
        record = compile_selection(text, abi, candidates, selection, args.out / "selected", 0, 0)
        launch, = record["launches"]
        result = {
            "schema": "merlin.oot.compile", "abi": abi["abi"],
            "artifact": "selected/" + launch["image"], "image_sha256": launch["sha256"],
            "dispatch_trial_sha256": record["dispatch_trial_sha256"],
            "stages": [{"level": level, "ir": f"selected/0/{level}.mlir"} for level in ("tile", "isa")],
            "passes": [entry["pass"] for _, _, entry in steps], "knobs": context.get("knobs", {}),
        }
        (args.out / "compile.json").write_text(json.dumps(result, indent=2) + "\n")
        return 0
    (args.out / "ir").mkdir(parents=True, exist_ok=True)
    passes, stages = [], []
    for index, (kind, package, entry) in enumerate(steps, start=1):
        if kind == "pass":
            text = importlib.import_module(f"{package}.global_opt.passes.{entry['module']}").run(text)
            passes.append(entry["name"])
            continue
        module = importlib.import_module(f"{package}.conversion.{Path(entry['path']).name}")
        text = module.convert(text)
        passes.append(entry["pass"])
        ir = f"ir/{index}-{entry['to']}.mlir"
        (args.out / ir).write_text(text)
        if entry["to"] != "llvm" or index == len(steps):  # one llvm stage: the final one
            stages.append({"level": entry["to"], "ir": ir})
    record = {"schema": "merlin.oot.compile", "stages": stages, "passes": passes,
              "knobs": context.get("knobs", {})}
    emit = getattr(module, "emit", None)
    artifact = emit(text, args.out) if emit is not None else None
    if artifact:
        record["artifact"] = artifact
    manifest = json.loads((_repo.ROOT / "merlin-oot.json").read_text())
    if manifest.get("output") == "encoded_isa":
        if not artifact:
            raise ValueError("final ISA conversion must emit its device image")
        record["abi"] = module.ABI
        record["image_sha256"] = hashlib.sha256((args.out / artifact).read_bytes()).hexdigest()
    else:
        record["abi"] = "merlin.c"
    (args.out / "compile.json").write_text(json.dumps(record, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
