"""Export again, through model2MLIR, the six cases an archived Gemmini study holds as PyTorch source only.

Each case has its original loader and a quantized FX graph. Neither the archive nor these inputs are
distributed with the repository.
"""

import argparse
import gzip
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import runpy
import shutil
from tempfile import TemporaryDirectory

import yaml
import numpy as np
import torch
from safetensors.torch import load_file
from xdsl.utils.exceptions import VerifyException

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir, quant
from merlin.testgen.capsules.proofs import ProofStore, program_proofs
from merlin.contracts import load_design
from merlin.verification import reference
from m2m import convert


def _arrays(values):
    return [v.detach().cpu().numpy() for v in torch.utils._pytree.tree_leaves(values)]


def _compare(actual, expected, atol, rtol):
    if len(actual) != len(expected):
        raise ValueError("output arity differs")
    reports = []
    for a, e in zip(actual, expected, strict=True):
        if a.shape != e.shape or a.dtype != e.dtype:
            raise ValueError("output shape or dtype differs")
        reports.append({"shape": list(e.shape), "dtype": str(e.dtype),
                        "observed_sha256": hashlib.sha256(a.tobytes()).hexdigest(),
                        "reference_sha256": hashlib.sha256(e.tobytes()).hexdigest(),
                        "max_abs": float(np.abs(a.astype(np.float64) - e.astype(np.float64)).max(initial=0)),
                        "byte_exact": a.tobytes() == e.tobytes(),
                        "within_policy": bool(np.allclose(a, e, atol=atol, rtol=rtol))})
    return reports


def _fx(helpers, source, positional):
    """Bind the archived graph's placeholders to the original named calibration state."""
    trace = json.loads((source / "frontend-trace.json").read_text())["graphs"]["quantized"]
    manifest = json.loads((source / "capsule.weights.safetensors.manifest.json").read_text())
    weights = load_file(source / "capsule.weights.safetensors")
    graph = torch.fx.Graph()
    slots = sorted(manifest, key=int)
    user_names = [manifest[k]["name"] for k in slots if manifest[k]["kind"] == "input"]
    inputs = dict(zip(user_names, positional, strict=True))
    args, values = [], {}
    for node in trace["nodes"]:
        if node["graph_id"] != "g:quantized:root":
            raise ValueError("nested historical FX graph requires a separate binding")
        tag = node["op"]
        if tag == "placeholder":
            slot = manifest[str(len(args))]
            if slot["kind"] == "input":
                if node["input_kind"] != "USER_INPUT" or node["target"] != slot["name"]:
                    raise ValueError("historical input name differs")
                item = inputs[slot["name"]]
            else:
                if slot["weight"] != node["input_target"]:
                    raise ValueError("historical parameter binding differs")
                item = weights[slot["weight"]]
            declared = node["results"][0]
            if declared["shape"] != list(item.shape) or "torch." + declared["dtype"] != str(item.dtype):
                raise ValueError("historical FX placeholder shape or dtype differs")
            args.append(item)
            out = graph.placeholder(node["target"])
        else:
            operands = helpers["argument"](node["args"], values.__getitem__)
            if tag == "call_function":
                keywords = {key: helpers["argument"](val, values.__getitem__) for key, val in node["kwargs"].items()}
                out = graph.call_function(helpers["operation"](node["target"]), tuple(operands), keywords)
            elif tag == "output":
                out = graph.output(tuple(operands[0]))
            else:
                raise ValueError(f"unsupported historical FX node {tag!r}")
        values[node["id"]] = out
    if len(args) != len(manifest):
        raise ValueError("incomplete archived graph signature")
    graph.lint()
    return torch.fx.GraphModule({}, graph), tuple(args)


def _compress_graphs(folder, links):
    """Preserve e-graph text exactly and keep large partition enumerations portable."""
    compressed = {}
    for filename in {entry["graph"] for entry in links}:
        path = folder / filename
        if path.stat().st_size < 1024 * 1024:
            continue
        target = path.with_suffix(path.suffix + ".gz")
        with path.open("rb") as source, target.open("wb") as out:
            with gzip.GzipFile(filename="", fileobj=out, mode="wb", compresslevel=6, mtime=0) as encoder:
                shutil.copyfileobj(source, encoder)
        compressed[filename] = (target.name, sha256_file(target))
        path.unlink()
    for link in links:
        if link["graph"] in compressed:
            link["graph_text_sha256"] = link["graph_sha256"]
            link["graph"], link["graph_sha256"] = compressed[link["graph"]]
            link["encoding"] = "gzip"


def _forward(model, args, expected, policy, design, out, store):
    model.eval()
    with torch.no_grad():
        eager = _arrays(model(*args))
        exported = torch.export.export(model, tuple(args))
        eager_export = _compare(_arrays(exported.module()(*args)), eager, 0., 0.)
    if not all(x["byte_exact"] for x in eager_export):
        raise ValueError("fresh torch.export differs from eager execution")
    archive = _compare(eager, expected, policy["atol"], policy["rtol"]) if expected is not None else None
    if archive is not None and not all(row["byte_exact"] for row in archive):
        raise ValueError("rebound quantized graph does not reproduce archived outputs exactly")
    record = {"eager_vs_export": eager_export, "eager_vs_archived_quantized": archive}
    stage = "conversion"
    try:
        converted = convert(exported, tuple(args))
        converted.module.verify()
        text = converted.mlir_text
        path = out / "forward.mlir"
        path.write_text(text)
        record.update(mlir_sha256=sha256_file(path), opaque=converted.opaque_calls)
        if converted.opaque_calls:
            return {**record, "status": "opaque_calls"}
        stage = "preparation"
        prepared = ir.parse(text)
        count = quant.lower_quantize(prepared)
        prepared.verify()
        prepared_text = ir.print_generic(prepared)
        prepared_path = out / "program.mlir"
        prepared_path.write_text(prepared_text)
        record.update(prepared_sha256=sha256_file(prepared_path), quantizes_lowered=count)
        stage = "discovery"
        found = discover(design, prepared)
        links = program_proofs(design, prepared, found, out, store)
        _compress_graphs(out, links)
        write_pretty_json(out / "candidates.json", found)
        write_pretty_json(out / "proof-index.json", links)
        record.update(matched_regions=len(found["regions"]), rewrite_candidates=len(found.get("rewrite_candidates", ())),
                      proof_links=len(links), candidates_sha256=sha256_file(out / "candidates.json"),
                      proof_index_sha256=sha256_file(out / "proof-index.json"))
        stage = "host_execution"
        tensors = [a.value.detach().cpu().numpy() for a in converted.arguments]
        actual = reference.evaluate(reference.parse(text), tensors)
        after = reference.evaluate(reference.parse(prepared_text), tensors)
        record["received_vs_prepared"] = _compare(after, actual, 0., 0.)
        if not all(row["byte_exact"] for row in record["received_vs_prepared"]):
            return {**record, "status": "preparation_mismatch"}
        compared = _compare(actual, eager, policy["atol"], policy["rtol"])
        record["mlir_vs_eager"] = compared
        if not all(item["within_policy"] for item in compared):
            return {**record, "status": "numerical_mismatch"}
        return {**record, "status": "verified"}
    except (ValueError, RuntimeError, TypeError, NotImplementedError, IndexError, KeyError, VerifyException) as e:
        return {**record, "status": stage + "_refused", "reason": f"{type(e).__name__}: {str(e)[:400]}"}


def _provenance(archive, inventory, out):
    rows_path = archive / "rows.json"
    if sha256_file(rows_path) != inventory["rows_sha256"]:
        raise ValueError("rows.json differs from the digest the index records")
    rows = json.loads(rows_path.read_text())
    by_case = {case["case"]: case for case in inventory["cases"]}
    records = []
    for row in rows:
        case = by_case[row["case"]]
        if row["reference"] == "archived PyTorch source":
            producer = "retained_pytorch_loader"
        elif row["reference"] == "PyTorch from capsule operation":
            producer = "pytorch_from_capsule_operation"
        elif row["reference"] == "archived quantized source screen, one invocation":
            producer = "retained_loader_and_quantized_fx"
        elif row["reference"] in {"archived_measured_spike_full_value_console", "merlin_tensor_component_program"}:
            producer = "pytorch_from_capsule_and_recorded_abi"
        else:
            raise ValueError(f"unknown historical reference {row['reference']!r}")
        entry = {"case": row["case"], "producer": producer, "historical_reference": row["reference"],
                 "prior_model2mlir": "mlir_sha256" in case, "historical_pytorch_exact": row["exact"],
                 "historical_receipt_sha256": case["receipt_sha256"]}
        if case["status"] == "source_screen_only":
            entry["new_source_comparison"] = row["case"] + "/result.json"
        records.append(entry)
    if len(rows) != len(by_case) or len({row["case"] for row in rows}) != len(by_case):
        raise ValueError("rows.json and the index list different cases")
    write_pretty_json(out / "provenance.json", {
        "rows_sha256": inventory["rows_sha256"], "counts": dict(Counter(row["producer"] for row in records)),
        "prior_model2mlir": sum(row["prior_model2mlir"] for row in records), "cases": records,
    })


def source_replay(spec, index, inputs, runner, out, *, lean_project=None, lake=None):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if sha256_file(runner) != "a38fc3ef42fd37b9d23ee88296d764910697bad09da75127a47c0ee00e2d14b4":
        raise ValueError("the archived FX binding runner differs")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if torch.backends.cpu.get_cpu_capability() != "DEFAULT":
        raise ValueError("the historical baseline requires ATEN_CPU_CAPABILITY=default")
    helpers = runpy.run_path(str(runner))
    inventory = json.loads(index.read_text())
    stamp = "\n".join(f"{row['case']} {row['receipt_sha256']}" for row in sorted(inventory["cases"], key=lambda row: row["case"]))
    if hashlib.sha256(stamp.encode()).hexdigest() != "a27405f3f1a14f2e0c80e5fc6276cc5ea33ae8b52a893e9949e1d1d4d11c7060":
        raise ValueError("historical receipt set differs")
    design = load_design(spec)
    if inventory["design_sha256"] != design.sha256:
        raise ValueError("the design used for this historical index differs")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".source-") as staging:
        root = Path(staging) / "result"
        root.mkdir()
        archive_path = Path(os.environ.get("MERLIN_HISTORICAL_REPLAY", inventory["archive_hint"]))
        _provenance(archive_path, inventory, root)
        store = ProofStore(root, lean_project or os.environ.get("MERLIN_LEAN_PROJECT"), lake or os.environ.get("MERLIN_LAKE", "lake"))
        results = []
        for case in inventory["cases"]:
            if case["status"] != "source_screen_only":
                continue
            cid = case["case"]
            path = inputs / cid
            receipt = archive_path / case["receipt"]
            if sha256_file(receipt) != case["receipt_sha256"]:
                raise ValueError(f"{cid}: changed replay receipt")
            checked = json.loads(receipt.read_text())
            for file, digest in checked["bindings"].items():
                if sha256_file(path / file) != digest:
                    raise ValueError(f"{cid}: changed frozen source {file}")
            mdl, args = runpy.run_path(str(path / "capsule.pytorch.py"))["get_model_and_inputs"]()
            args = tuple(args)

            gold = yaml.safe_load((path / "golden.yaml").read_text())
            with np.load(path / "golden.npz", allow_pickle=False) as data:
                for i, tensor in enumerate(args):
                    binding = gold["oracle_provenance"]["inputs"][f"I{i}"]
                    expected = helpers["unpack"](binding["decoded"], data).reshape(binding["shape"])
                    if not np.array_equal(tensor.numpy(), expected):
                        raise ValueError("loader input differs from the archived input")
                expected = []
                for raw, output in zip(gold["outputs"].values(), checked["outputs"], strict=True):
                    array = np.array(helpers["unpack"](raw, data), dtype=output["dtype"]).reshape(output["shape"])
                    if hashlib.sha256(array.tobytes()).hexdigest() != output["expected_sha256"]:
                        raise ValueError("expected output bytes differ from the archived receipt")
                    expected.append(array)
            policy = checked["numeric_policy"]
            quant, bound = _fx(helpers, path, args)
            result = {"case": cid, "receipt_sha256": case["receipt_sha256"], "bindings": checked["bindings"],
                      "quantized_comparison": policy}
            for kind, model, values, oracle, budget in (
                    ("original_loader", mdl, args, None, {"atol": 0., "rtol": 0.}),
                    ("frozen_quantized_fx", quant, bound, expected, policy)):
                folder = root / cid / kind
                folder.mkdir(parents=True)
                result[kind] = _forward(model, values, oracle, budget, design, folder, store)
            results.append(result)
            write_pretty_json(root / cid / "result.json", result)
            print(cid, result["original_loader"]["status"], result["frozen_quantized_fx"]["status"], flush=True)
        report = {"schema": "merlin.historical_source_replay", "historical_index_sha256": sha256_file(index),
                  "design_sha256": design.sha256, "runner_sha256": sha256_file(runner),
                  "cases": results, "proofs": store.records}
        if len(results) != 6:
            raise ValueError("expected six original PyTorch source screens")
        report["model2mlir_programs"] = sum("mlir_sha256" in c[k] for c in results for k in ("original_loader", "frozen_quantized_fx"))
        write_pretty_json(root / "index.json", report)
        shutil.copyfile(Path(__file__).with_name("historical_source_test.py"), root / "test_source_replay.py")
        (root / "README.md").write_text(
            "# Export of the six cases archived as PyTorch source\n\n"
            "The archived study has 159 cases: 26 original PyTorch loaders, 105 PyTorch operation programs rebuilt "
            "from their capsules and 22 rebuilt calibration cases. These 153 passed through model2MLIR. "
            "The other six are archived as their original floating-point Python loader with an FX trace, "
            "parameters, input tensors and quantized expected outputs. This directory exports both forms "
            "of those six programs through model2MLIR. Large e-graphs use lossless gzip and record their uncompressed SHA-256. Each per-form folder contains the serialized frontend "
            "IR, the result of Merlin's quantize lowering, candidate evidence and proof links.\n\n"
            "[Original or rebuilt source of all 159 cases](provenance.json) · [The six comparisons](index.json) · [Regional Lean certificates](proofs/)\n\n"
            "Each eager Torch result must equal its exported PyTorch result byte for byte. Quantized FX eager "
            "must also reproduce the archived quantized outputs byte for byte. The independent NumPy host evaluation "
            "of both IR forms is compared to eager output under the recorded quantized policy or strict zero "
            "tolerance for original FP32. The program status records any difference. The archived grades stay in "
            "the [parent index](../index.json). Regional candidate proofs cover the matched parts of each program.\n\n"
            "Run `python -m pytest tests/historical-capsules/source-replay` from the root of the compiler repository. To regenerate "
            "with the original data, run `ATEN_CPU_CAPABILITY=default python tests/integration/designs/gemmini/"
            "replay/historical/historical_source.py SPEC INDEX SOURCE_INPUTS "
            "SOURCE_RUNNER OUT` "
            "from Merlin. The runner verifies the hashes of the original loaders, traces and tensors before use. "
            "Set `MERLIN_LEAN_PROJECT` and `MERLIN_LAKE` to kernel-check the regenerated proofs.\n")
        root.rename(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spec", "index", "inputs", "runner", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    source_replay(args.spec, args.index, args.inputs, args.runner, args.out)
