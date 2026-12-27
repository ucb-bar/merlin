"""Prepare a private Atlas experiment directory without starting an agent."""

import argparse
import json
import math
import secrets
import shutil
import subprocess
import sys
from functools import partial
from os.path import relpath
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

import numpy as np
from grader.grade import MAPPING, PUBLIC_SEED, operands

from merlin.common import cache
from merlin.common.digest import hash_tree, sha256_file, write_pretty_json
from merlin.contracts import load_design
from merlin.contracts.numerics.recipes import bf16_vector_recipes
from merlin.oot import designs
from merlin.oot.engines import build, declarations
from merlin.oot.engines.setup import write_env
from merlin.testgen.support.generate import _probe, vector_overload

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parents[1]


def staged_config(functional):
    """Add Gemmini's optimization stages to the same functional task and regression gates."""
    gates = [tier["name"] for tier in functional["grader"]["tiers"]]
    command = {"cwd": "grader", "timeout_s": 1800, "argv": ["{python}", "speed.py"]}
    tiers = [
        *functional["grader"]["tiers"],
        dict(command, name="rtl-admit", final=True, argv=[*command["argv"], "--admit"]),
        dict(command, name="rtl-speed", measure=True),
        dict(command, name="rtl-confirm", final=True, argv=[*command["argv"], "--confirm"]),
    ]
    return {**functional, "name": "atlas-mxu0-staged", "grader": {**functional["grader"], "tiers": tiers},
            "stages": [
                {"name": "functional", "tiers": gates, "confirm": ["rtl-admit"], "budget": {"max_rounds": 4}},
                {"name": "performance", "tiers": [*gates, "rtl-speed"], "confirm": ["rtl-confirm"],
                 "objective": {"tier": "rtl-speed", "metric": "speedup", "min_gain": 0.02},
                 "arms": 3, "generations": 3, "integration": True, "repair": {"max_rounds": 2},
                 "focus": ["Data movement and tiling: reduce DMA traffic and reuse operands within the admitted product.",
                           "Scheduling and synchronization: overlap independent work and remove redundant waits.",
                           "Fusion and residency: keep operands and accumulators resident within legal boundaries."],
                 "experiment": {"feedback_level": "profile"},
                 "budget": {"max_rounds": 8, "plateau_rounds": 3}},
            ]}


def placed_stages(functional, *, evaluation=(), soc=False):
    """Keep the exact panels as gates while measuring the same cuts against a frozen compiler."""
    tiers = functional["grader"]["tiers"]
    gates = [tier["name"] for tier in tiers if not tier.get("final")]
    timed = {"name": "speed", "cwd": "grader", "timeout_s": 1800, "measure": True,
             "argv": ["{python}", "placed.py", "--speed"]}
    confirm = {"name": "confirm", "cwd": "grader", "timeout_s": 1800, "final": True,
               "argv": [*timed["argv"], "--qualification"]}
    # Only the staged runner grades these, once, after the final compiler has been selected.
    final = [dict(confirm, name=name, argv=["{python}", "placed.py", f"--{name}"]) for name in evaluation]
    measures, confirmations = [timed], [confirm]
    if soc:
        measures.append(dict(timed, name="soc-speed", timeout_s=4800, argv=[*timed["argv"], "--soc"]))
        confirmations.append(dict(confirm, name="soc-confirm", timeout_s=4800, argv=[*confirm["argv"], "--soc"]))
    return {**functional, "grader": {**functional["grader"], "tiers": [*tiers, *measures, *confirmations, *final]},
            "stages": [
                {"name": "functional", "tiers": gates, "confirm": ["qualification"], "budget": {"max_rounds": 4}},
                {"name": "performance", "tiers": [*gates, *(m["name"] for m in measures)],
                 "confirm": [t["name"] for t in confirmations],
                 "objective": {"tier": measures[-1]["name"], "metric": "speedup", "min_gain": 0.02},
                 "arms": 2, "generations": 2, "experiment": {"feedback_level": "profile"},
                 "focus": ["Overlap independent operations and derive the shortest safe issue gaps.",
                           "Reduce transfers and keep live operands resident within the selected boundaries."],
                 "budget": {"max_rounds": 4, "plateau_rounds": 2}},
            ]}


def shared_capture(design, root, public, seed, source, quantizer, *, score=False):
    from merlin.compiler.pipeline import lower, selected_plan, write

    bundle = root / "bundle"
    if source is None:
        from merlin.testgen.quantization.floating import capture_shared_rhs

        capture_shared_rhs(design, MAPPING, bundle, seed, quantizer=quantizer(MAPPING))
    else:
        shutil.copytree(source, bundle)
    recipe = json.loads((bundle / "recipe.json").read_text())
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    baseline, = lower(bundle, [design], plan, tile_recipe=recipe)
    search = baseline.dispatch_search
    edge, = search["tile_reuse_candidates"]
    if edge["kind"] != "retain_weight" or search["bound_tile_count"] != 2:
        raise ValueError("expected one shared-weight edge between two bound tiles")
    replay = selected_plan(plan, [search])
    replay["placement"]["automatic"]["tile_reuse"][search["program_key"]] = [edge["id"]]
    retained, = lower(bundle, [design], replay, tile_recipe=recipe)
    cases = []
    for name, result, selection in (("separate", baseline, plan), ("retained", retained, replay)):
        write([result], root / name, selection)
        interface = root / name / result.name / "interface.mlir"
        options = {"plan": root / name / "selected-plan.json",
                   "useful_macs": 2 * math.prod(design.software["mappings"][MAPPING]["tile"])}
        if score and result is retained:
            options["score_group"] = "retained_weight"
        cases.append((name, interface, bundle, result.name, options))
        if public:
            shutil.copyfile(interface, public / f"{name}.mlir")
    return cases


def _continuation(design, bundle, model, quantizer, directory):
    """Replay the same projection twice. Only the first projection's activation may cross the cut."""
    import torch

    from merlin.common.digest import sha256_bytes
    from merlin.compiler.quantization.capture import view_dtype
    from merlin.contracts.numerics.recipes import ordered_matrix_recipe
    from merlin.testgen.quantization.authored import capture_tiles
    from merlin.testgen.quantization.floating import _model, _quantized_bytes
    from merlin.verification.design_reference import bf16_bias, bf16_relu, ordered_fp8
    from merlin.verification.numerical import load_program
    from merlin.verification.tile import exact_words

    recipe = ordered_matrix_recipe(design, MAPPING)
    stage = _model(recipe, raw=True, logical=True, stages=("bias", "relu"))

    class Chain(torch.nn.Module):
        def forward(self, x, w, bias):
            y = stage(x, w, bias)
            return y, stage(y, w, bias)

    data = load_program(bundle, model, io_only=True)
    x, w, bias = data.arguments
    y, = data.goldens
    inputs = (torch.from_numpy(x.astype(np.float32)), torch.from_numpy(w.astype(np.float32)),
              torch.from_numpy(bias.view(np.uint16).copy()).view(torch.bfloat16))
    tiles, results = capture_tiles(design, MAPPING, directory, Chain(), inputs, quantizer(MAPPING),
                                    count=2, decompositions={"aten.view.dtype": view_dtype})
    first, second = tiles
    activation = _quantized_bytes(y, recipe)
    expected = bf16_relu(bf16_bias(ordered_fp8(activation, w.view(np.uint8)), bias))
    for actual, golden in ((first[0], x.view(np.uint8)), (first[1], w.T.view(np.uint8)),
                           (results[0], y), (second[0], activation), (second[1], first[1]), (results[1], expected)):
        if not exact_words(actual, golden):
            raise ValueError("chained product differs from the independent reference")
    return {"input_sha256": sha256_bytes(activation.tobytes()), "output_sha256": sha256_bytes(expected.tobytes())}


def ordered_capture(design, root, public, seed, quantizer, *, epilogue="bias_relu", score=False, chain=False):
    from merlin.compiler.frontend import ir
    from merlin.compiler.interface import DISPATCH
    from merlin.compiler.interface.materialize import dispatch_program
    from merlin.testgen.support.virtual_dispatch import ordered_covers

    mapping = design.software["mappings"][MAPPING]
    m, n, k = mapping["tile"]
    form = f"ordered_{epilogue}"
    prefix = "cover" if epilogue == "bias_relu" else epilogue
    recipe = bf16_vector_recipes(design, MAPPING)[epilogue]
    row = _probe(root, design, MAPPING, "ordered-fp8", False, (m, k, n), False,
                 form, mapping["result"]["application"]["dtype"], 0, seed=seed,
                 bundle=root / "ordered", quantizer=quantizer(MAPPING))
    if row["status"] != "checked":
        raise ValueError(f"ordered capture did not verify: {row['status']}")
    cases = []
    for i, (_, plan, module) in enumerate(ordered_covers(design, root / "ordered", [MAPPING])):
        block = ir.entry_function(module).body.block
        fused = sum(ir.op_name(op) == DISPATCH for op in block.ops) == 1
        if chain and not fused:
            continue
        cover = root / ("chain" if chain else f"{prefix}-{i}")
        cover.mkdir()
        (cover / "interface.mlir").write_text(ir.print_generic(module))
        write_pretty_json(cover / "selected-plan.json", plan)
        if public:
            for op in block.ops:
                if ir.op_name(op) == DISPATCH:
                    part = dispatch_program(design, op)
                    sites = "-".join(s.data for s in op.attributes["sites"])
                    # Different sources can share site numbers. Emit an identical prefix once.
                    path = public / f"{sites}.mlir"
                    if path.exists() and path.read_text() != part:
                        path = public / f"{prefix}-{sites}.mlir"
                    path.write_text(part)
        options = {"plan": cover / "selected-plan.json", "graph": True,
                   "useful_macs": m * n * k * (2 if chain else 1)}
        if chain:
            options["continuation"] = _continuation(design, root / "ordered", form, quantizer,
                                                     root / "pytorch")
            options["score_group"] = "matrix_vector_chain"
        if score and fused:
            options["score_group"] = "fused_bias_relu"
            # The synthetic projection changes x while W and its column stay fixed.
            dispatch, = [op for op in block.ops if ir.op_name(op) == DISPATCH]
            options["resident_inputs"] = list(range(1, len(dispatch.operands)))
            options["soc_probe"] = True
        cases.append((cover.name, cover / "interface.mlir", root / "ordered", form, options))
    if len(cases) != (1 if chain else len(recipe["dispatches"])):
        raise ValueError(f"unexpected number of ordered {epilogue} covers: {len(cases)}")
    return cases


def vector_boundaries(design, root, seed):
    """Exercise signed zero, subnormals and rounding outside the matrix output domain."""
    from merlin.compiler.frontend import ir
    from merlin.testgen.support.virtual_dispatch import ordered_covers

    for stage, lane in bf16_vector_recipes(design).items():
        form = f"bf16_{stage}"
        folder = root / form
        bundle = folder / "bundle"
        row = _probe(folder, design, lane["instruction"], vector_overload(lane), False, tuple(lane["tile"]),
                     False, form, "fp32.raw", 0, seed=seed, bundle=bundle)
        if row["status"] != "checked":
            raise ValueError(f"{form} capture did not verify: {row['status']}")
        (_, plan, module), = ordered_covers(design, bundle, [MAPPING])
        interface = folder / "interface.mlir"
        interface.write_text(ir.print_generic(module))
        selection = folder / "selected-plan.json"
        write_pretty_json(selection, plan)
        yield form, interface, bundle, form, {"plan": selection, "graph": True}


def _inputs(out, *, performance=False, quantize=True, recipe=None):
    """Mirror design corpus identity in refactor/incremental-migration at 1f0e21cce."""
    from importlib.metadata import version

    import torch

    from merlin.common.paths import module_source_path

    def source(module):
        return hash_tree(module_source_path(module).parent)["sha256"]

    starter = out / "starter"
    paths = [HERE / "prepare.py", HERE / "grader/grade.py",
             starter / "global-opt/quantization/schemes.json", out / "facts/facts.json", out / "cca.json"]
    design = load_design(out / "spec")
    inputs = {
        "design": design.sha256,
        "frontend": hash_tree(starter / "frontend")["sha256"],
        "merlin": source("merlin"), "model2mlir": source("m2m"),
        "packages": {name: version(name) for name in ("torch", "numpy", "ml-dtypes", "xdsl", "safetensors")},
        "cpu": torch.backends.cpu.get_cpu_capability().lower(), "threads": torch.get_num_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }
    if quantize:
        inputs["packages"]["torchao"] = version("torchao")
    if performance:
        from performance import MAPPING as performance_mapping

        from merlin.contracts.numerics.recipes import scaled_recipe

        paths.append(HERE / "performance.py")
        inputs["quantization"] = scaled_recipe(design, performance_mapping, recipe=recipe)
    inputs["generators"] = {path.name: sha256_file(path) for path in paths}
    return inputs


def _cached(out, tier, identity, generate):
    """Publish only checked captures and placements. A compiler or simulator is never cached here."""
    def fingerprint(data):
        # The selection and every referenced file must survive a cache hit,
        # including replacement by a same-size file with the old timestamp.
        return hash_tree(data)["sha256"]

    def build_entry(folder):
        data = folder / "data"
        data.mkdir()
        generate(data)
        # The cache publishes by renaming the build directory. Keep each receipt
        # relative to its own location so it also travels with a copied kit.
        for path in data.rglob("lowering.json"):
            record = json.loads(path.read_text())
            if record["schema"] == "merlin.lowering":
                record["bundle"] = relpath(record["bundle"], path.parent)
                write_pretty_json(path, record)
        (folder / "sha256").write_text(fingerprint(data))

    entry = cache.memo("tests", "atlas-" + tier, identity, build_entry)
    if (entry / "sha256").read_text() != fingerprint(entry / "data"):
        raise ValueError(f"cached Atlas {tier} inputs changed")
    cache.materialize(entry / "data", out)
    write_pretty_json(out / "grader" / f"{tier}-cache.json", {"key": entry.name, "inputs": identity})


def paired(out, spec, functional, bundles, penguin, ordered, performance, workloads, sweep, recipe, soc, long_attention):
    from merlin.api import load_bundle
    from merlin.oot.grading.image_panel import (
        IMAGE_PANEL,
        check_split,
        load_panel,
        panel_member,
        write_panel,
    )
    from merlin.oot.grading.probe import eval_seed

    design = load_design(spec)
    private_seed = eval_seed(None)
    if private_seed < 0:
        raise ValueError("MERLIN_EVAL_SEED must be nonnegative")
    quantize = ordered or not bundles
    inputs = _inputs(out, performance=performance, quantize=quantize, recipe=recipe)
    quantizer = run_path(str(out / "starter/frontend/torchao_quantizer.py"))["quantizer"] if quantize else None
    pins = {}
    runner = sha256_file(penguin.locate("simulator"))

    def seal(tier, identity, generate):
        def prepare_panel(data):
            root = data / "grader" / tier
            root.mkdir(parents=True)
            public = data / "public" if tier == "development" else None
            if public:
                public.mkdir()
            cases = generate(root, public)
            evidence = [*root.rglob("*.pt2"), *root.rglob("annotations.json"), *root.rglob("pytorch/**/program.mlir"),
                        *root.rglob("study.json"), *root.rglob("timing.json")]
            write_panel(IMAGE_PANEL, spec, cases, root / "selection.json", evidence=sorted(evidence))

        _cached(out, tier, {**inputs, **identity}, prepare_panel)
        root = out / "grader" / tier
        selection = root / "selection.json"
        record, _ = load_panel(selection)
        selection.unlink()
        # These belong to this run. Reusing frontend work must never reuse a simulator result.
        evidence = ["facts/facts.json", "cca.json", "grader/grade.py", "grader/placed.py", "grader/speed.py", "grader/host.c",
                    "sims/functional.json", "sims/cycle-accurate.json"]
        if tier == "workload":
            evidence.extend(["grader/phase.py", "starter/frontend/torchao_quantizer.py"])
        record.setdefault("evidence", []).extend(panel_member(root, out / path) for path in evidence)
        panel = root / "panel.json"
        write_pretty_json(panel, {**record, "runner_sha256": runner, "seed": identity.get("seed", 0)})
        pins[tier] = sha256_file(panel)
        return panel

    def training(root, public, seed, source):
        cases = shared_capture(design, root, public, seed, source, quantizer, score=performance)
        if ordered:
            cases.extend(ordered_capture(design, root, public, seed, quantizer, score=performance))
        if performance:
            from performance import emit_synthetic

            # The bias + ReLU cuts already exercise both individual operations.
            for stage in sorted(bf16_vector_recipes(design, MAPPING).keys() - {"bias", "relu", "bias_relu"}):
                cases.extend(ordered_capture(design, root / stage, public, seed, quantizer, epilogue=stage))
            probes = emit_synthetic(design, out / "facts", root / "performance", seed, quantizer,
                                    recipe=recipe, long_attention=long_attention)
            cases.extend(probes)
            if public:
                for name, interface, *_ in probes:
                    shutil.copyfile(interface, public / f"{name}.mlir")
        return cases

    panels = []
    for tier, source in zip(("development", "qualification"), bundles or (None, None), strict=True):
        seed = PUBLIC_SEED if tier == "development" else private_seed + 1
        source_key = None
        if source:
            load_bundle(source)
            source_key = hash_tree(source)["sha256"]
        identity = {"ordered": ordered, "seed": seed, "source": source_key, "long_attention": long_attention}
        panels.append(seal(tier, identity, partial(training, seed=seed, source=source)))
    check_split(*panels)
    if soc:
        public, private = (json.loads(path.read_text())["cases"] for path in panels)
        if any((row.get("soc_probe"), row.get("resident_inputs")) !=
               (private[key].get("soc_probe"), private[key].get("resident_inputs")) for key, row in public.items()):
            raise ValueError("inconsistent SoC probes across development and qualification")
    evaluation = []
    if performance:
        from performance import emit_synthetic, emit_workload

        def synthetic(root, _, *, seed):
            cases = emit_synthetic(design, out / "facts", root / "performance", seed, quantizer,
                                   panel=root.name, recipe=recipe)
            if root.name == "heldout":
                cases.extend(ordered_capture(design, root, None, seed, quantizer, chain=True))
                cases.extend(vector_boundaries(design, root, seed))
            return cases

        for tier, offset in (("heldout", 2), ("sweep", 3)):
            if tier == "heldout" or sweep:
                seed = private_seed + offset
                seal(tier, {"seed": seed}, partial(synthetic, seed=seed))
                evaluation.append(tier)
    if workloads:
        def applications(root, _):
            cases = []
            for i, bundle in enumerate(workloads):
                prefix = f"w{i}_" if len(workloads) > 1 else ""
                dest = root / "performance" / prefix.rstrip("_")
                cases.extend(emit_workload(design, out / "facts", bundle, dest, quantizer, prefix=prefix,
                                           recipe=recipe))
            return cases

        parents = [sha256_file(load_bundle(p).path / "bundle.json") for p in workloads]
        if len(parents) != len(set(parents)):
            raise ValueError("duplicate workload capture")
        seal("workload", {"parents": parents}, applications)
        evaluation.append("workload")
        functional["codex"]["deny_read"].extend(str(p.resolve()) for p in workloads)
    write_pretty_json(out / "grader/held-out.json", pins)
    task = (HERE / "placed.md").read_text()
    functional["name"] = "atlas-ordered-covers" if ordered else "atlas-shared-rhs"
    functional["oot"]["input"] = "merlin_iface"
    functional["codex"]["deny_read"].extend(str(path.resolve()) for path in bundles)
    functional["task"]["tool_inputs"]["oot"]["public_check"] = "grader/placed.py"
    tiers = functional["grader"]["tiers"]
    gate = next(tier for tier in tiers if tier["name"] == "penguin")
    gate["argv"] = ["{python}", "placed.py"]
    functional["workspace_template"] = "starter"
    if ordered:
        manifest = out / "starter/merlin-oot.json"
        raw = json.loads(manifest.read_text())
        if "dispatch_ordered" not in raw["accepts"]:
            raw["accepts"].append("dispatch_ordered")
        write_pretty_json(manifest, raw)
        task += ORDERED_TASK
    if performance:
        functional["name"] = "atlas-performance"
        gate["timeout_s"] = 1200
        task += PERFORMANCE_TASK
        if "softmax" in inputs["quantization"]:
            task += ATTENTION_TASK.format(**inputs["quantization"])
    if soc:
        task += SOC_TASK
    tiers.append({**gate, "name": "qualification", "final": True, "argv": [*gate["argv"], "--qualification"]})
    (out / "task.md").write_text(task + (HERE / "scheduling.md").read_text())
    write_pretty_json(out / "run.json", functional)
    write_pretty_json(out / "staged.json", placed_stages(functional, evaluation=evaluation, soc=soc))


ATTENTION_TASK = """
## Connected attention

For prov.softmax = "{softmax}" the entire function is one required image.
Follow the SSA from the scaled MXU1 score tiles, through the row operations,
to the FP8 operands of the second MXU1 products. Query heads can share the same
key, value and mask operands. Each score scale includes its own query exponent
and the attention factor. BF16 matrix inputs are live +infinity/-infinity masks in
column halves. Take the minimum, reduce the maximum across all key panels of
each row, subtract, exponentiate, and reduce each panel's row sum. Add sums in
key order, multiply by the reciprocal, then pack at exponent {probability}. Use the native
BF16 row reductions, VPU arithmetic and device conversion. The expanded math
specifies the rounding. Never pass BF16 column halves directly as row-major FP8.
Only the final scaled PV results may leave Atlas. Derive panel counts from the IR.
Fully masked SDPA rows produce zero. When scores exceed the register budget,
VMEM can hold live BF16 panels between the row reductions. The pressure case,
when present, checks correctness only. The short attention case is timed.
"""


SOC_TASK = """
## Shuttle and Atlas timing

The performance objective is the geometric mean of paired SoC RTL speedups for
the fused MXU0 bias and ReLU, the shared-input projection, the scaled MXU1 grid
and any connected attention head.
Penguin probes still have their own confirmation. Both tiers require a 2% gain
on independent operands with no regression on any scored program.

Read the soc-speed profiles. Stage refreshes live inputs, including both sides
of attention and its scale. Stored weights and bias stay in host DRAM.
Upload writes the emitted words to IMEM. Launch_wait
includes synchronization and all Atlas DMA and compute. Readback copies the
returned tensors. The sum of these four phases on the repeated call is scored.
Setup and the first call are reported separately. Optimize the emitted program,
including code size, reuse and overlap. The grader owns all host code.
"""


ORDERED_TASK = """
## Additional required ordered dispatches

Also compile each single merlin_iface.dispatch in $PUBLIC, including the vector-only suffixes.
Preserve the exact supplied boundary. These cases use 32x32 matrices. Inside the region,
matmul takes FP8 A[M,K] and W[N,K] and yields the ordered BF16 product. Commit consumes
that result or an input BF16 matrix. Commit with empty epilogue exports the product.
Bias uses VADD_BF16 after the product and ReLU uses VRELU in the declared order.
Each is a single instruction on a register pair spanning both BF16 planes.
Use actual target tile IR for vector operations too. Define additional typed ops in
the conversion package as needed. Use the same mapping, image format, slots and ABI.
BF16 matrix inputs use the output layout. The optional BF16 column argument is supplied
expanded into two 32x16 planes, one copy per row. Its ABI slot uses dtype bf16, layout
bf16_column_broadcast and bytes 2048. Every region returns one BF16 matrix.

The grader links actual results across every legal cut, checks intermediate and final
values and counts launches. It also repeats the original two weight selections. Test
all forms with oot_check_public and the starter tests. Use no external compiler.
"""


PERFORMANCE_TASK = """
The additional ordered commits subtract and scale use VSUB_BF16 and VMUL_BF16
respectively. Use the same column layout as bias. Subtract the column from the
product. Honor the declared readout for each instruction.

## Full reductions on MXU1

Compile every supplied tile program as one device invocation. The mapping on the tile
selects the arithmetic. For mxu1_matmul use the declared inner-product tree, including
the rounded BF16 seed from the third SSA operand. Preserve K order and the selected
retain_rounded_partial edges. Continue a retained edge in the same accumulator.
For an unselected edge read out the BF16 partial with VMATPOP_BF16_MXU1 and
reload that pair with VMATPUSH_ABF16_MXU1 before the accumulating product.
Leave independently returned chains free to interleave.
The layout and slot rules above apply to every argument and result in signature order.
The host has already encoded and padded the operands. Return the selected BF16
results. If a tile feeds a scale dispatch, apply the shared column once after
the final K panel, in the same image. Leave other readouts unscaled. Only final
results may be written to DRAM. A host operation between programs is a hard boundary.

Every check must pass. Five base kernels contribute equally to the geometric mean of strict
Penguin device speedups. They are the retained MXU0 pair, fully fused bias and ReLU,
a long MXU1 reduction, shared activations and shared weights. The other placements,
DMA wrap and bank capacity are correctness checks. Optimize movement, operand residency
and issue order. Never choose a schedule from tensor values or hard-code grid sizes.

The DRAM slot stride is not the required VMEM footprint. Reductions can outlive
a bank's worth of operands. Recycle staging space after the last use and DMA
completion, including when a later consumer needs the same input again.
Use the work and DMA profiles to distinguish logical dispatches from device
launches and repeated reads. Padded MACs do not increase the useful work.
"""


def build_core(out, fir):
    """Bind the AtlasCore from RTL fact extraction to the placed grader's Verilator checks."""
    from merlin.infra.processes import run
    from merlin.infra.toolchains import resolve

    facts = json.loads((out / "facts/facts.json").read_text())
    digest = sha256_file(fir)
    if facts["top"] != "AtlasCore" or digest != facts["inputs"]["firrtl"]["sha256"]:
        raise ValueError("AtlasCore FIRRTL differs from the extracted RTL facts")
    firtool, verilator = resolve("firtool"), resolve("verilator")
    sims = out / "sims"
    harness = HERE / "grader/atlas_core.cc"
    binary = sims / "atlas-core"
    with TemporaryDirectory(dir=sims) as work:
        run([firtool.path, fir, "--disable-annotation-unknown", "--split-verilog", "-o", work],
            log=sims / "firtool.log")
        subprocess.run([verilator.path, "--cc", "--exe", "--build", "--assert", "-Wno-fatal",
                        "--top-module", "AtlasCore", "-j", "4", "-f", "filelist.f", harness,
                        "-o", binary], cwd=work, check=True)
    path = sims / "cycle-accurate.json"
    level = declarations.Level.read(path)
    core = declarations.Option(
        "atlas-core", "verilator", level.fidelity, level.target, path,
        build={"firrtl_sha256": digest, "harness_sha256": sha256_file(harness),
               "verilator": verilator.version(), "firtool": firtool.version()},
        binaries={"simulator": {"path": str(binary), "sha256": sha256_file(binary)}},
        run={"args": ["{elf}"], "cpus": 1, "concurrency": 4},
    )
    write_pretty_json(path, {**level.to_dict(), "options": [o.to_dict() for o in (*level.options, core)]})


SHARED_SCHEDULE = """
## Shared instruction scheduling

Use the supplied `atlas_mlir.conversion.timing` for fixed-latency blocks in
tile-to-ISA lowering. Keep these shared files intact. After allocating physical
operands, build a `Kernel` with `call(...)` from `atlas_mlir.conversion.ir`. Project
each call to `TimedEffects` with its actual byte ranges, port usage and completion.
Supply resource capacities, the issue advance, clock and timing model identity.

Use `schedule_fixed_block` or propose your own order with `make_timing_plan`
(issue cycles indexed by the original calls, with an explicit drain). Use
`materialize_timing_plan` with your DELAY encoder and emit the returned kernel.
Keep branches and DMA outside fixed blocks. Use real completion waits, including
for overlapping transfers. The immediate-wait helper is a conservative fallback.
Test a schedule that reaches the actual ISA and explain which decisions it changes.
"""


def add_shared_schedule(out, functional):
    """Give the isolated compiler the same timing IR and checks as the host."""
    from merlin.compiler.target.common.export import export_instruction_timing

    manifest = export_instruction_timing(out / "starter")
    write_pretty_json(out / "scheduling.json", manifest)
    with (out / "instructions.md").open("a") as instructions:
        instructions.write(SHARED_SCHEDULE)
    functional["workspace_template"] = "starter"


def prepare(out, facts, bundles=None, ordered=False, *, performance=False, workload=None, atlas_core=None,
            shared_schedule=False, sweep=False, recipe=None, soc=False, long_attention=False):
    """Prepare the original product or the placed programs from the same design and facts."""
    if performance:
        bundles, ordered = bundles or [], True
    if (workload or sweep) and not performance:
        raise ValueError("--workload and --sweep require --performance")
    if recipe is not None and not performance:
        raise ValueError("--recipe requires --performance")
    if soc and not performance:
        raise ValueError("--soc requires --performance")
    if long_attention and (not performance or recipe != "tile_vpu"):
        raise ValueError("--long-attention requires --performance --recipe tile_vpu")
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    shutil.copyfile(HERE / "instructions.md", out / "instructions.md")
    for name in ("grader", "sims", "facts"):
        (out / name).mkdir()
    graders = ["grade.py", "speed.py", "host.c"]
    if bundles is not None:
        graders.append("placed.py")
    if workload:
        graders.append("phase.py")
    for name in graders:
        shutil.copyfile(HERE / "grader" / name, out / "grader" / name)
    for name in ("functional.json", "cycle-accurate.json"):
        shutil.copyfile(ATLAS / "sims" / name, out / "sims" / name)
    functional = json.loads((HERE / "run.json").read_text())
    private = (HERE, cache.area("tests"), cache.area("objects"))
    functional["codex"]["deny_read"].extend(str(p.resolve()) for p in private)
    if bundles is None:
        seeds = {tier: secrets.randbits(63) + 1 for tier in ("admit", "confirm")}
        write_pretty_json(out / "grader/held-out.json", seeds)
        (out / "task.md").write_text((HERE / "task.md").read_text() + (HERE / "scheduling.md").read_text())
    shutil.copyfile(ATLAS / "cca.json", out / "cca.json")
    shutil.copyfile(facts / "facts.json", out / "facts/facts.json")
    if atlas_core:
        build_core(out, atlas_core)
        functional["codex"]["deny_read"].append(str(atlas_core.resolve()))
    # The public-check broker can start without the operator's simulator environment.
    penguin = declarations.option(out / "sims", "penguin-functional")
    variables = set(penguin.variables())
    if soc:
        from merlin.runtime.toolchain import Tools

        simulator = declarations.option(out / "sims", "verilator-atlas")
        declarations.check(build(simulator), Tools.find())
        variables.update((*simulator.variables(), "MERLIN_EXT_CHIPYARD", "RISCV"))
    write_env(out / ".env", {key: str(Path(value).resolve()) for key in sorted(variables)
                             if (value := designs.env(key, ATLAS))})
    declarations.check(build(penguin), None)
    spec, starter = out / "spec", out / "starter"
    cli = [sys.executable, "-m", "merlin.cli"]
    subprocess.run([*cli, "design", "export", ATLAS / "spec", "--out", spec], check=True)
    with (out / "inspection.json").open("w") as report:
        subprocess.run([*cli, "design", "inspect", spec, "--facts", out / "facts"], stdout=report, check=True)
    interface = ["--input", "merlin_iface"] if bundles is not None else []
    subprocess.run([*cli, "oot", "new", starter, "--target", "atlas", "--flavor", "xdsl",
                    "--levels", "tile,isa", *interface, "--output", "encoded_isa", "--design", spec], check=True)
    if shared_schedule:
        add_shared_schedule(out, functional)
    subprocess.run([*cli, "oot", "check", starter, "--design", spec], check=True)
    if bundles is not None:
        workloads = [workload] if isinstance(workload, Path) else (workload or [])
        return paired(out, spec, functional, bundles, penguin, ordered, performance, workloads, sweep, recipe, soc,
                      long_attention)
    write_pretty_json(out / "run.json", functional)
    write_pretty_json(out / "staged.json", staged_config(functional))
    design = load_design(spec)
    mapping = design.software["mappings"][MAPPING]
    m, n, k = mapping["tile"]
    a, b = operands(design, PUBLIC_SEED)

    def product(data):
        public = data / "public"
        public.mkdir()
        root = data / "grader/product"
        quantizer = run_path(str(starter / "frontend/torchao_quantizer.py"))["quantizer"]
        row = _probe(root, design, MAPPING, "ordered-fp8", False, (m, k, n), False, "ordered",
                     mapping["result"]["application"]["dtype"], 0, seed=PUBLIC_SEED, quantizer=quantizer(MAPPING))
        if row["status"] != "checked" or not any(p["mapping"] == MAPPING for p in row["matrices"]):
            raise ValueError(f"ordered product did not pass capture and discovery: {row['status']} {row.get('reason', '')}")
        case = root / row["directory"]
        with np.load(case / "tensors.npz", allow_pickle=False) as tensors:
            np.testing.assert_array_equal(tensors["arg0"], a, strict=True)
            np.testing.assert_array_equal(tensors["arg1"], b, strict=True)
        for name in ("program.mlir", "program.pt2", "candidates.json", "dispatch-search.json", row["virtual_plan"]):
            shutil.copyfile(case / name, public / name)
        (public / "a.bin").write_bytes(a.tobytes())
        (public / "w.bin").write_bytes(b.T.tobytes())

    _cached(out, "product", _inputs(out), product)
    print(json.dumps({"design_sha256": design.sha256, "program_sha256": sha256_file(out / "public/program.mlir"),
                      "run": str(out / "run.json"), "staged": str(out / "staged.json")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--shared-schedule", action="store_true",
                        help="include Merlin's checked instruction scheduler in the isolated starter")
    parser.add_argument("--shared-rhs", type=Path, nargs="*", metavar="BUNDLE",
                        help="generate shared weights or reuse two captures (development, qualification)")
    parser.add_argument("--ordered", action="store_true", help="also grade ordered bias and ReLU covers")
    parser.add_argument("--atlas-core", type=Path, metavar="FIR",
                        help="also run the placed images on the AtlasCore FIRRTL used for --facts")
    parser.add_argument("--performance", action="store_true",
                        help="grade hardware-sized synthetic kernels, including shared weights and ordered covers")
    parser.add_argument("--recipe", help="MXU1 scale recipe for performance probes from the numerical spec")
    parser.add_argument("--long-attention", action="store_true",
                        help="require connected SDPA at the BF16 score register limit with --recipe tile_vpu")
    parser.add_argument("--sweep", action="store_true", help="evaluate the private shape sweep after selection")
    parser.add_argument("--soc", action="store_true", help="optimize placed probes on pinned Shuttle and Atlas RTL")
    parser.add_argument("--workload", type=Path, action="append", metavar="BUNDLE",
                        help="evaluate a private FP32 capture after selection, repeat for additional workloads")
    args = parser.parse_args()
    if args.shared_rhs and len(args.shared_rhs) != 2:
        parser.error("--shared-rhs requires zero or two bundles")
    if (args.workload or args.sweep) and not args.performance:
        parser.error("--workload and --sweep require --performance")
    if (args.ordered or args.atlas_core) and args.shared_rhs is None and not args.performance:
        parser.error("--ordered and --atlas-core require --shared-rhs or --performance")
    if args.workload:
        from merlin.testgen.quantization.authored import configure_replay

        configure_replay(args.workload)
    prepare(args.out.resolve(), args.facts.resolve(), args.shared_rhs, args.ordered, performance=args.performance,
            workload=args.workload, atlas_core=args.atlas_core, shared_schedule=args.shared_schedule, sweep=args.sweep,
            recipe=args.recipe, soc=args.soc, long_attention=args.long_attention)
