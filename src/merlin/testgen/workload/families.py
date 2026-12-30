"""Count test-template geometries in selected workload phases, with source witnesses."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from merlin.api import load_bundle
from merlin.common.digest import is_sha256, sha256_file
from merlin.verification.numerical import phase_inputs
from merlin.compiler.discovery.convolution_window import whole_window
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import prepare_program

# The templates generate these shapes. A match describes a sampling geometry, not
# an equivalence proof between an entire source operator and an integer template.
CONDITIONS = {
    "conv": "batch-one NCHW, square odd OIHW kernel, equal positive strides, centered zero padding, unit dilation and groups",
    "fc": "one independently computable row of a biased linear layer",
    "pool": "batch-one NCHW, global adaptive average or 3x3 stride-two max with unit padding and dilation",
    "residual": "same-shape add followed by ReLU, with a final 1x1 product and identity or 1x1 projection",
    "block": "residual with a sequential 1x1, 3x3, 1x1 bottleneck, fourfold channel expansion and matched shortcut stride",
}
_LAYOUT = {"tensor.expand_shape", "tensor.collapse_shape", "linalg.transpose", "tensor.cast"}


def _shape(arg):
    return tuple(int(d) for d in arg["shape"])


def _pair(value):
    if isinstance(value, (str, int)):
        return int(value), int(value)
    a, b = map(int, value)
    return a, b


def _source_pattern(row):
    op, args, kw = row["overload"], row["args"], row.get("kwargs", {})

    def arg(pos, name, default):
        return kw.get(name, args[pos] if pos < len(args) else default)

    if op == "aten.linear.default":
        shape = _shape(args[0])
        out, channels = _shape(args[1])
        bias = arg(2, "bias", None)
        if shape and shape[-1] == channels and isinstance(bias, dict) and _shape(bias) == (out,):
            return "fc", ()
    if op not in {"aten.conv2d.default", "aten.max_pool2d.default", "aten.adaptive_avg_pool2d.default"}:
        return None
    shape = _shape(args[0])
    if len(shape) != 4 or shape[0] != 1:
        return None
    if op == "aten.conv2d.default":
        out, channels, kh, kwidth = _shape(args[1])
        sh, sw = _pair(arg(3, "stride", 1))
        if (out > 0 and channels == shape[1] and kh == kwidth and kh > 0 and kh % 2 and sh == sw and sh > 0
                and _pair(arg(4, "padding", 0)) == (kh // 2,) * 2 and _pair(arg(5, "dilation", 1)) == (1, 1)
                and int(arg(6, "groups", 1)) == 1):
            return "conv", (kh, sh)
    elif op == "aten.adaptive_avg_pool2d.default":
        if _pair(arg(1, "output_size", ())) == (1, 1):
            return "pool", ("avg",)
    elif (_pair(arg(1, "kernel_size", ())) == (3, 3) and _pair(arg(2, "stride", ())) == (2, 2)
          and _pair(arg(3, "padding", 0)) == (1, 1) and _pair(arg(4, "dilation", 1)) == (1, 1)
          and str(arg(5, "ceil_mode", False)) == "False"):
        return "pool", ("max",)
    return None


def _geometry(dot):
    """The kernel, stride, input channels and filters of a convolution with a square window, whole or in taps."""
    if conv := whole_window(dot):
        (kernel, width), (stride, across) = conv.window.kernel, conv.window.stride
        return (kernel, stride, conv.window.input_shape[-1], conv.filters) if (kernel, stride) == (width, across) else None
    op = dot.operands[1].owner
    weight = None
    while getattr(op, "name", None) in _LAYOUT:
        source = op.operands[0]
        if op.name == "linalg.transpose" and tuple(op.permutation.get_values()) == (0, 2, 3, 1):
            weight = source.type.get_shape()
            break
        op = source.owner
    if weight is None or weight[2] != weight[3]:
        return None
    sh = sw = 1
    op = dot.operands[0].owner
    while getattr(op, "name", None) in _LAYOUT | {"tensor.concat", "tensor.extract_slice"}:
        if op.name == "tensor.extract_slice":
            steps = tuple(op.static_strides.get_values())
            if len(steps) != 4 or steps[:2] != (1, 1):
                return None
            sh, sw = sh * steps[2], sw * steps[3]
        op = op.operands[0].owner
    if sh != sw or sh < 1:
        return None
    return weight[2], sh, weight[1], weight[0]


def _residual_patterns(module, phase):
    from merlin.compiler.frontend.residuals import dependency_slice, residuals

    ops = list(ir.entry_function(module).body.block.ops)
    positions = {id(op): i for i, op in enumerate(ops)}
    for block in residuals(module, phase):
        add = ops[block.add]
        branches = []
        for value in add.operands[:2]:
            branch = dependency_slice(value.owner, block.start, positions)
            branches.append([_geometry(ops[i]) for i in branch if ops[i].name == "linalg.generic"
                             and ir.integer_contraction(ops[i])])
        main, skip = sorted(branches, key=len, reverse=True)
        for kind, pattern in _classify_branches(main, skip):
            if pattern[0] == block.shortcut:
                yield kind, pattern, block.end


def _classify_branches(main, skip):
    if (not main or main[-1] is None or main[-1][:2] != (1, 1) or len(skip) > 1
            or (skip and (skip[0] is None or skip[0][0] != 1))):
        return
    kind = "projection" if skip else "identity"
    stride = skip[0][1] if skip else 1
    yield "residual", (kind, stride)
    if len(main) == 3 and all(g is not None for g in main):
        a, b, c = main
        if (a[:2] == (1, 1) and b[:2] == (3, stride) and a[3] == b[2] == b[3] == c[2]
                and c[3] == 4 * a[3] and (not skip or skip[0][2:] == (a[2], c[3]))):
            yield "block", (kind, stride)


def phase_evidence(prepared, phase, repeats):
    evidence, unmatched = [], Counter()
    for row in prepared.program.record.get("original_aten_sites", ()):
        try:
            match = _source_pattern(row)
        except (TypeError, ValueError, KeyError, IndexError):
            match = None  # Dynamic dimensions or unsupported operand encoding.
        if match is None:
            unmatched[row["overload"]] += 1
        else:
            kind, pattern = match
            evidence.append({"family": kind, "pattern": list(pattern), "aten_site": row["site"]})
    if "original_aten_sites" in prepared.program.record:
        basis = "original_aten_sites_and_prepared_residuals"
        motifs = _residual_patterns(prepared.module, prepared.name)
    else:
        from merlin.testgen.workload.geometry import prepared_patterns

        basis = "prepared_ir"
        motifs = prepared_patterns(prepared.module, _classify_branches)
    for kind, pattern, index in motifs:
        evidence.append({"family": kind, "pattern": list(pattern), "prepared_op": index})
    return {"phase": phase, "capture_phase": prepared.name, "repeats": repeats,
            "prepared_sha256": prepared.prepared_sha256, "observations": evidence, "basis": basis,
            "status": "matched" if evidence else "no_supported_geometry",
            "captured_aten_counts": prepared.program.record.get("aten_ops", {}),
            "unmatched_source_overloads": dict(sorted(unmatched.items()))}


def workload_profile(design, paths):
    """Check file hashes and app bindings, then prepare just the selected phases."""
    return summarize(design, [capture_profile(design, load_bundle(path))
                              for path in dict.fromkeys(Path(p).resolve() for p in paths)])


def capture_profile(design, bundle, prepared=(), *, inputs=None):
    matches = [w for w in design.application.get("workloads", ()) if w.get("capture") == bundle.workload]
    if len(matches) != 1:
        raise ValueError(f"expected one app.py workload bound to {bundle.workload!r}")
    app, programs = matches[0], {p.name: p for p in bundle.programs}
    phases = []
    ready = {p.name: p for p in prepared}
    for phase in app["phases"]:
        name = app.get("capture_phases", {}).get(phase, phase)
        if name not in programs:
            raise ValueError(f"selected app.py phase {phase!r} requires captured program {name!r}")
        repeats = app.get("repeats", {}).get(phase, 1)
        if type(repeats) is not int or repeats < 1:
            raise ValueError(f"invalid execution count for phase {phase!r}")
        phases.append(phase_evidence(ready.get(name) or prepare_program(programs[name], bundle.format), phase, repeats))
    return {"workload": app["id"], "capture": bundle.workload, "format": bundle.format,
            "bundle_sha256": sha256_file(bundle.path / "bundle.json"),
            "phase_input_sha256s": inputs if inputs is not None else phase_inputs(bundle), "phases": phases}


def summarize(design, captures):
    counts = {kind: Counter() for kind in CONDITIONS}
    for capture in captures:
        for phase in capture["phases"]:
            for row in phase["observations"]:
                counts[row["family"]][tuple(row["pattern"])] += phase["repeats"]
    return {"schema": "merlin.testgen.family-profile.v1", "design_sha256": design.sha256,
            "conditions": CONDITIONS, "captures": captures, "patterns": {
                kind: [{"pattern": list(p), "count": n} for p, n in sorted(variants.items())]
                for kind, variants in counts.items()}}


def grading_profile(spec, target):
    """Sample from development inputs only. Qualification captures are reserved for final evaluation."""
    import json
    import os

    from merlin.contracts import load_design
    from merlin.oot import designs
    from merlin.oot.grading.forbidden import spec_dir

    paths = os.environ.get("MERLIN_FAMILY_BUNDLES")
    receipt = os.environ.get("MERLIN_FAMILY_PROFILE")
    development = os.environ.get("MERLIN_DEVELOPMENT_BUNDLE")
    if not paths and not receipt and not development:
        return None
    if paths and receipt:
        raise ValueError("select either MERLIN_FAMILY_BUNDLES or MERLIN_FAMILY_PROFILE")
    directory = next((p for d in designs.candidates(target, spec) if (p := spec_dir(d))), None)
    if directory is None and not (paths or receipt):
        return None
    if directory is None:
        raise ValueError("workload-profiled grading requires the selected design")
    design = load_design(directory)
    if design.name != target:
        raise ValueError("sampling design differs from the grading target")
    held_out = set()
    reserved_inputs = set()
    for variable in ("MERLIN_QUALIFY_BUNDLE", "MERLIN_UNSEEN_BUNDLE"):
        if location := os.environ.get(variable):
            manifest = Path(location) / "bundle.json"
            if manifest.is_file():
                held_out.add(sha256_file(manifest))
                reserved_inputs.update(tuple(row) for row in phase_inputs(load_bundle(location)).values() if row)

    def check_source(digest, inputs):
        if (not is_sha256(digest) or not isinstance(inputs, dict) or not inputs
                or any(not isinstance(row, list) or not all(map(is_sha256, row)) for row in inputs.values())):
            raise ValueError("development sampling requires phase input hashes")
        if digest in held_out or any(tuple(row) in reserved_inputs for row in inputs.values()):
            raise ValueError("a held-out bundle cannot supply development sampling patterns")

    if not receipt:
        sources = paths.split(os.pathsep) if paths else [development]
        captures = []
        for source in dict.fromkeys(Path(p).resolve() for p in sources):
            bundle = load_bundle(source)
            inputs = phase_inputs(bundle)
            check_source(sha256_file(source / "bundle.json"), inputs)
            if not paths and bundle.workload not in {w.get("capture") for w in design.application.get("workloads", ())}:
                return None
            captures.append(capture_profile(design, bundle, inputs=inputs))
        return summarize(design, captures)
    profile = json.loads(Path(receipt).read_text())
    if profile.get("schema") != "merlin.testgen.family-profile.v1" or profile.get("design_sha256") != design.sha256:
        raise ValueError("workload profile differs from the grading design")
    for capture in profile["captures"]:
        check_source(capture["bundle_sha256"], capture.get("phase_input_sha256s"))
        if not all(phase["capture_phase"] in capture["phase_input_sha256s"] for phase in capture["phases"]):
            raise ValueError("missing input hashes for a sampled phase")
    if profile != summarize(design, profile["captures"]):
        raise ValueError("family profile counts differ from its phase observations")
    return profile
