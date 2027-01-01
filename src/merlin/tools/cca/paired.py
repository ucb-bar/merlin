"""Check a before-and-after pair of compilations of one program and record what the optimization changed."""
import json
from pathlib import Path

from merlin.common.digest import canonical_sha256
from merlin.contracts import load_design
from merlin.tools.cca import api


def _check(ok, detail):
    if not ok:
        raise ValueError(f"CCA pair requires {detail}")


def _publish(out, mechanism, **evidence):
    report = {"schema": "merlin.cca_pair.v1", "mechanism": mechanism, **evidence}
    report["citation"] = canonical_sha256(report)
    (out / "pair.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def verify(*, target, facts, **options):
    from .lifting import load_target

    binding = load_target(Path(target), Path(facts))
    if "root" in options:
        from .rolling import rolling

        return rolling(target=target, facts=facts, **options)
    spec = binding.spec or {}
    if "emitter" in options and spec.get("word_image"):
        return _dma(target=target, facts=facts, **options)
    if "publication" in options and spec.get("block_object"):
        return _residency(target=target, facts=facts, **options)
    raise ValueError("target does not declare a paired verifier")


def _dma(*, before, after, target, facts, emitter, out):
    """Check actual re-emissions of the mandatory and optimized connected schedules."""
    arms = []
    for label, root in zip(("before", "after"), (before, after), strict=True):
        directory = root / "compiled"
        lift = api.lift(target=target, facts=facts, image=directory / "program.bin", compile_dir=directory,
                        image_emitter=emitter, image_run=root / "run-0", out=out / label, html=False)
        bound = lift["compiler"]
        arms.append({k: bound.get(k) for k in ("binary_sha256", "isa_sha256", "emitter_sha256",
                    "published_emitter_sha256", "word_map_sha256", "timing", "timeline", "declared_pipeline")})
    a, b = arms
    _check(a["declared_pipeline"] == "mandatory" and b["declared_pipeline"] == "optimized"
           and a["emitter_sha256"] == b["emitter_sha256"]
           and all(a["timing"][k] == b["timing"][k] for k in ("provider", "scope", "assumptions")),
           "the same revalidation emitter and timing contract")
    pair = api.analyze(out / "before", out / "comparison", expert=out / "after")
    delta = pair.get("dma_schedule") or {}
    _check(pair["contract_comparison"] == "matching_checked_schedules"
           and delta.get("relation") == "reordered_dma_requests" and delta["same_logical_dma_multiset"]
           and delta["paired_timing"]["matched"]
           and all(not pair[k]["barriers"] for k in ("candidate", "expert")),
           "a reordered logical DMA multiset on the same checked workload and simulation")
    return _publish(out, "communication.dma_order", admission="revalidated physical schedules and word maps",
                    emitted_effect=delta, before=a, after=b, numerics="connected outputs and guards checked",
                    timing=delta["paired_timing"], limitation="the pair may include other scheduling changes")


def _residency(*, publication, before, after, target, facts, before_trace, after_trace, out):
    """Compare a reload control with resident assembly, binding both to a checked publication."""
    from .block_object import verify_arm

    reference = api.lift(elf=publication / "declared-layout.elf", target=target, facts=facts, compile_dir=publication,
                         entry="main", out=out / "reference", html=False, write_cursors_at_origin=True)
    design = load_design(Path(reference["target"]["spec"]["path"]))

    def check_arm(folder, trace, kind, label):
        from .block_scaled import analyze

        lift = api.lift(elf=folder / "pair.elf", target=target, facts=facts, out=out / label, html=False,
                        entry="main", write_cursors_at_origin=True)
        status = lift["status"]
        _check(status["reason"] == "returned from the entry" and not status["assumptions"]
               and not status["truncated"] and not status["external_calls"]
               and set(status["skipped_calls"]) <= {"printf"}, "complete command execution")
        graph = analyze(lift)
        _check(graph and graph["coverage"] == "declared_path" and len(graph["witnesses"]) == 1
               and graph["witnesses"][0]["kind"] == kind, f"a checked {kind} edge")
        witness, = graph["witnesses"]
        checked = verify_arm(folder, publication, design, trace, lift, graph)
        return dict(elf_sha256=lift["program"]["sha256"], trace_sha256=trace, witness=witness,
                    commands=checked["commands"], outputs=checked["outputs"])

    a = check_arm(before, before_trace, "requant_scale_reload", "before")
    b = check_arm(after, after_trace, "resident_requantization", "after")
    _check(a["outputs"] == b["outputs"] == reference["compiler"]["trace_outputs"]
           and a["commands"] == b["commands"] + 2
           and all(a["witness"][k] == b["witness"][k] for k in
                   ("producer", "scale_bytes", "scratchpad_rows", "scale_half", "shape")), "matched residency pair")
    return _publish(out, "storage.resident_requantization", admission="physical command projection and completion checks",
                    write_cursors_at_origin=reference["program"].get("write_cursors_at_origin", []),
                    contract=reference["compiler"]["contract"], before=a, after=b,
                    emitted_effect={"reload_bytes_removed": a["witness"]["scale_bytes"], "fences_removed": 1},
                    numerics={"golden_bytes_per_arm": sum(v["bytes"] for v in a["outputs"].values())},
                    timing=None, limitation="assembly variants, no compiler pass attribution or RTL capacity claim")
