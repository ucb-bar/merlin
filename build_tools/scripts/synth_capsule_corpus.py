#!/usr/bin/env python3
"""Synthesize a target's capsule-profile entries from its DERIVED conformance requirement.

The corpus pipeline derives every per-capsule field already; what was hand-written was WHICH capsules
exist -- roughly 180 entries across six profiles, and the one input a new target's owner cannot
reasonably be asked to produce. This closes the loop: requirement in, entries out, in the shape
``generate_corpus.py`` already consumes.

Generation creates a versioned artifact, never overwrites the experiment's declared
``synth_profile`` reference. Review the result before selecting it as a new experiment input.
``--check`` compares fresh derivation with the declared reference without modifying either.
Existing references may include reviewed manual policy overrides; drift is not permission
to discard them.

Modes, mirroring the sibling gates in this directory:

  --target NAME   synthesize one target (repeatable); default: every target with a conformance spec
  --conformance-spec PATH  explicit newly derived requirement (one target only)
  --software-spec PATH    authored numerical/operation semantics (otherwise the recipe reference)
  --evidence-input PATH   exact exported Phase 0 evidence; no live facts refresh
  --rtl-facts PATH        explicit extracted facts for a fresh diagnostic evidence selection
  --write         create a versioned synthesis artifact under out/artifacts/verification/<target>/
  --check         re-derive and diff against the tracked file; non-zero on drift
  --json          machine-readable
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
# Source-checkout bootstrap for core; optional Phase 0 is an installed distribution.
for _p in (_HERE.parents[2] / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from merlin_experiments.phase0.declarations import all_declarations, for_target  # noqa: E402
from merlin_experiments.phase0.synthesis_policy import apply_model_gates  # noqa: E402

from merlin.targetgen.corpora import conformance_reference, conformance_reference_dir  # noqa: E402
from merlin.targetgen.corpus_synth import SynthesisError, synthesize  # noqa: E402

_HEADER = (
    "# DERIVED — regenerate with:\n"
    "#   build_tools/scripts/synth_capsule_corpus.py --target {target}{spec_arg} --write\n"
    "# Do not hand-edit. These entries exist because the target's own conformance requirement asks for\n"
    "# them: each carries the cell it was synthesized for in `source_reference`. Editing one here is a\n"
    "# claim the requirement does not make, and the next regeneration discards it.\n"
)


def _targets(explicit: list[str]) -> list[str]:
    if explicit:
        return explicit
    root = conformance_reference_dir()
    return sorted(item.target for item in all_declarations() if (root / f"{item.target}.yaml").is_file())


def _workload_spec(target: str) -> dict:
    """The declared workload spec for ``target``, or an empty one.

    Absent is not an error: a target that declares no preference simply gets no tie-break, and the
    requirement alone still determines the corpus.
    """
    from merlin.targetgen.target_experiment import load_target_experiment

    desc = for_target(target).descriptor
    return dict(getattr(load_target_experiment(desc), "workload_spec", None) or {})


def _gradeable_candidates(entries: list[dict]) -> list[dict]:
    """Entries a GOLDEN ENGINE grades, i.e. the op-level ones.

    A model capsule carries no `op`: its program is the derived micro model and its verdict comes from
    the whole-model path, not from an engine selected by dtype. Asking the golden question of it raises
    on the missing key, which reads as "gradeability could not be decided" for the whole target and
    blocks a synthesis that is fine.
    """
    return [e for e in entries if e.get("op")]


def _software_cell_conflicts(requirement: dict, software_spec: dict) -> list[str]:
    """Reject accelerator cells the selected software contract explicitly refuses.

    A retained conformance requirement may have been derived against a different
    capability declaration. Missing shape evidence remains unknown here; the
    check only blocks a family/dtype pair that the selected spec says is unsupported.
    """
    from merlin.targetgen.software_spec import admit_operation

    conflicts = []
    for cell in requirement.get("cells") or []:
        family, dtype = cell.get("family"), cell.get("dtype")
        if not isinstance(family, str) or not isinstance(dtype, str):
            continue
        decision = admit_operation(software_spec, family, {"family": family, "operand_dtype": dtype}, "accelerator")
        if decision["status"] == "unsupported":
            conflicts.append(str(cell.get("cell") or f"{family}/{dtype}"))
    return sorted(set(conflicts))


def _ungradeable(entries: list[dict], target: str, *, binding=None) -> list[dict]:
    """Entries whose (op, dtype) pair no golden engine can grade -- reported, never written.

    ⚠️ AN OP BEING MATERIALIZABLE IS NOT THE SAME AS BEING GRADEABLE. `corpus_synth` chooses the
    cheapest op that exercises a family and can be WRITTEN, which is the right question for a builder
    and the wrong one for a golden: the engine is picked by the entry's DTYPE, and each engine covers a
    different op set. Two measured cases, both of which crashed inside the writer rather than being
    reported here:

      * radiance's `attention` cells resolve to `attention_mx`, whose golden exists only in the
        block-scaled engine, while the cells are fp16/bf16/f32 -- so the SIMT engine raised
        "no SIMT golden for op 'attention_mx'".
      * a body-only op at a non-float dtype needs a `quant_scheme` (a weight-only capture emits a float
        matmul, which cannot grade an integer datapath), and without one the generator refuses it.

    The check lives here rather than in `corpus_synth` because which engine grades which op is the
    GENERATOR's knowledge; importing it into the synthesizer would make a pure module depend on the
    thing that consumes it. Reported as a cell that could not be expressed, with the reason, so the
    requirement shows an honest hole instead of a corpus that fails to build.
    """
    from merlin.targetgen import corpus_spec as CS

    out = []
    binding = (binding if binding is not None else _binding(target)) if entries else None
    for entry in entries:
        regime, _ = CS.entry_binding(entry, binding)
        source = entry.get("source")
        why = None
        if (
            source == "pytorch"
            and regime != "simt"
            and not entry.get("quant_scheme")
            and not (
                entry.get("capture_op") == "int_matmul"
                and (entry.get("application_signature_match") or {}).get("source_quantization")
                == "int8_dyn_act_int8_weight"
            )
        ):
            why = (
                f"a pytorch-sourced capsule needs a float dtype or a declared quant_scheme; this "
                f"cell is {entry.get('operand_dtype')!r} (regime {regime!r})"
            )
        elif source is None and regime == "simt" and entry["op"] in _MX_ONLY_GOLDEN:
            why = (
                f"{entry['op']!r} has a golden only in the block-scaled engine, and this cell is "
                f"{entry.get('operand_dtype')!r} (regime {regime!r})"
            )
        if why:
            out.append(
                {
                    "name": entry["name"],
                    "op": entry["op"],
                    "dtype": entry.get("operand_dtype"),
                    "regime": regime,
                    "reason": why,
                }
            )
    return out


#: Ops whose golden exists ONLY in the block-scaled engine. Read from the engine's own dispatch rather
#: than guessed: `generate_corpus._simt_golden` and `_float_golden` raise by name for these, and the
#: block-scaled path is the only one that implements them.
#:
#: `gemv_batched` LEFT this set when the integer, specir and SIMT engines each grew a batched branch --
#: a batched contraction is B independent ones and every engine already knew how to do one. While it
#: was here, the seven batched regions radiance's own requirement asks for were dropped by this filter
#: and, because the drop was recorded into a key the profile writer never emitted, they vanished from
#: the tracked artifact entirely: required, counted in `n_entries`, and present nowhere.
_MX_ONLY_GOLDEN = frozenset({"attention_mx"})


def _binding(target: str, *, software_spec: Path | None = None, evidence=None):
    from merlin_experiments.phase0 import profiles

    from merlin.targetgen import corpus_spec as CSPEC
    from merlin.targetgen.target_experiment import load_target_experiment

    declaration = for_target(target)
    inputs = declaration.profile_inputs()
    # The output being regenerated cannot depend on a previously selected sidecar.
    inputs["synth_profile"] = None
    if software_spec is not None:
        inputs["software_spec"] = software_spec
    prof = profiles.load_profile(
        declaration.profile, include_holdouts=False, descriptor=declaration.descriptor, **inputs
    )
    te = load_target_experiment(declaration.descriptor)
    selected = (
        {
            "contract": evidence.contract,
            "facts": evidence.loaded_facts,
            "taxonomy": evidence.isa_taxonomy,
            "software_spec": evidence.software_spec or {},
        }
        if evidence is not None
        else {}
    )
    return CSPEC.derive_binding(te, prof.get("datapath") or {}, **selected)


def synth_for(
    target: str,
    *,
    conformance_spec: Path | None = None,
    software_spec: Path | None = None,
    evidence_input: Path | None = None,
    rtl_facts: Path | None = None,
) -> dict:
    import yaml
    from merlin_experiments.phase0.profiles import selected_software_spec_path, synthesis_input_identity

    declaration = for_target(target)
    try:
        selected_spec = selected_software_spec_path(declaration.recipe, software_spec)
        evidence = None
        if evidence_input is not None:
            from merlin_experiments.phase0.evidence import load_exported_evidence

            evidence = load_exported_evidence(evidence_input)
            if evidence.target != declaration.target:
                raise ValueError("selected hardware evidence names a different target")
            if selected_spec is not None:
                from merlin.targetgen.software_spec import load_software_spec

                if load_software_spec(selected_spec, target=declaration.target) != evidence.software_spec:
                    raise ValueError("selected software spec differs from captured hardware evidence")
        elif selected_spec is not None or rtl_facts is not None:
            from merlin_experiments.phase0.evidence import select_evidence

            evidence = select_evidence(
                declaration.target,
                descriptor=declaration.descriptor,
                software_spec=selected_spec,
                facts_path=rtl_facts,
            )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return {"target": target, "status": "invalid_synthesis_inputs", "detail": str(exc)}
    spec_path = conformance_spec or declaration.conformance_spec or conformance_reference(declaration.target)
    if not spec_path.is_file():
        return {
            "target": target,
            "status": "no_conformance_spec",
            "detail": f"no derived requirement at {spec_path}; write one with "
            f"check_conformance_coverage.py --target {target} --write",
        }
    doc = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    if selected_spec is not None:
        from merlin.targetgen.software_spec import load_software_spec

        conflicts = _software_cell_conflicts(
            doc, evidence.software_spec if evidence is not None else load_software_spec(selected_spec, target=target)
        )
        if conflicts:
            return {
                "target": target,
                "status": "invalid_synthesis_inputs",
                "detail": "conformance accelerator cells conflict with the selected software spec: "
                + ", ".join(conflicts),
            }
    workload_spec = _workload_spec(target) or {}
    applications = workload_spec.get("applications") or {}
    demands = doc.get("application_demands") or {}
    incomplete_applications = bool(applications and demands.get("status") != "inventoried")
    inventory = None
    if demands.get("sidecar"):
        sidecar = str(demands["sidecar"])
        if Path(sidecar).name != sidecar:
            return {
                "target": target,
                "status": "invalid_synthesis_inputs",
                "detail": "application sidecar must be adjacent to the selected conformance spec",
            }
        sidecar_path = spec_path.with_name(sidecar)
        try:
            inventory = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return {
                "target": target,
                "status": "invalid_synthesis_inputs",
                "detail": f"cannot read application sidecar {sidecar_path}: {exc}",
            }
    try:
        out = synthesize(doc, workload_spec=workload_spec, application_inventory=inventory)
    except SynthesisError as exc:
        return {"target": target, "status": "unsynthesizable", "detail": str(exc)}
    if incomplete_applications:
        return {
            "target": target,
            "status": "incomplete_application_inventory",
            "detail": (
                "selected requirement does not inventory every declared application operation; "
                "diagnostic plan only, not selectable for verified execution"
            ),
            **out,
        }
    plan = (out.get("provenance") or {}).get("application_operation_plan") or {}
    if applications and plan.get("status") != "obligations_pending":
        return {
            "target": target,
            "status": "unresolved_application_operations",
            "detail": (
                "application demand has unclassified operations, missing exact writers, or an incomplete "
                "projection; diagnostic plan only, not a selectable Phase 0 corpus"
            ),
            **out,
        }

    try:
        entries = _gradeable_candidates(list(out.get("capsules") or ()))
        if selected_spec is not None or evidence is not None:
            binding = _binding(target, software_spec=selected_spec, evidence=evidence) if entries else None
            bad = _ungradeable(entries, target, binding=binding)
        else:
            bad = _ungradeable(entries, target)
    except Exception as exc:  # noqa: BLE001 -- cannot check is not "all fine"
        return {
            "target": target,
            "status": "ungradeable_unchecked",
            "detail": f"could not decide gradeability: {type(exc).__name__}: {exc}",
            **out,
        }
    if bad:
        keep = {b["name"] for b in bad}
        out["capsules"] = [e for e in out["capsules"] if e["name"] not in keep]
        out["ungradeable"] = bad
        # INTO THE PROVENANCE, which is the block `_render` actually writes. Recording the drop only on
        # the returned dict put it somewhere no tracked file carries: seven radiance entries were
        # required by the spec, counted by `n_entries`, removed here, and then absent from the profile
        # with nothing anywhere saying so. A hole this corpus reports by name everywhere else was the
        # one thing this path made invisible.
        prov = dict(out.get("provenance") or {})
        prov["ungradeable_entries"] = bad
        prov["ungradeable_note"] = (
            "entries the requirement asked for whose (op, dtype) no golden engine can grade. They are "
            "NOT in `capsules` below; adding a golden branch for the op in that dtype's engine is what "
            "closes them. `n_entries` counts what synthesis produced, `n_written` what survived this "
            "filter -- a difference between the two with an empty list here would be a silent drop"
        )
        prov["n_written"] = len(out["capsules"])
        out["provenance"] = prov
    try:
        out = apply_model_gates(out, declaration.recipe)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return {"target": target, "status": "invalid_synthesis_policy", "detail": str(exc)}
    try:
        out["provenance"]["selected_inputs"] = synthesis_input_identity(
            conformance_spec=spec_path,
            recipe=declaration.recipe,
            descriptor=declaration.descriptor,
            software_spec=selected_spec,
        )
        if selected_spec is not None:
            from merlin.targetgen.software_spec import software_spec_identity

            out["provenance"]["software_spec"] = software_spec_identity(selected_spec)
        if evidence is not None:
            import hashlib

            out["provenance"]["hardware_evidence"] = {
                "status": evidence.status,
                "raw_facts_sha256": evidence.raw_facts_sha256,
                "effective_views_sha256": hashlib.sha256(evidence.views_json).hexdigest(),
            }
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return {"target": target, "status": "invalid_synthesis_inputs", "detail": str(exc)}
    return {
        "target": target,
        "status": "ok",
        "source_conformance_spec": str(spec_path),
        **({"source_software_spec": str(selected_spec)} if selected_spec is not None else {}),
        **({"source_evidence_input": str(evidence_input)} if evidence_input is not None else {}),
        **({"source_rtl_facts": str(rtl_facts)} if rtl_facts is not None else {}),
        **out,
    }


def _render(target: str, res: dict) -> str:
    import yaml

    spec_arg = f" --conformance-spec {res['source_conformance_spec']}" if res.get("source_conformance_spec") else ""
    for field, option in (
        ("source_software_spec", "--software-spec"),
        ("source_evidence_input", "--evidence-input"),
        ("source_rtl_facts", "--rtl-facts"),
    ):
        if res.get(field):
            spec_arg += f" {option} {res[field]}"
    return _HEADER.format(target=target, spec_arg=spec_arg) + yaml.safe_dump(
        {"provenance": res["provenance"], "capsules": res["capsules"]}, sort_keys=False, width=100
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", action="append", default=[])
    ap.add_argument(
        "--conformance-spec",
        type=Path,
        help="explicit generated requirement to synthesize; required for a new verified selection",
    )
    ap.add_argument(
        "--software-spec", type=Path, help="explicit authored software spec; otherwise use the recipe declaration"
    )
    ap.add_argument("--evidence-input", type=Path, help="exact exported Phase 0 evidence selection")
    ap.add_argument("--rtl-facts", type=Path, help="explicit raw extracted facts when selecting fresh evidence")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    targets = _targets(a.target)
    if a.conformance_spec and len(targets) != 1:
        ap.error("--conformance-spec requires exactly one --target")
    if any((a.software_spec, a.evidence_input, a.rtl_facts)) and len(targets) != 1:
        ap.error("explicit software/hardware evidence requires exactly one --target")
    if a.evidence_input and a.rtl_facts:
        ap.error("--evidence-input and --rtl-facts are mutually exclusive selections")
    if not targets:
        print(
            "no --target given and no tracked conformance spec found; write one with "
            "check_conformance_coverage.py --target NAME --write",
            file=sys.stderr,
        )
        return 2

    selections = {
        name: getattr(a, name)
        for name in ("conformance_spec", "software_spec", "evidence_input", "rtl_facts")
        if getattr(a, name) is not None
    }
    results = [synth_for(t, **selections) for t in targets]

    rc = 0
    for res in results:
        target = res["target"]
        if res["status"] != "ok":
            if not a.json:
                print(f"== {target}: {res['status']} — {res.get('detail', '')}")
            # An unsynthesizable requirement is a FAILURE under --check: it means the requirement asks
            # for something no capsule can express, which is the state this whole loop exists to make
            # impossible to ship silently.
            rc = rc or (
                2
                if res["status"] in {"incomplete_application_inventory", "unresolved_application_operations"}
                else 1
                if res["status"].startswith("invalid_") or (a.check and res["status"] == "unsynthesizable")
                else 0
            )
            continue
        declaration = for_target(target)
        reference = declaration.synth_profile
        if a.check and reference is None:
            print(f"== {target}: no synth_profile reference declared by its experiment", file=sys.stderr)
            rc = 1
            continue
        text = _render(target, res)
        if a.write:
            from merlin.common.artifacts import new_product

            product = new_product(
                "verification",
                version=1,
                target=declaration.target,
                update_latest=False,
                sources=[
                    str(declaration.definition),
                    str(declaration.descriptor),
                    str(declaration.recipe),
                    str(
                        a.conformance_spec or declaration.conformance_spec or conformance_reference(declaration.target)
                    ),
                ]
                + [
                    str(res[field])
                    for field in ("source_software_spec", "source_evidence_input", "source_rtl_facts")
                    if res.get(field)
                ],
                notes="Phase 0 synthesized capsule entries; review before selecting as an experiment input",
            )
            out_path = product.add_artifact("synth.yaml")
            out_path.write_text(text, encoding="utf-8")
            product.write_manifest()
            res["output"] = str(out_path)
            if not a.json:
                print(
                    f"wrote {out_path} — {len(res['capsules'])} entry/entries from "
                    f"{res['provenance']['n_required_cells']} required cell(s)"
                )
        elif a.check:
            have = reference.read_text(encoding="utf-8") if reference.is_file() else ""
            if have != text:
                print(
                    f"== {target}: DRIFT — {reference} differs from a fresh derivation; "
                    "use --write to create a review artifact (the reference will not be overwritten)",
                    file=sys.stderr,
                )
                rc = 1
            elif not a.json:
                print(f"== {target}: ok ({len(res['capsules'])} entry/entries)")
        elif not a.json:
            print(
                f"== {target}: {len(res['capsules'])} entry/entries from "
                f"{res['provenance']['n_required_cells']} required cell(s)"
            )
            for e in res["capsules"]:
                # A whole-model entry names neither: its program is the model and its dtype is the
                # compile format the roster axis derived. Printing "-" says that, where indexing raised.
                print(f"     {e['name']:38s} op={str(e.get('op') or '-'):12s} dtype={e.get('operand_dtype') or '-'}")
    if a.json:
        print(json.dumps(results, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
