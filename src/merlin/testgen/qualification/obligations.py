"""Evidence per ISA form. A decoded example never certifies numerical or hardware execution."""

from collections import Counter

from merlin.contracts.isa.encoding import decode, decode_payload
from merlin.contracts.isa.host import HostMachine
from merlin.contracts.isa.policy import (
    ForbiddenInstruction,
    form_restrictions,
    require_form,
)
from merlin.tools.cca import riscv
from merlin.verification.command_stream import Abstained, Machine, Refuted

from .masks import qualify_masks
from .registers import qualify_registers
from .vectors import qualify_vectors
from .warp_fences import qualify_fences
from .warp_memory import qualify_accesses


def _scalar(profile, rule, samples):
    """Run the existing scalar interpreter on bounded single steps, without claiming a full control path."""
    if rule.get("isa") != "riscv":
        raise ValueError("no shared scalar interpreter")
    seen = Counter()
    for sample in samples:
        inst = riscv.decode(sample["word"], profile)
        if not inst or inst.kind == "other" or inst.name != rule["operation"]:
            raise ValueError("scalar decoder and declared operation disagree")
        state = riscv.State(profile)
        if inst.kind in ("load", "store"):
            # Aligned, in-range witnesses only. Other addresses can require target-specific wrapping.
            if inst.rs1:
                state.regs[inst.rs1] = (64 - inst.imm) & profile.mask
            elif not 0 <= inst.imm < 128 or inst.imm % 4:
                continue
            state.image = [(0, bytes(range(128)), 128)]
        step = riscv.execute(state, 256, inst)
        if step.unknown_branch or step.unknown_jump:
            raise ValueError("unresolved scalar control transfer")
        seen[inst.kind] += 1
    if not seen:
        raise ValueError("no bounded scalar sample")
    return dict(seen)


def _unpack(isa, event):
    modes = isa["instructions"]
    name, fields = decode(modes, event["word"])
    mode = next(m for m in modes if m["id"] == name)
    if mode.get("payloads"):
        form, payloads = decode_payload(mode, event["registers"])
        name += "." + form
        fields = {k: v for group in payloads.values() for k, v in group.items()}
    return name, fields


def negatives(design, words, predicates):
    """Check the actual decoded form and exercise forbidden predicates through the command verifier."""
    rules = dict(form_restrictions(design))
    for key in rules:
        row = {"form": key, "kind": "admission", "status": "blocked"}
        if words[key]["status"] == "checked":
            decoded, _ = _unpack(design.isa, words[key]["samples"][0])
            if decoded == key:
                try:
                    require_form(rules, decoded)
                except ForbiddenInstruction as exc:
                    row.update(status="refused", reason=str(exc))
        yield row
    for rule in predicates:
        if rule["kind"] != "forbidden":
            continue
        row = {"form": rule["form"], "kind": "predicate", "index": rule["index"], "status": "blocked"}
        if rule["status"] == "matched":
            machine = Machine(design)
            *writers, issue = rule["events"]
            try:
                for event in writers:
                    machine.effects(*_unpack(design.isa, event))
                machine.effects(*_unpack(design.isa, issue))
            except Refuted as exc:
                if rule["reason"] in str(exc):
                    row.update(status="refused", reason=str(exc))
            except Abstained as exc:
                row["reason"] = str(exc)
        yield row


def evaluate(design, forms, words, controllers, guards, target=None, programs=None):
    stream = design.isa.get("stream", {})
    profile = target.machine if target else HostMachine(
        xlen=design.isa["xlen"], extensions="", delay_slots=stream.get("delay_slots", 0),
        pc_unit="word" if stream.get("redirect_offset_unit") == "instruction_word" else "byte")
    checks = list(negatives(design, words, guards))
    restricted = {row["form"] for row in checks if row["kind"] == "admission"}
    registers = qualify_registers(design)
    vectors = qualify_vectors(design)
    masks = qualify_masks(design)
    accesses = qualify_accesses(design)
    fences = qualify_fences(design)
    rows, totals = {}, {}
    for key, entry in forms.items():
        encoding = words[key]
        rejected = [c for c in checks if c["form"] == key]
        status = {
            "encoding": encoding["status"],
            "padding": "unclassified" if any(c.get("unclassified") for c in encoding.get("padding", {}).values())
            else encoding["status"],
            "admission": entry["availability"] if entry["availability"] != "available"
            else "forbidden" if key in restricted else "allowed",
            "negative": ("refused" if all(r["status"] == "refused" for r in rejected) else "blocked")
            if rejected else "not_applicable",
        }
        row = rows[key] = {"status": status, "gaps": []}
        if entry["availability"] == "available":
            ops = [out for case in entry["equations"] for out in case["outputs"]]
            action = entry["transition"]
            controller = controllers.get(action["owner"]) if action else None
            storage = entry.get("storage", {})
            setting = entry["effects"] == ["config"] or (action and action["action"] in ("configure", "wait"))
            if storage.get("unmodeled_registers"):
                row["missing_register_bindings"] = storage["unmodeled_registers"]
                if storage.get("missing_storage_facts"):
                    row["missing_storage_facts"] = storage["missing_storage_facts"]
            if storage.get("unmodeled_registers") or storage.get("unbounded"):
                placement = "partial"
            elif storage.get("local_reads") is not None:
                placement = "bound"
            elif storage.get("loop_equations") and storage["host_read_equation"] and storage["host_write_equation"]:
                placement = "host_only"
            elif setting:
                placement = "not_applicable"
            else:
                placement = "declared" if ops else "unresolved"
            status.update(
                dataflow="declared" if ops or setting or storage.get("loop_equations") else "unresolved",
                numerics="not_applicable" if setting else "declared" if ops and all(
                    eq.get("numerical") or all(o["operation"] for o in eq["outputs"]) for eq in entry["equations"])
                else "partial" if entry["numerical_candidates"] or any(o["identity"] for o in ops) else "unresolved",
                storage=placement,
                controller=controller["status"] if controller else "not_declared",
                execution="unmeasured",
            )
            if issue := entry.get("issue_effect"):
                status.update(dataflow="declared", numerics="not_applicable")
                if issue["kind"] in ("issue_gap", "clear_flag"):
                    status["storage"] = "not_applicable"
                if issue["kind"] in ("counter_access", "queue_vacancy", "translation_flush"):
                    status["storage"] = "control_state"
                    if issue["kind"] != "translation_flush":
                        row["observation"] = "requires_live_state"
                row["issue_effect"] = issue
            if key in masks or key in fences:
                control = fences[key] if key in fences else masks[key]
                row["fence_evidence" if key in fences else "mask_evidence"] = control
                if control["status"] == "checked_cpu":
                    status.update(dataflow="interpreted", numerics="not_applicable",
                                  storage="interpreter", controller="interpreted")
                else:
                    status["controller"] = "blocked"
            if key in vectors:
                row["vector_evidence"] = vectors[key]
                if vectors[key]["status"] == "checked_cpu":
                    config = "vector_transfer" in entry or entry["vector_operation"]["kind"] == "set_length"
                    status.update(dataflow="interpreted", numerics="not_applicable" if config else "interpreter",
                                  storage="interpreter", controller="interpreted")
                elif vectors[key]["status"] == "partial":
                    status.update(dataflow="partial", numerics="partial", storage="partial", controller="partial")
                else:
                    status["dataflow"] = "blocked"
            if key in accesses:
                row["lane_transfer"] = accesses[key]
                if accesses[key]["status"] == "checked_cpu":
                    status.update(dataflow="interpreted", numerics="not_applicable", storage="interpreter")
                else:
                    status["dataflow"] = "blocked"
            if key in registers:
                row["register_evidence"] = registers[key]
                if registers[key]["status"] == "checked_cpu":
                    status.update(dataflow="interpreted", numerics="interpreter", storage="interpreter")
                else:
                    status["dataflow"] = "blocked"
            if entry["scalar"]:
                try:
                    row["scalar_steps"] = _scalar(profile, entry["scalar"], encoding["samples"])
                    status.update(dataflow="interpreted", numerics="interpreter", storage="interpreter")
                except ValueError as error:
                    row["scalar_error"] = str(error)
                    status["dataflow"] = "blocked"
            if action and action["action"] == "launch":
                status["expansion"] = "declared" if storage.get("loop_equations") else "unresolved"
                if expansion := entry.get("expansion"):
                    stages = expansion["stages"]
                    row["child_equations"] = {cmd: stage["status"] for cmd, stage in stages.items()}
                    status["child_equations"] = ("linked" if all(s["status"] == "linked" for s in stages.values())
                                                  else "partial")
                    # A known child product still leaves launch-specific fields and rounding unresolved.
                    products = {op for cmd in expansion["product_order"] for op in stages[cmd]["operations"]}
                    if status["numerics"] == "unresolved" and products - {"config"}:
                        status["numerics"] = "partial"
            if modes := entry.get("reduction_modes"):
                row["reduction_modes"] = modes
                if (all(c["products"] for c in modes["cases"]) and modes["scope"] == "product_and_readout"
                        and status.get("child_equations") == "linked"):
                    status["numerics"] = "conditional"
            if programs:
                cases = [{"case": c["case"], "operation": c["operation"], "prediction": c["prediction"],
                          "device": c["device"], **({"omission": c["omission"]} if "omission" in c else {})}
                         for c in programs["cases"] if c["form"] == key]
                if cases:
                    row["programs"] = cases
                    predictions = {c["prediction"] for c in cases}
                    status["prediction"] = next(iter(predictions)) if len(predictions) == 1 else "partial"
                    if "omissions" in programs:
                        omissions = {c["omission"] for c in cases}
                        status["omission"] = ("failed" if "failed" in omissions else
                                              next(iter(omissions)) if len(omissions) == 1 else "partial")
                    devices = {c["device"] for c in cases}
                    status["execution"] = ("failed" if "failed" in devices else
                                           next(iter(devices)) if len(devices) == 1 else "partial")
        for facet, value in status.items():
            totals.setdefault(facet, Counter())[value] += 1
            if value in ("unresolved", "partial", "blocked", "unclassified", "failed", "unobservable", "known_bytes_matched"):
                row["gaps"].append(facet)
    return {"forms": rows, "totals": {k: dict(v) for k, v in totals.items()}, "negative_controls": checks,
            "design_sha256": design.sha256, "facts_sha256": target.facts_sha256 if target else None,
            "engine": programs["engine"] if programs else None}
