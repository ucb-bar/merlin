"""Count, per instruction form, which declared compute equations the commands of a lifted program ran.

One source site may issue many times. Joining on the full static signature
establishes candidate coverage only, never site attribution or execution.
"""

from collections import Counter
from hashlib import sha256

from merlin.common.digest import canonical_sha256

_FIELDS = ("mapping", "operation", "equation_sha256")


def _key(row):
    return tuple(row.get(k) for k in _FIELDS)


def _declarations(rows, observed, complete):
    """Do not use the expected mapping to disambiguate an observed instruction."""
    sites = {}
    for row in rows:
        site = row.get("site")
        if (type(site) not in (str, int) or site == ""
                or not all(isinstance(x, str) and x for x in _key(row))):
            raise ValueError("expected an indexed source site, mapping, operation and equation digest")
        sites.setdefault(site, set()).add(_key(row))
    return [
        {"site": site, "status": "ambiguous_declaration" if len(keys) != 1 else
         "inconclusive" if not complete else "candidate_observed" if keys <= observed.keys() else "absent",
         "candidates": [{**dict(zip(_FIELDS, key, strict=True)), "first_event": observed.get(key)}
                        for key in sorted(keys)]}
        for site, keys in sites.items()
    ]


def project(spec, events, *, complete, declared=()):
    """Use only the spec snapshot bound to this lift. Count dynamic issues by ISA form."""
    instructions = spec.get("semantics", {}).get("instructions", {})
    forms = {k: form for k, form in instructions.items()
             if any("equation_sha256" in row for row in form.get("numerical_candidates", ()))}
    if not forms and not declared:
        return None
    names = {key.partition(".")[0] for key in forms}
    observations, observed, order = {}, {}, sha256()
    for event in events:
        name = spec.get("names", {}).get(event["name"], event["name"])
        if name not in names:
            continue
        key = f"{name}.{event['form']}" if event.get("form") else name
        if key in instructions and key not in forms:
            continue  # A different, known payload of this instruction.
        if key not in observations:
            form = forms.get(key, {})
            candidates = form.get("numerical_candidates", ())
            if not form or form.get("availability") != "available":
                status = "unresolved_form"
            elif len(candidates) != 1:
                status = "ambiguous_form"
            elif not {"input_shapes", "output_shape", "input_policies", "numerical_policy", *_FIELDS} <= candidates[0].keys():
                status = "incomplete_signature"
            else:
                status = "unique_candidate"
                observed.setdefault(_key(candidates[0]), event["seq"])
            observations[key] = {"form": key, "status": status, "first_event": event["seq"],
                                 "pc": event.get("pc"), "count": 0, "candidates": list(candidates)}
        row = observations[key]
        row["count"] += 1
        if row["status"] == "unique_candidate":
            order.update(row["candidates"][0]["equation_sha256"].encode("ascii") + b"\n")
    resolved = complete and bool(forms) and all(r["status"] == "unique_candidate" for r in observations.values())
    return {"scope": "indexed_form_candidates", "equivalence": "unverified",
            "status": "inconclusive" if not resolved else "observed" if observations else "no_indexed_issue",
            "forms": list(observations.values()), "order_sha256": order.hexdigest() if resolved and observed else None,
            "declarations": _declarations(declared, observed, resolved)}


def compare(left, right):
    """Compare equation identities and multiplicities independently of mnemonic, PC and mapping spelling."""
    if not all(row and row["status"] == "observed" for row in (left, right)):
        return {"status": "inconclusive", "equivalence": "unverified"}

    statuses = {d["status"] for row in (left, right) for d in row["declarations"]}
    if statuses - {"absent", "candidate_observed"}:
        return {"status": "inconclusive", "equivalence": "unverified"}

    def counts(projection, fields):
        totals = Counter()
        for form in projection["forms"]:
            candidate, = form["candidates"]
            totals[canonical_sha256([candidate[k] for k in fields])] += form["count"]
        return totals

    axes = {"operation": ("operation",), "shape": ("input_shapes", "output_shape"),
            "policy": ("input_policies", "numerical_policy"), "equation": ("equation_sha256",)}
    differences = [axis for axis, fields in axes.items() if counts(left, fields) != counts(right, fields)]
    status = "different_candidates" if differences else "same_candidates"
    return {"status": "declaration_disagreement" if "absent" in statuses else status,
            "different_multisets": differences, "same_order": left["order_sha256"] == right["order_sha256"],
            "equivalence": "unverified"}


def declarations(design, report, selected):
    """Bind explicit (source site, mapping, term) choices to a trusted discovery report.

    Pass the result as compiler.math_matches when projecting an issued stream.
    The compiler owns these choices. Alternative matches are not observations.
    """
    from merlin.contracts.isa.policy import forbidden
    from merlin.contracts.kernels import identity, kernels

    if (report.get("schema") != "merlin.indexed_equivalence.v1"
            or report.get("design_sha256") != design.sha256 or not report.get("complete")):
        raise ValueError("expected a complete search for the current design")
    bindings = {k.name: k for k in kernels(design)}
    blocked = set(forbidden(design))
    alternatives = {(m["site"], m["mapping"], m["term"]): m for m in report["matches"]}
    rows = {}
    for site, mapping, term in selected:
        match = alternatives.get((site, mapping, term))
        binding = bindings.get(mapping)
        if (site in rows or type(term) is not int or match is None or binding is None
                or binding.instruction.partition(".")[0] in blocked
                or binding.instruction != match["instruction"]
                or _key(match) != (mapping, binding.equation.op, identity(binding.equation))):
            raise ValueError("expected one eligible indexed match per selected site")
        rows[site] = dict(match)
    return list(rows.values())


def plan_declarations(design, report, plan_id):
    """Resolve the compiler's explicit choice of a serial cover from a trusted search."""
    extraction = report.get("extraction", {})
    if not extraction.get("complete"):
        raise ValueError("expected completed extraction")
    plans = [p for p in extraction["frontier"] if p["id"] == plan_id]
    if len(plans) != 1:
        raise ValueError("expected one indexed cover")
    groups = plans[0]["groups"]
    if canonical_sha256([design.sha256, report["source_equations"], groups]) != plan_id:
        raise ValueError("indexed cover changed")
    selected = [choice for group in groups
                for choice in zip(group["sites"], group["mappings"], group["terms"], strict=True)]
    return declarations(design, report, selected)
