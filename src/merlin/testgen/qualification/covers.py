"""Check individual dispatch substitutions against the same captured inputs before ranking."""

from copy import deepcopy

from merlin.common.digest import sha256_text
from merlin.compiler.pipeline import load_plan, lower
from merlin.oot.repository.forms import forms_of
from merlin.verification import reference


def search_options(options):
    plan = deepcopy(load_plan(options.get("plan")))
    automatic = plan["placement"].setdefault("automatic", {})
    if not isinstance(automatic, dict) or automatic.keys() & {"selections", "covers", "fusion", "tile_reuse"}:
        raise ValueError("cover enumeration requires an unpinned automatic placement")
    return {**options, "plan": plan}


def _score(search):
    selected = set(search["selected"])
    widths = [len(r["sites"]) for r in search["alternatives"] if r["id"] in selected and r["unit"] != "host"]
    return {"device_sites": sum(widths), "dispatches": len(widths)}


def enumerate_covers(single, design, options, baseline, backend, budget, folder):
    """One substitution at a time. Rank by coverage and grouping, never by guessed latency."""
    search = baseline.dispatch_search
    if not search or search["selected"] != search["baseline"]:
        raise ValueError("expected baseline dispatch search")
    trials, legal = [], {}
    key = search["program_key"]
    candidates = [(c["sites"][0], option) for c in search["components"] for option in c["options"]
                  if option != c["baseline"]]
    for site, choice in candidates[:budget]:
        plan = deepcopy(options["plan"])
        plan["placement"]["automatic"]["covers"] = {key: {site: choice}}
        trial = {"site": site, "option": choice}
        trials.append(trial)
        try:
            result, = lower(single, [design], **{**options, "plan": plan})
            forms = forms_of(result.text)
            trial["forms"] = [row["form"] for row in forms]
            if backend:
                backend.check(forms)
            check = result.record["check"]["final"]
            if not check["ok"] or not all(check.get("cpu_golden_bit_exact", ())):
                raise ValueError("failed independent final output check")
            if result.text == baseline.text:
                raise ValueError("unchanged interface")
        except (ValueError, reference.ReferenceError, NotImplementedError) as error:
            trial["refusal"] = str(error)
            continue
        digest = sha256_text(result.text)
        trial.update(interface_sha256=digest, check=check, **_score(result.dispatch_search))
        legal[digest] = trial
        (folder / f"{digest}.mlir").write_text(result.text)
    ranking = sorted(legal, key=lambda d: (-legal[d]["device_sites"], legal[d]["dispatches"], d))
    return {"program_key": key, "baseline": _score(search), "trials": trials, "ranked_alternatives": ranking,
            "remaining": len(candidates) - len(trials),
            "complete_for_candidates": all(c["complete_for_candidates"] for c in search["components"])}
