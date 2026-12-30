"""Evaluator-side qualification of a cited single-dispatch dense optimization.

The broker log and grade JSON are evaluator inputs. Never execute a checker,
design, or driver selected by an author artifact. Resolve the transformation
from the installed catalog and reconstruct both lifted streams from the ELFs.
"""

import json
from pathlib import Path

from merlin import library
from merlin.common.digest import is_sha256, sha256_bytes, sha256_file, sha256_text
from merlin.contracts import load_design
from merlin.oot.grading.measurement import counter_scope, genuine_cycles
from merlin.runtime.rolling import EVIDENCE, SCOPE
from merlin.tools.cca import api, citations, compiler
from merlin.tools.cca.analysis import analyze


def _need(condition, reason):
    if not condition:
        raise ValueError(f"CCA qualification requires {reason}")


def _one(rows):
    _need(isinstance(rows, list) and len(rows) == 1, "one dense case, invocation and counter window")
    return rows[0]


def _grade(grade_file, directory, lifted):
    data = Path(grade_file).read_bytes()
    grade = json.loads(data)
    elf = lifted["program"]["sha256"]
    metrics = grade["metrics"]
    program = _one(grade["programs"])
    case = program["name"]
    profile = metrics["profile_by_program"][case]
    invocation = profile["executed_command_schedule"]
    build = metrics["engine_build"]
    _need(grade["passed"] is True and _one(grade["checks"])["passed"] is True
          and _one(grade["checks"])["name"] == case and _one(grade["artifacts"])["sha256"] == elf
          and program["family"] == "dense" and program["harness"] == "word_poison"
          and is_sha256(program["sha256"]) and is_sha256(grade["panel_sha256"])
          and metrics["engine"] == "spike-timing" and metrics["fidelity"] == "cycle-approx"
          and build["pinned"] is True and build["state"] == "match", "a pinned, exact dense grade of this ELF")
    issued = _one(invocation["invocations"])
    execution = (directory / "compile/executed-command-schedule.json").read_bytes()
    _need(invocation == json.loads(execution) and invocation["exact_match"] is True
          and invocation["elf_sha256"] == elf and invocation["commands_sha256"] == lifted["compiler"]["commands_sha256"]
          and issued["symbol"] == lifted["program"]["entry"]
          and sum(issued["commands"].values()) == len(lifted["events"]), "the graded executed schedule of this ELF")
    timing = _timing(directory, metrics, program, grade["panel_sha256"], elf)
    return {"elf_sha256": elf, "grade_sha256": sha256_bytes(data), "execution_sha256": sha256_bytes(execution),
            **timing}


def _timing(directory, metrics, program, panel_sha256, elf):
    case = program["name"]
    profile = metrics["profile_by_program"][case]
    build = metrics["engine_build"]
    raw = (directory / "spike-timing.json").read_bytes()
    timing = json.loads(raw)
    window = _one(timing["counter_windows"])
    scope = counter_scope(timing)
    cycles = timing["estimated_cycles"]
    state = timing["memory_initial_state"]
    _need(scope and scope["elf_sha256"] == scope["input_sha256"] == timing["elf_sha256"] == elf
          and scope == json.loads((directory / SCOPE).read_bytes())
          and scope["evidence_sha256"] == sha256_file(directory / EVIDENCE)
          and set(timing["loaded_library_sha256"]) == {build["sha256"]["extension"], build["sha256"]["provider"]}
          and scope["scope_sha256"] == timing["scope_sha256"] and is_sha256(timing["scope_sha256"])
          and timing["model_sha256"] == profile["model_sha256"] == build["sha256"]["model"]
          and timing["execution_completed"] is True and timing["functional_status"] == "PASS"
          and timing["timing_complete"] is True and profile["timing_complete"] is True
          and genuine_cycles(cycles) and cycles == window["estimated_cycles"] == profile["estimated_cycles"]
          == metrics["cycles_by_program"][case] and state["status"] == "applied" and state["resident_lines"] == 0,
          "complete whole-call timing bound to this executable and grade")
    capture = directory / "capture.bin"
    assembly = (directory / "capture.S").read_text()
    path = f'.incbin "{capture.resolve()}"'
    _need(assembly.count(path) == assembly.count(".incbin") > 0, "harness data from the selected capture")
    domain = {"capture_layout_sha256": sha256_text(assembly.replace(path, '.incbin "capture.bin"')),
              "program": program, "panel_sha256": panel_sha256, "engine": build["sha256"],
              "memory_initial_state": state, **{k: timing[k] for k in
              ("scope_sha256", "model_sha256", "device_sha256", "domain_sha256", "engine_qualification")},
              **{k: sha256_file(directory / k) for k in ("capture.bin", "harness.c")}}
    return {"timing_sha256": sha256_bytes(raw), "modeled_cycles": cycles, "domain": domain}


def _arm(directory, grade, target, facts, given, out, limit):
    directory = Path(directory)
    buffers = {row["register"]: (name, row["bytes"], row["address"])
               for name, row in given["buffers"].items()}
    lifted = api.lift(target=target, facts=facts, out=out, elf=directory / "forward.elf",
                      compile_dir=directory / "compile", entry=given["entry"],
                      buffers=buffers, max_events=limit, html=False)
    checked = lifted["compiler"]
    _need(checked["scope"] == "one_static_device_invocation" and checked["contract"]["operation"] == "matmul",
          "a checked single-product device invocation")
    evidence = analyze(lifted, schedule_only=True)
    traffic = evidence["effect_profile"]
    movement = traffic["host_footprints"]
    _need(all(not m["unresolved_requests"] and not m["unattributed_bytes"] for m in movement.values()),
          "fully attributed host transfer geometry")
    schedule = evidence["schedule"]
    _need(schedule["coverage"]["unknown_operands"] == 0, "resolved command operands")
    from .inverse import products

    spatial = products(lifted, checked["contract"], {"complete":True,"basis":"scalar_interpretation"})
    return load_design(Path(lifted["target"]["spec"]["path"])), _grade(grade, directory, lifted) | {
        "target": lifted["target"]["effect_identity"] | {"spec_sha256": lifted["target"]["spec"]["sha256"]},
        "compiler": {k: v for k, v in checked.items() if k != "events"},
        "load_windows": schedule.get("load_windows", {}),
        "spatial": spatial, "host": movement, "first_compute": schedule["first_compute"], "roles": traffic["roles"],
    }


def _checker(root, after, name, design):
    entry = library.catalog()[name]
    step = _one([p for p in after["compiler"]["passes"] if p.get("declared_library") == name])
    metadata = compiler._read(root, "compile.json")
    _need(sha256_text(metadata) == after["compiler"]["compile_record_sha256"], "unchanged compile metadata")
    files = json.loads(metadata)["pass_ir"][step["pass"]]
    before, new = (compiler._read(root, files[k]) for k in ("before", "after"))
    _need(sha256_text(before) == step["before_sha256"] and sha256_text(new) == step["after_sha256"]
          and design.sha256 == after["target"]["spec_sha256"], "the verified command pass and target")
    _need(library.resolve(entry["call"])(before, design) == new, "the declared library rewrite to reproduce its IR")
    verdict = library.judge(name, before, new, design)
    sources, checker = library.entry_sources(entry)
    return {"entry": name, "checker": checker, "sources": sources, "accepted": verdict,
            "changed_commands": step["changed_selected_commands"]}


def _pipeline_pair(before, after, a, b, route, design):
    """Check that deleting just the cited pass reproduces the baseline command IR."""
    left, right = a["compiler"], b["compiler"]
    old, new = ([s.get("declared_library") for s in side["passes"]] for side in (left, right))
    result = {"before": old, "after": new, "isolated_command_insertion": False}
    allowed = {"dense.reuse_operands", "dense.reuse_array", "dense.widen_loads", "dense.overlap_loads", "dense.stage_weights"}
    if (left["host_graph_sha256"] != right["host_graph_sha256"] or len(new) != len(set(new))
            or not set(new) <= allowed or route not in new or [p for p in new if p != route] != old):
        return result
    initial = right["passes"][0]["before_sha256"]
    if initial != (left["passes"][0]["before_sha256"] if old else left["commands_sha256"]):
        return result

    # The cited stage was already reproduced. Re-run every surrounding rewrite on
    # both paths, including the suffix whose input changed after the insertion.
    checks = {}
    for label, directory, arm, pipeline in (("before", before, a, old), ("after", after, b, new)):
        checks[label] = [
            _checker((Path(directory) / "compile").resolve(), arm, name, design)
            for name in pipeline if name != route
        ]
    return {**result, "initial_commands_sha256": initial, "insertion_index": new.index(route),
            "surrounding_checks": checks, "isolated_command_insertion": True}


def staging_delta(x, y):
    """Compare decoded, fully covered RHS requests, including load configuration."""
    _need(x and y and x["requests"] == y["requests"] and x["rows_per_band"] == y["rows_per_band"]
          and x["request_multiset"] == y["request_multiset"], "identical weight requests and bank geometry")
    left, right = x["band_sequence"], y["band_sequence"]
    return {"before": left, "after": right,
            "direction_observed": right["changes"] > left["changes"] and
            x["placement_multiset"] != y["placement_multiset"]}


def _mechanism(hint, a, b):
    old, new = a["host"], b["host"]
    def coverage(movement, side):
        return {k: v["unique_ranges_sha256"] for k, v in movement[side]["by_buffer"].items()}

    for side in ("read", "write"):
        _need(coverage(old,side) == coverage(new,side), "identical named input and output coverage")
    if hint["family"] == "operand_staging":
        name, memory = hint["buffer"], hint["memory"]
        x, y = [s["load_windows"].get(name, {}).get(memory) for s in (a, b)]
        _need(x and y and x == hint["candidate"] and name == a["compiler"]["contract"]["tensors"][1]["name"]
              and all(window["requests"] == traffic["read"]["by_buffer"][name]["requests"]
                      for window, traffic in ((x, old), (y, new)))
              and a["spatial"] and b["spatial"] and a["spatial"].get("status") == b["spatial"].get("status")
              == "complete_tile_coordinates" and a["spatial"]["order"] == b["spatial"]["order"],
              "original weight staging evidence and unchanged product order")
        return staging_delta(x, y)
    if hint["family"] == "operand_residency":
        name = hint["buffer"]
        x, y = (m["read"]["by_buffer"][name] for m in (old, new))
        _need(hint["candidate"] == x, "the original repeated-read evidence")
        return {"buffer": name, "removed_bytes": x["footprint_bytes"] - y["footprint_bytes"],
                "direction_observed": y["footprint_bytes"] < x["footprint_bytes"],
                "closed_expert_gap": y["footprint_bytes"] <= hint["expert"]["footprint_bytes"]}
    if hint["family"] == "array_residency":
        x,y = a["spatial"],b["spatial"]
        _need(x and y and x.get("status") == y.get("status") == "complete_tile_coordinates"
              and x["tile_mkn"] == y["tile_mkn"] and x["resident_weight_products"] == hint["candidate"],
              "complete input and output coordinates and original resident product count")
        delta = y["resident_weight_products"] - x["resident_weight_products"]
        return {"added_resident_products":delta, "direction_observed":delta > 0}
    if hint["family"] == "transfer_width":
        name = hint["buffer"]
        x, y = (m["read"]["by_buffer"][name] for m in (old, new))
        _need(x == hint["candidate"] and x["footprint_bytes"] == y["footprint_bytes"],
              "the original transfer evidence and unchanged requested bytes")
        return {"buffer": name, "removed_requests": x["requests"] - y["requests"],
                "direction_observed": y["requests"] < x["requests"]}
    x, y = a["first_compute"], b["first_compute"]
    _need(x == hint["candidate"] and y and "known_bytes" in y, "the original issue-order evidence")
    return {"prefix_byte_reduction": x["known_bytes"] - y["known_bytes"],
            "direction_observed": y["known_bytes"] < x["known_bytes"]}


def _rtl(path, arm):
    data = Path(path).read_bytes()
    report = json.loads(data)
    run = _one(report["runs"])
    engine = run["engine_build"]
    _need(report["elf_sha256"] == arm["elf_sha256"] and run["engine"] == "gsim"
          and run["fidelity"] == "cycle-accurate" and run["passed"] is True and engine["pinned"] is True
          and engine["state"] == "match" and genuine_cycles(run["timed_cycles"])
          and is_sha256(engine["sha256"]["emulator"]), "a pinned passing RTL replay of the graded ELF")
    return {"receipt_sha256": sha256_bytes(data), "emulator": engine["sha256"]["emulator"],
            "call_cycles": run["timed_cycles"]}


def qualify(*, analysis, broker_log, citation, candidate, before, before_grade, after, after_grade, target, facts,
            out, max_events=100_000, before_rtl=None, after_rtl=None):
    """Re-lift frozen binaries and join independently graded receipts to one cited hypothesis."""
    cited = citations.verify(analysis, broker_log, citation)
    hint = cited["observation"]
    routes = library.observation_routes().get(hint["family"], [])
    _need(hint["family"] in ("operand_residency", "load_issue_order", "transfer_width", "array_residency", "operand_staging")
          and len(routes) == 1 and cited["expert_catalog_bound"], "a supported, catalog-bound broker citation")
    route = routes[0]
    offers = hint.get("library_routes", []) + [hint.get("library_route", {})]
    _need(any(row.get("id") == route and row.get("checker") == library.catalog()[route]["checker"]
              for row in offers), "the cited transformation and its registered checker")
    _need((before_rtl is None) == (after_rtl is None), "both RTL reports or neither")
    data = (Path(candidate) / "lifted.json").read_bytes()
    _need(sha256_bytes(data) == cited["inputs"]["candidate_lift_sha256"], "the exact cited candidate lift")
    saved = json.loads(data)
    given = saved["program"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    _, a = _arm(before, before_grade, target, facts, given, out / "before", max_events)
    design, b = _arm(after, after_grade, target, facts, given, out / "after", max_events)
    identity = saved["target"]["effect_identity"] | {"spec_sha256": saved["target"]["spec"]["sha256"]}
    _need(a["domain"] == b["domain"] and a["target"] == b["target"] == identity
          and given["sha256"] == a["elf_sha256"] != b["elf_sha256"]
          and a["compiler"] == {k: v for k, v in saved["compiler"].items() if k != "events"}
          and all(a["compiler"][k] == b["compiler"][k] for k in ("contract", "placed_sha256", "dispatch")),
          "the cited ELF and a distinct candidate with matching workload, input data, harness, model and scope")
    check = _checker((Path(after) / "compile").resolve(), b, route, design)
    pipeline = _pipeline_pair(before, after, a, b, route, design)
    effect = _mechanism(hint, a, b)
    effect["verified_change"] = effect["direction_observed"] and check["changed_commands"]
    result = {"schema": "merlin.cca_qualification.v1", "citation": cited, "library": check,
              "before": a, "after": b, "mechanism": effect, "modeled_cycle_delta": b["modeled_cycles"] - a["modeled_cycles"],
              "command_pipeline": pipeline,
              "attribution": "paired binaries, individual pass contribution to cycles unestablished"}
    if before_rtl:
        x, y = _rtl(before_rtl, a), _rtl(after_rtl, b)
        _need(x["emulator"] == y["emulator"], "a matched RTL emulator")
        result["rtl"] = {"before": x, "after": y, "call_cycle_delta": y["call_cycles"] - x["call_cycles"]}
    (out / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
