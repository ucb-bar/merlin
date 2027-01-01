"""Reconcile controller inputs, product order, DMA byte coverage and modeled queue service."""

import argparse
import json
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json
from merlin.contracts.isa.visits import Visits


def _traversal(sequence):
    setup, first, reuse = sequence["commands"]
    if len({setup, first, reuse}) != 3 or ("uses" in sequence) == ("visit_axes" in sequence):
        raise ValueError("invalid product sequence")
    if "uses" in sequence:
        visits = Visits(((sequence["groups"], sequence["uses"]),))
    else:
        visits = Visits(tuple(tuple(axis) for axis in sequence["visit_axes"]))
        if visits.products != sequence["products"]:
            raise ValueError("inconsistent number of products")
    if not visits.groups or visits.groups != sequence["groups"]:
        raise ValueError("inconsistent product groups")
    return visits


def compare(sequence, observed):
    visits = _traversal(sequence)
    setup, first, reuse = sequence["commands"]
    stream = [e for e in observed if e["command"] in (setup, first, reuse)]
    if len(stream) != 2 * visits.products:
        raise ValueError("wrong product issue count")
    previous = -1
    expected = (command for uses in visits for j in range(uses)
                for command in (setup, first if j == 0 else reuse))
    for i, (command, event) in enumerate(zip(expected, stream, strict=True)):
        if event["command"] != command or event["tick"] <= previous:
            raise ValueError(f"product issue {i} expected {command} after tick {previous}")
        previous = event["tick"]
    return {**{k: v for k, v in sequence.items() if k != "commands"},
            "checked": len(stream), "other_issues": len(observed) - len(stream),
            "first_tick": stream[0]["tick"], "last_tick": previous,
            "scope": "isolated product command order only", "status": "matched"}


def compare_launches(sequences, observed):
    """Check the shared product stream in launch order, allowing intervening DMA."""
    if not sequences or any(s["commands"] != sequences[0]["commands"] for s in sequences):
        raise ValueError("expected one product protocol across all launches")
    products = [e for e in observed if e["command"] in sequences[0]["commands"]]
    index = 0
    launches = []
    for sequence in sequences:
        end = index + 2 * _traversal(sequence).products
        match = compare(sequence, products[index:end])
        if launches and launches[-1]["last_tick"] >= match["first_tick"]:
            raise ValueError("nonmonotonic product stream")
        launches.append(match)
        index = end
    if index != len(products):
        raise ValueError("unexpected extra products")
    return dict(launches=launches, checked=index, other_issues=len(observed) - index)


def _launches(design, target, lift):
    """Reconstruct configuration banks from raw instruction words and operand values."""
    from merlin.contracts.isa.execution import Execution

    machine = Execution(design, target)
    events = lift["events"]
    sites = {row["pc"]: int(row["word"], 16) for row in lift["sites"]}
    loops = []
    for step, event in enumerate(events):
        word = sites[event["pc"]]
        registers = {key: item["value"] for key, item in event["operands"].items()}
        issued = machine.issue(step, word, registers=registers, pc=event["pc"])
        name = event["name"]
        if issued.get("transition") == {"action": "fence"}:
            if event["seq"] != step or name != "fence" or event.get("form") is not None:
                raise ValueError(f"invalid fence at command {step}")
            continue
        instruction = target.spec["names"].get(name, name)
        form = instruction + ("." + event["form"] if event.get("form") else "")
        if (event["seq"] != step or target.classify(word).name != name or issued["form"] != form
                or "unknown" in issued):
            raise ValueError(f"invalid controller input at command {step}")
        if loop := issued.get("loop"):
            # Execution tracks the writing event. The lift cites its program counter.
            loop["configured_by"] = {k: events[index]["pc"] if index is not None else None
                                     for k, index in loop["configured_by"].items()}
            loops.append(loop)
    if canonical_sha256(loops) != canonical_sha256(lift["hardware_loops"]):
        raise ValueError("launch evidence differs from the decoded configuration stream")
    if not loops or any("product_sequence" not in loop for loop in loops):
        raise ValueError("no ordered product contract")
    return loops


def _dma(loops, decoded):
    """Compare unions only. Repeated bytes, attribution and completion are separate questions."""
    from merlin.contracts.isa.effect_memory import merged_ranges

    for event in decoded:
        if not (event["effects"].get("unknown") or event["effects"].get("copy_unknown")):
            continue
        # Local row replication and pooling can invalidate a storage prediction while
        # leaving a separately decoded, one-directional host transfer fully specified.
        side = {"load": "reads", "store": "writes"}.get(event.get("role"))
        if not side or side not in event or {"reads", "writes"}.intersection(event) != {side}:
            return {key: {"status": "unresolved"} for key in ("reads", "writes")}
    result = {}
    for side in ("reads", "writes"):
        planned = [loop.get(side) for loop in loops]
        actual = [event[side] for event in decoded if side in event]
        if any(not entry or "ranges" not in entry or entry.get("unbounded") for entry in planned + actual):
            result[side] = {"status": "unresolved"}
            continue
        expected = merged_ranges(span for entry in planned for span in entry["ranges"])
        observed = merged_ranges(span for entry in actual for span in entry["ranges"])
        if expected != observed:
            raise ValueError(f"controller {side} differ from the launch byte footprint")
        result[side] = {"status": "matched", "bytes": sum(b - a for a, b in expected),
                        "intervals": len(expected), "ranges_sha256": canonical_sha256(expected)}
    return result


def _verify_elf(elf, spec, facts, lift):
    from tempfile import TemporaryDirectory

    from merlin.tools.cca import api

    if sha256_file(elf) != lift["program"]["sha256"]:
        raise ValueError("different controller input executable")
    with TemporaryDirectory() as tmp:
        fresh = api.lift(elf=elf, entry=lift["program"]["entry"], target=spec, facts=facts,
                         out=Path(tmp), html=False, shared_only=True)
    for key in ("events", "hardware_loops", "status"):
        if canonical_sha256(fresh[key]) != canonical_sha256(lift[key]):
            raise ValueError(f"executable no longer reproduces {key}")
    for item in (fresh, lift):
        if len({s["pc"] for s in item["sites"]}) != len(item["sites"]):
            raise ValueError("ambiguous executable command site")
    if {s["pc"]: s["word"] for s in fresh["sites"]} != {s["pc"]: s["word"] for s in lift["sites"]}:
        raise ValueError("executable no longer reproduces the command sites")


def check(spec, facts, directory, *, elf=None):
    from merlin.contracts import load_design
    from merlin.contracts.isa.command_binding import load_command_binding
    from merlin.tools.circt.configuration import rtl_declaration
    from merlin.tools.circt.controller import _harness, _inputs, decode, projection
    from merlin.tools.circt.pressure import summarize

    design = load_design(spec)
    target = load_command_binding(spec, facts, shared_only=True)
    config = rtl_declaration(spec.name, spec)[1]
    pins = config["controller_stream"]
    sources = json.loads((facts / "facts.json").read_bytes())
    report = json.loads((directory / "controller.json").read_bytes())
    citation = report.pop("citation")
    if (report["schema"] != "merlin.controller_replay.v1" or report["timing"] != "unmeasured"
            or citation != canonical_sha256(report) or report["target"] != target.effect_identity
            or report["lift_sha256"] != sha256_file(directory / "lifted.json")
            or report["cca_sha256"] != sha256_file(directory / "cca.mlir")):
        raise ValueError("mismatched controller receipt")
    lift = json.loads((directory / "lifted.json").read_bytes())
    if (lift["target"]["spec"]["sha256"] != design.sha256 or lift["target"]["effect_identity"] != target.effect_identity
            or report.get("design_sha256") != design.sha256
            or sources["inputs"].get("firrtl", {}).get("sha256") != report["source_sha256"]
            or config["name"] != sources["design"] or config["top"] != sources["top"]
            or pins != report["interface"] or report["module"] not in pins["modules"]):
        raise ValueError("controller replay uses a different specification or RTL source")
    inputs = _inputs(lift, pins)
    if len(inputs) != report["input_commands"] or report.get("input_sha256") != canonical_sha256(inputs):
        raise ValueError("controller inputs differ from the recorded payloads")
    if elf is not None:
        _verify_elf(elf, spec, facts, lift)
    loops = _launches(design, target, lift)
    raw = json.loads((directory / "output.json").read_bytes())
    decoded = decode(target, pins, raw)
    launches = {loop["command"] for loop in loops}
    if (decoded != report["outputs"] or any(e["role"] == "unsupported" or e["command"] in launches for e in decoded)):
        raise ValueError("controller output differs from recorded decode or contains an unexpanded command")
    sequences = [loop["product_sequence"] for loop in loops]
    result = compare(sequences[0], decoded) if len(loops) == 1 else compare_launches(sequences, decoded)
    period, ready = report["service"]["period"], report["output_ready_period"]
    if (report["service"]["policy"] != ("periodic_model" if period else "disabled")
            or canonical_sha256(_harness(pins, report["module"], period, ready)) != report["harness_sha256"]):
        raise ValueError("controller harness differs from the declared protocol")
    samples = directory / "handshakes.txt"
    credits = report["service"]["completions"]
    ports = list(pins["completions"]) if period else []
    pressure = summarize(samples, inputs=len(inputs), outputs=raw, credits=credits,
                         ports=ports, period=period, ready_period=ready)
    if pressure != report.get("pressure") or pressure["final_tick"] >= report["cycle_limit"]:
        raise ValueError("controller pressure differs from the sampled handshakes")
    history, unknown, stream, text = projection(report["module"], report["source_sha256"], decoded, raw,
                                               pressure, period, ready, credits)
    dependencies = history["local_dependencies"]
    if "unresolved_examples" not in report["local_dependencies"]:
        # A receipt may carry the count without the witnesses: compare the rest.
        history["local_dependencies"] = {k: v for k, v in dependencies.items() if k != "unresolved_examples"}
    if (stream != report["stream"] or unknown != report["unknown_effects"]
            or canonical_sha256(history) != canonical_sha256({key: report[key] for key in history})
            or text.encode() != (directory / "cca.mlir").read_bytes()):
        raise ValueError("controller CCA or storage evidence differs from the decoded output")
    if period:
        from .interleaving import reconcile

        prefix = []
        for event in lift["events"]:
            if event["name"] in loops[0]["configured_by"] or event["seq"] >= loops[0]["event"]:
                break
            prefix.append(event)
        with samples.open() as source:
            result["queues"] = reconcile((list(map(int, line.split())) for line in source),
                                         ports, decoded, credits, prefix=prefix)
    return dict(controller_sha256=citation, design_sha256=design.sha256, dma_union=_dma(loops, decoded),
                input_sha256=report["input_sha256"], source_sha256=report["source_sha256"], module=report["module"],
                service=dict(period=period, ready_period=ready),
                local_dependencies=dependencies, unknown_effects=unknown,
                input_evidence="replayed_elf" if elf is not None else "recorded_operands", **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--elf", type=Path, help="also re-lift the input executable and verify the command stream")
    parser.add_argument("--compare-service", type=Path, help="verify a second controller replay under different service")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = check(args.spec, args.facts, args.directory, elf=args.elf)
    if args.compare_service:
        from .interleaving import compare_service

        other = check(args.spec, args.facts, args.compare_service, elf=args.elf)
        result["comparison"] = compare_service(result, other) | {"other_controller_sha256": other["controller_sha256"]}
    write_pretty_json(args.out, result)
    print(result)


if __name__ == "__main__":
    main()
