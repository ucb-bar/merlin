"""Reconcile a single launch with the product subsequence of an isolated RTL controller replay."""

import argparse
import json
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json


def compare(sequence, observed):
    setup, first, reuse = sequence["commands"]
    groups, uses = sequence["groups"], sequence["uses"]
    if min(groups, uses) < 1 or len({setup, first, reuse}) != 3:
        raise ValueError("invalid product sequence")
    stream = [e for e in observed if e["command"] in (setup, first, reuse)]
    if len(stream) != 2 * groups * uses:
        raise ValueError("wrong product issue count")
    previous = -1
    for i, event in enumerate(stream):
        expected = setup if i % 2 == 0 else first if (i // 2) % uses == 0 else reuse
        if event["command"] != expected or event["tick"] <= previous:
            raise ValueError(f"product issue {i} expected {expected} after tick {previous}")
        previous = event["tick"]
    return dict(groups=groups, uses=uses, checked=len(stream), other_issues=len(observed) - len(stream),
                first_tick=stream[0]["tick"], last_tick=previous,
                scope="isolated product command order only", status="matched")


def compare_launches(sequences, observed):
    """Check the shared product stream in launch order, allowing intervening DMA."""
    if not sequences or any(s["commands"] != sequences[0]["commands"] for s in sequences):
        raise ValueError("expected one product protocol across all launches")
    products = [e for e in observed if e["command"] in sequences[0]["commands"]]
    index = 0
    launches = []
    for sequence in sequences:
        end = index + 2 * sequence["groups"] * sequence["uses"]
        match = compare(sequence, products[index:end])
        if launches and launches[-1]["last_tick"] >= match["first_tick"]:
            raise ValueError("nonmonotonic product stream")
        launches.append(match)
        index = end
    if index != len(products):
        raise ValueError("unexpected extra products")
    return dict(launches=launches, checked=index, other_issues=len(observed) - index)


def check(spec, facts, directory):
    from merlin.contracts.isa.command_binding import load_command_binding
    from merlin.tools.circt.controller import decode, stream_identity

    target = load_command_binding(spec, facts, shared_only=True)
    report = json.loads((directory / "controller.json").read_bytes())
    citation = report.pop("citation")
    if (citation != canonical_sha256(report) or report["target"] != target.effect_identity
            or report["lift_sha256"] != sha256_file(directory / "lifted.json")
            or report["cca_sha256"] != sha256_file(directory / "cca.mlir")):
        raise ValueError("mismatched controller receipt")
    lift = json.loads((directory / "lifted.json").read_bytes())
    loops = lift["hardware_loops"]
    raw = json.loads((directory / "output.json").read_bytes())
    decoded = decode(target, report["interface"], raw)
    if stream_identity(raw) != report["stream"] or decoded != report["outputs"]:
        raise ValueError("controller output differs from recorded decode")
    if not loops or any("product_sequence" not in loop for loop in loops):
        raise ValueError("no ordered product contract")
    sequences = [loop["product_sequence"] for loop in loops]
    result = compare(sequences[0], decoded) if len(loops) == 1 else compare_launches(sequences, decoded)
    if report.get("pressure") and report["service"]["period"]:
        from .interleaving import reconcile

        samples = directory / "handshakes.txt"
        if sha256_file(samples) != report["pressure"]["samples_sha256"]:
            raise ValueError("changed handshake samples")
        prefix = []
        for event in lift["events"]:
            if event["name"] in loops[0]["configured_by"] or event["seq"] >= loops[0]["event"]:
                break
            prefix.append(event)
        with samples.open() as source:
            result["queues"] = reconcile((list(map(int, line.split())) for line in source),
                                         report["pressure"]["columns"][6:], decoded, report["service"]["completions"],
                                         prefix=prefix)
    return dict(controller_sha256=citation, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = check(args.spec, args.facts, args.directory)
    write_pretty_json(args.out, result)
    print(result)


if __name__ == "__main__":
    main()
