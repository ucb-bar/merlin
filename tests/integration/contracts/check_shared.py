"""Round-trip every instruction word and register payload of a design."""

import argparse
import json

from merlin.contracts import load_design
from merlin.contracts.isa import decode, encode, encode_payload


def check(spec):
    design = load_design(spec)
    counts = {"instructions": 0, "payloads": 0, "scalar_functions": len(design.numerics["functions"])}
    for mode in design.isa["instructions"]:
        operands = {field["name"]: field.get("minimum", 0) for field in mode["operands"]}
        word = encode(design.isa["instructions"], mode["id"], operands)
        if decode(design.isa["instructions"], word) != (mode["id"], operands):
            raise ValueError("instruction round-trip failed")
        counts["instructions"] += 1
        for form in mode.get("payloads", ()):
            operands = {r["register"]: {f["name"]: f.get("minimum", 0) for f in r["fields"]}
                        for r in form["registers"]}
            if selector := form.get("selector"):
                operands[selector["register"]][selector["field"]] = selector["value"]
            encode_payload(mode, form["name"], operands)
            counts["payloads"] += 1
    return {"target": design.name, "design_sha256": design.sha256, "checked": counts,
            "execution": "description conformance, no device execution"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    print(json.dumps(check(parser.parse_args().spec), indent=2))
