"""Read the same public files with Merlin and, optionally, SpecIR's native consumers."""

import argparse
import json

from merlin.contracts import load_design
from merlin.contracts.isa.policy import KEY as COMPILER_USE
from merlin.contracts.isa import decode, decode_payload, encode, encode_payload


def check(spec, *, specir=False):
    design = load_design(spec)
    counts = {"instructions": 0, "payloads": 0, "scalar_functions": 0}
    if specir:
        try:
            from spec.dsl.intent import operands as other
            from spec.dsl.semantics.scalar_values import ScalarFunction
        except ModuleNotFoundError:
            from spec import compiler_isa as other
            from spec.core.scalar_values import ScalarFunction
            from spec.compiler_contract import AddressSpace, program_abi

            spaces = [AddressSpace(name, **space) for name, space in design.software["address_spaces"].items()]
            completion = design.software["programming"]["completion"]
            if program_abi(*spaces, completion=completion)["address_spaces"] != design.software["address_spaces"]:
                raise ValueError("SpecIR address units differ from the shared description")
    # SpecIR's consumers read the hardware records. ``compiler_use`` is Merlin's annotation of what its
    # compilers may emit, which the authored source does not declare, so they get the rows without it.
    native = [{key: value for key, value in mode.items() if key != COMPILER_USE}
              for mode in design.isa["instructions"]]
    for mode, native_mode in zip(design.isa["instructions"], native):
        operands = {field["name"]: field.get("minimum", 0) for field in mode["operands"]}
        word = encode(design.isa["instructions"], mode["id"], operands)
        if decode(design.isa["instructions"], word) != (mode["id"], operands):
            raise ValueError("instruction round-trip failed")
        if specir and (other.encode(native, mode["id"], operands) != word
                       or other.decode(native, word) != (mode["id"], operands)):
            raise ValueError("SpecIR instruction interpretation differs")
        counts["instructions"] += 1
        for form in mode.get("payloads", ()):
            operands = {r["register"]: {f["name"]: f.get("minimum", 0) for f in r["fields"]}
                        for r in form["registers"]}
            if selector := form.get("selector"):
                operands[selector["register"]][selector["field"]] = selector["value"]
            values = encode_payload(mode, form["name"], operands)
            if specir and (other.encode_payload(native_mode, form["name"], operands) != values
                           or other.decode_payload(native_mode, values) != decode_payload(mode, values)):
                raise ValueError("SpecIR payload interpretation differs")
            counts["payloads"] += 1
    for function in design.numerics["functions"].values():
        if specir:
            native = ScalarFunction(**function)
            # Arguments and expression are the public record, with no conversion.
            from merlin.contracts import evaluate_scalar
            for value in (0, 1, -1):
                args = [value if signed else abs(value) for _, _, signed in function["arguments"]]
                if native.evaluate(*args) != evaluate_scalar(function, *args):
                    raise ValueError("SpecIR scalar interpretation differs")
        counts["scalar_functions"] += 1
    return {"target": design.name, "design_sha256": design.sha256,
            "consumer": "Merlin and SpecIR" if specir else "Merlin", "checked": counts,
            "execution": "description conformance, no device execution"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    parser.add_argument("--specir", action="store_true", help="also use an explicitly installed SpecIR")
    args = parser.parse_args()
    print(json.dumps(check(args.spec, specir=args.specir), indent=2))
