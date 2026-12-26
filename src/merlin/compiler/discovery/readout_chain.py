"""Project a matched signed-accumulator readout and its encoded scale into one equality."""

import math
import struct

from xdsl.dialects import arith, builtin, equivalence, func
from xdsl.dialects import math as xmath
from xdsl.ir import Block, Region

from merlin.common.text import identifier
from merlin.contracts.isa import decode, decode_payload, encode, encode_payload
from merlin.contracts.numerics.readout import SCALED


def _units(value):
    """Exact numerator of a captured binary32 constant in units of 2**-149."""
    if not math.isfinite(value) or struct.unpack(">f", struct.pack(">f", value))[0] != value:
        raise ValueError("expected an exactly representable finite binary32 literal")
    numerator, denominator = value.as_integer_ratio()
    return numerator * (2**149 // denominator)


def _operands(fields):
    return {field["name"]: field.get("minimum", 0) for field in fields}


def _field(design, reference, assignments):
    modes = design.isa["instructions"]
    mode_id, form_name, register_name, field_name = reference[:4]
    mode = next(row for row in modes if row["id"] == mode_id)
    form = next(row for row in mode["payloads"] if row["name"] == form_name)
    reg = next(row for row in form["registers"] if row["register"] == register_name)
    field = next(row for row in reg["fields"] if row["name"] == field_name)
    registers = {r["register"]: _operands(r["fields"]) for r in form["registers"]}
    if selector := form.get("selector"):
        registers[selector["register"]][selector["field"]] = selector["value"]
    for ref, value in assignments:
        if ref[:2] == reference[:2]:
            registers[ref[2]][ref[3]] = value
    words = encode_payload(mode, form_name, registers)
    operands = _operands(mode["operands"])
    opcode = encode(modes, mode_id, operands)
    if decode(modes, opcode) != (mode_id, operands) or decode_payload(mode, words) != (form_name, registers):
        raise ValueError("the encoded readout binding does not round-trip")
    return {"instruction": mode_id, "instruction_word": opcode, "form": form_name,
            "registers": words, "register": register_name, "register_width": reg["width"],
            "field": field_name, "offset": field["offset"], "width": field["width"], "value": registers[register_name][field_name]}


def readout_witness(design, region):
    """Project the compiler's matched operands. Numeric instantiation requires a concrete scale."""
    derived = region.get("derivation", {}).get("readout")
    if not derived:
        return None
    name = region["exit"]
    exit_spec = design.numerics["readouts"][name]
    binding = design.software["readout_bindings"][region["mapping"]][name]
    fmt = design.numerics["formats"]
    if (exit_spec["steps"] != SCALED
            or fmt[exit_spec["input"]] != {"kind": "signed_integer", "bits": 32}
            or fmt[exit_spec["output"]] != {"kind": "signed_integer", "bits": 8}):
        return None
    if derived["identity"] == "binary32_rne_fixes_signed_byte_interval":
        # The floating-chain certificate takes a floating source expression.
        # Keep the integer clamp law in the dispatch derivation.
        return None
    scale = region["parameters"]["scale"]
    if not isinstance(scale, float):
        return None  # The certificate states one encoded coefficient.
    scale_units = _units(scale)
    if abs(scale_units) * 2**31 > (2**24 - 1) * 2**253:
        raise ValueError("binary32 product can exceed the finite readout domain")
    scale_bits = int.from_bytes(struct.pack(">f", scale), "big")
    ss = []
    lo, hi, rounded = -math.inf, math.inf, False
    for kind, bound in derived["source_stages"]:
        if kind == "round_even" and bound is None:
            lo, hi = [round(x) if math.isfinite(x) else x for x in (lo, hi)]
            rounded = True
            ss.append({"op": "rne"})
        elif kind in {"arith.maximumf", "arith.minimumf"}:
            op = max if kind == "arith.maximumf" else min
            lo, hi = op(lo, bound), op(hi, bound)
            ss.append({"op": "lower" if op is max else "upper",
                       "literal": bound, "units": _units(bound)})
        else:
            raise ValueError("unsupported captured readout operation")
    if not rounded or (lo, hi) != (-128, 127):
        raise ValueError("captured stages do not normalize to signed-byte saturation")
    assignments = [(binding["scale"], scale_bits), (binding["control"], binding["control"][4])]
    if region["parameters"].get("relu"):
        if scale < 0 or "relu_after_narrow" not in binding:
            raise ValueError("rectification after narrowing requires a bound selector and a nonnegative scale")
        ref = binding["relu_after_narrow"]
        assignments.append((ref, ref[4]))
    return {"scale": scale, "scale_units": scale_units, "source_stages": ss,
            "scale_field": _field(design, binding["scale"], assignments),
            "control_field": _field(design, binding["control"], assignments),
            **({"relu_field": _field(design, ref, assignments)} if region["parameters"].get("relu") else {}),
            "accumulator_bits": 32, "result_bits": 8,
            "domain": "all signed i32 inputs, finite binary32 RNE with gradual underflow",
            "scale_origin": "literal in matched prepared MLIR",
            "calibration": "observed scale supplied by caller; observer and model quality require execution",
            "hardware": "spec-bound field semantics; data movement, command sequencing and RTL require execution"}


def readout_terms(witness, name):
    """Instantiate the universal equation; Lean recomputes decoded bits and source normalization."""
    if not identifier(name):
        raise ValueError("invalid certificate name")
    stages = []
    for stage in witness["source_stages"]:
        if stage["op"] == "rne":
            stages.append(".rne")
        elif stage["op"] in ("lower", "upper"):
            stages.append(f".{stage['op']} ({int(stage['units'])})")
        else:
            raise ValueError("unsupported readout stage")
    scale, ctrl = witness["scale_field"], witness["control_field"]
    args = [scale["registers"][scale["register"]], scale["offset"],
            ctrl["registers"][ctrl["register"]], ctrl["offset"], ctrl["width"], ctrl["value"]]
    params = f"({int(witness['scale_units'])}) [{', '.join(stages)}] {' '.join(str(int(i)) for i in args)}"
    sides = f"(by decide) (by decide) (by decide) (by decide)"
    terms = f"def {name} := Merlin.EqSat.ReadoutChain.chainTotal {params} {sides}\n#print axioms {name}"
    if rect := witness.get("relu_field"):
        activation = [rect["registers"][rect["register"]], rect["offset"], rect["width"], rect["value"]]
        fields = " ".join(str(int(i)) for i in activation)
        terms += (f"\ndef {name}_relu := Merlin.EqSat.ReadoutChain.selectedReluChain {params} {fields} "
                  f"(by decide) (by decide) {sides}\n#print axioms {name}_relu")
    return terms


def readout_graph(witness):
    """Typed i32 → i8 alternatives, including the physical scale field extraction."""
    entry = Block(arg_types=(builtin.i32,))
    ops = Block()

    def read_field(field):
        ty = builtin.IntegerType(field["register_width"])
        literal = arith.ConstantOp.from_int_and_width(field["registers"][field["register"]], ty)
        offset = arith.ConstantOp.from_int_and_width(field["offset"], ty)
        shift = arith.ShRUIOp(literal, offset)
        ops.add_ops([literal, offset, shift])
        out_ty = builtin.IntegerType(field["width"])
        if out_ty == ty:
            return shift.result
        bits = arith.TruncIOp(shift, out_ty)
        ops.add_op(bits)
        return bits.result

    def rectify(value):
        zero = arith.ConstantOp.from_int_and_width(0, value.type)
        maximum = arith.MaxSIOp(value, zero)
        ops.add_ops([zero, maximum])
        return maximum.result

    def exit_value(acc, scale, stages):
        cast = arith.SIToFPOp(acc, builtin.f32)
        product = arith.MulfOp(cast, scale)
        ops.add_ops([cast, product])
        value = product.result
        for stage in stages:
            if stage["op"] == "rne":
                inst = xmath.RoundEvenOp(value)
            else:
                literal = arith.ConstantOp(builtin.FloatAttr(stage["literal"], builtin.f32))
                ops.add_op(literal)
                clamp = {"lower": arith.MaximumfOp, "upper": arith.MinimumfOp}[stage["op"]]
                inst = clamp(value, literal)
            ops.add_op(inst)
            value = inst.results[0]
        byte = arith.FPToSIOp(value, builtin.i8)
        ops.add_op(byte)
        return byte.result

    source_scale = arith.ConstantOp(builtin.FloatAttr(witness["scale"], builtin.f32))
    ops.add_op(source_scale)
    acc = entry.args[0]
    source = exit_value(rectify(acc) if "relu_field" in witness else acc, source_scale, witness["source_stages"])
    packed_scale = arith.BitcastOp(read_field(witness["scale_field"]), builtin.f32)
    ops.add_op(packed_scale)
    canonical = exit_value(acc, packed_scale, [{"op": "rne"}, {"op": "lower", "literal": -128},
                                          {"op": "upper", "literal": 127}])
    eq = equivalence.ClassOp(source, rectify(canonical) if "relu_field" in witness else canonical)
    ops.add_ops([eq, equivalence.YieldOp(eq.result)])
    graph = equivalence.GraphOp([builtin.i8], Region(ops))
    entry.add_ops([graph, func.ReturnOp(graph.outputs[0])])
    module = builtin.ModuleOp([func.FuncOp("scaled_exit", ([builtin.i32], [builtin.i8]), Region(entry))])
    module.verify()
    return module
