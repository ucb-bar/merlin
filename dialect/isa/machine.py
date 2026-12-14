from xdsl.dialects.builtin import IntegerAttr, IntegerType, Signedness
from xdsl.ir import Dialect
from xdsl.irdl import IRDLOperation, attr_def, irdl_op_definition
from xdsl.utils.exceptions import VerifyException
import json
from pathlib import Path
catalog = json.loads(Path(__file__).with_name("machine.json").read_text())
U64 = IntegerType(64, Signedness.UNSIGNED)
def _pack(fields, values):
    if set(values) != {field["name"] for field in fields}:
        raise ValueError("supply exactly the operands in the declared layout")
    result = 0
    for field in fields:
        value, bits = values[field["name"]], field["width"]
        if (type(value) is not int or not field.get("minimum", 0) <= value <= field.get("maximum", (1 << bits) - 1)
                or value % field.get("step", 1)):
            raise ValueError(f"{field['name']}: value does not fit its bounds or alignment")
        result |= value << field["offset"]
    return result

def _extract(fields, value):
    return {field["name"]: (value >> field["offset"]) & ((1 << field["width"]) - 1) for field in fields}

def decode(modes, word):
    for mode in modes:
        if type(word) is int and 0 <= word < 1 << mode["width"] and word & mode["mask"] == mode["match"]:
            return mode["id"], _extract(mode.get("operands", ()), word)
    raise ValueError("no instruction matches the supplied word")

def encode(modes, name, operands):
    mode = next((row for row in modes if row["id"] == name), None)
    if mode is None:
        raise ValueError(f"unknown instruction {name!r}")
    word = mode["match"] | _pack(mode.get("operands", ()), operands)
    if decode(modes, word)[0] != name:
        raise ValueError("encoded word selects an earlier instruction")
    return word

def decode_payload(mode, values):
    for form in mode.get("payloads", ()):
        decoded = {}
        for register in form["registers"]:
            value = values.get(register["register"])
            if type(value) is not int or not 0 <= value < 1 << register["width"]:
                raise ValueError(f"supply a valid {register['width']}-bit {register['register']}")
            decoded[register["register"]] = _extract(register["fields"], value)
        selector = form.get("selector")
        if selector and decoded[selector["register"]][selector["field"]] != selector["value"]:
            continue
        return form["name"], decoded
    raise ValueError("no described payload form matches")

def encode_payload(mode, name, operands):
    form = next((row for row in mode.get("payloads", ()) if row["name"] == name), None)
    if form is None or set(operands) != {r["register"] for r in form["registers"]}:
        raise ValueError("unknown payload or wrong register operands")
    selector, values = form.get("selector"), {}
    for register in form["registers"]:
        fields = dict(operands[register["register"]])
        if selector and selector["register"] == register["register"]:
            supplied = fields.setdefault(selector["field"], selector["value"])
            if supplied != selector["value"]:
                raise ValueError("payload selector conflicts with operands")
        values[register["register"]] = _pack(register["fields"], fields)
    if decode_payload(mode, values)[0] != name:
        raise ValueError("encoded registers select an earlier payload form")
    return values

def encode_operation(modes, descriptor, values):
    if values.keys() != descriptor["attributes"].keys():
        raise ValueError("machine fields differ from the operation signature")
    groups = {"word": {}}
    mode = next(m for m in modes if m["id"] == descriptor["mode"])
    for key, (lo, hi, step, group, field, _) in descriptor["attributes"].items():
        value = values[key]
        if type(value) is not int or not lo <= value <= hi or value % step:
            raise ValueError(f"{key} outside its encoded domain")
        groups.setdefault(group, {})[field] = value
    result = {"word": encode(modes, mode["id"], groups.pop("word"))}
    if descriptor["payload"]:
        form = next(f for f in mode["payloads"] if f["name"] == descriptor["payload"])
        for register in form["registers"]:
            groups.setdefault(register["register"], {})
        result.update(encode_payload(mode, form["name"], groups))
    return result


from xdsl.ir import ParametrizedAttribute, TypeAttribute
from xdsl.irdl import irdl_attr_definition, opt_operand_def, opt_result_def, result_def
@irdl_attr_definition
class State(ParametrizedAttribute, TypeAttribute):
    name = "atlas_isa.state"
@irdl_op_definition
class Start(IRDLOperation):
    name = "atlas_isa.start"
    state = result_def(State)
def verify_stream(module, catalog):
    """Verify an entire flat program using its explicit state def-use chain."""
    from xdsl.utils.exceptions import VerifyException

    module.verify()
    if catalog["target"] + ".generated_from_virtual" in module.attributes:
        raise VerifyException("a generated schedule requires separate timing verification")
    previous = None
    remaining = 0
    count = 0
    prefix = catalog["target"] + "_isa."
    for op in module.body.block.ops:
        if previous is None:
            if op.name != prefix + "start":
                raise VerifyException("expected a leading machine start")
        else:
            if (not op.name.startswith(prefix) or op.name[len(prefix):] not in catalog["operations"]
                    or tuple(op.operands) != (previous,) or len(op.results) != 1):
                raise VerifyException("expected a flat, linear machine state chain")
            mode = catalog["operations"][op.name[len(prefix):]]["mode"]
            rule = catalog["stream_rules"][mode]
            for key, alignment in rule["align"].items():
                if op.attributes[key].value.data % alignment:
                    raise VerifyException("unaligned physical register group")
            if access := rule.get("access"):
                address = op.attributes[access["field"]].value.data
                if address not in access["writable"] and not (
                    address in access["read_only"] and access["source"] and op.attributes[access["source"]].value.data == 0
                ):
                    raise VerifyException("unsupported physical register access")
            if rule.get("redirect"):
                if remaining:
                    raise VerifyException("control transfer in delay slot")
                remaining = catalog["delay_slots"]
            elif remaining:
                remaining -= 1
            count += 1
        previous = op.results[0]
    if not count or remaining:
        raise VerifyException("empty stream or missing delay-slot instruction")

@irdl_op_definition
class Inst_add(IRDLOperation):
    name = "atlas_isa.add"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["add"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_sub(IRDLOperation):
    name = "atlas_isa.sub"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["sub"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_sll(IRDLOperation):
    name = "atlas_isa.sll"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["sll"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_slt(IRDLOperation):
    name = "atlas_isa.slt"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["slt"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_sltu(IRDLOperation):
    name = "atlas_isa.sltu"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["sltu"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_xor(IRDLOperation):
    name = "atlas_isa.xor"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["xor"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_srl(IRDLOperation):
    name = "atlas_isa.srl"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["srl"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_sra(IRDLOperation):
    name = "atlas_isa.sra"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["sra"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_or(IRDLOperation):
    name = "atlas_isa.or"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["or"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_and(IRDLOperation):
    name = "atlas_isa.and"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["and"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_addi(IRDLOperation):
    name = "atlas_isa.addi"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["addi"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_slti(IRDLOperation):
    name = "atlas_isa.slti"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["slti"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_sltiu(IRDLOperation):
    name = "atlas_isa.sltiu"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["sltiu"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_xori(IRDLOperation):
    name = "atlas_isa.xori"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["xori"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_ori(IRDLOperation):
    name = "atlas_isa.ori"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["ori"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_andi(IRDLOperation):
    name = "atlas_isa.andi"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["andi"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_slli(IRDLOperation):
    name = "atlas_isa.slli"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_shift = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["slli"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_srli(IRDLOperation):
    name = "atlas_isa.srli"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_shift = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["srli"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_srai(IRDLOperation):
    name = "atlas_isa.srai"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_shift = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["srai"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_beq(IRDLOperation):
    name = "atlas_isa.beq"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    word_immediate_4_1 = attr_def(IntegerAttr[U64])
    word_immediate_10_5 = attr_def(IntegerAttr[U64])
    word_immediate_11 = attr_def(IntegerAttr[U64])
    word_immediate_12 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["beq"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_bne(IRDLOperation):
    name = "atlas_isa.bne"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    word_immediate_4_1 = attr_def(IntegerAttr[U64])
    word_immediate_10_5 = attr_def(IntegerAttr[U64])
    word_immediate_11 = attr_def(IntegerAttr[U64])
    word_immediate_12 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["bne"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_blt(IRDLOperation):
    name = "atlas_isa.blt"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    word_immediate_4_1 = attr_def(IntegerAttr[U64])
    word_immediate_10_5 = attr_def(IntegerAttr[U64])
    word_immediate_11 = attr_def(IntegerAttr[U64])
    word_immediate_12 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["blt"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_bge(IRDLOperation):
    name = "atlas_isa.bge"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    word_immediate_4_1 = attr_def(IntegerAttr[U64])
    word_immediate_10_5 = attr_def(IntegerAttr[U64])
    word_immediate_11 = attr_def(IntegerAttr[U64])
    word_immediate_12 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["bge"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_bltu(IRDLOperation):
    name = "atlas_isa.bltu"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    word_immediate_4_1 = attr_def(IntegerAttr[U64])
    word_immediate_10_5 = attr_def(IntegerAttr[U64])
    word_immediate_11 = attr_def(IntegerAttr[U64])
    word_immediate_12 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["bltu"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_bgeu(IRDLOperation):
    name = "atlas_isa.bgeu"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    word_immediate_4_1 = attr_def(IntegerAttr[U64])
    word_immediate_10_5 = attr_def(IntegerAttr[U64])
    word_immediate_11 = attr_def(IntegerAttr[U64])
    word_immediate_12 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["bgeu"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_jal(IRDLOperation):
    name = "atlas_isa.jal"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_immediate_10_1 = attr_def(IntegerAttr[U64])
    word_immediate_11 = attr_def(IntegerAttr[U64])
    word_immediate_19_12 = attr_def(IntegerAttr[U64])
    word_immediate_20 = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["jal"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_jalr(IRDLOperation):
    name = "atlas_isa.jalr"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["jalr"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_delay(IRDLOperation):
    name = "atlas_isa.delay"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_cycles = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["delay"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_lui(IRDLOperation):
    name = "atlas_isa.lui"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_upper_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["lui"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_auipc(IRDLOperation):
    name = "atlas_isa.auipc"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_upper_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["auipc"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_csrrw(IRDLOperation):
    name = "atlas_isa.csrrw"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_csr = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["csrrw"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_csrrs(IRDLOperation):
    name = "atlas_isa.csrrs"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_csr = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["csrrs"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_csrrc(IRDLOperation):
    name = "atlas_isa.csrrc"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_csr = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["csrrc"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_csrrwi(IRDLOperation):
    name = "atlas_isa.csrrwi"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    word_csr = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["csrrwi"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_csrrsi(IRDLOperation):
    name = "atlas_isa.csrrsi"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    word_csr = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["csrrsi"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_csrrci(IRDLOperation):
    name = "atlas_isa.csrrci"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    word_csr = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["csrrci"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_ecall(IRDLOperation):
    name = "atlas_isa.ecall"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    def encoded(self):
        op = catalog["operations"]["ecall"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_ebreak(IRDLOperation):
    name = "atlas_isa.ebreak"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    def encoded(self):
        op = catalog["operations"]["ebreak"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_fence(IRDLOperation):
    name = "atlas_isa.fence"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    def encoded(self):
        op = catalog["operations"]["fence"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_lb(IRDLOperation):
    name = "atlas_isa.lb"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["lb"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_lh(IRDLOperation):
    name = "atlas_isa.lh"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["lh"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_lw(IRDLOperation):
    name = "atlas_isa.lw"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["lw"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_lbu(IRDLOperation):
    name = "atlas_isa.lbu"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["lbu"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_lhu(IRDLOperation):
    name = "atlas_isa.lhu"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rd = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["lhu"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_seld(IRDLOperation):
    name = "atlas_isa.seld"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_scale_register = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["seld"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_seli(IRDLOperation):
    name = "atlas_isa.seli"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_scale_register = attr_def(IntegerAttr[U64])
    word_scale_bits = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["seli"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_sb(IRDLOperation):
    name = "atlas_isa.sb"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    word_immediate_low = attr_def(IntegerAttr[U64])
    word_immediate_high = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["sb"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_sh(IRDLOperation):
    name = "atlas_isa.sh"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    word_immediate_low = attr_def(IntegerAttr[U64])
    word_immediate_high = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["sh"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_sw(IRDLOperation):
    name = "atlas_isa.sw"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_rs1 = attr_def(IntegerAttr[U64])
    word_rs2 = attr_def(IntegerAttr[U64])
    word_immediate_low = attr_def(IntegerAttr[U64])
    word_immediate_high = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["sw"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vload(IRDLOperation):
    name = "atlas_isa.vload"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vload"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vstore(IRDLOperation):
    name = "atlas_isa.vstore"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_source = attr_def(IntegerAttr[U64])
    word_rs1 = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vstore"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_dma_load_any(IRDLOperation):
    name = "atlas_isa.dma_load_any"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_local_address_register = attr_def(IntegerAttr[U64])
    word_channel = attr_def(IntegerAttr[U64])
    word_host_address_register = attr_def(IntegerAttr[U64])
    word_size_register = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["dma_load_any"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_dma_store_any(IRDLOperation):
    name = "atlas_isa.dma_store_any"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_host_address_register = attr_def(IntegerAttr[U64])
    word_channel = attr_def(IntegerAttr[U64])
    word_local_address_register = attr_def(IntegerAttr[U64])
    word_size_register = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["dma_store_any"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_dma_config_any(IRDLOperation):
    name = "atlas_isa.dma_config_any"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_channel = attr_def(IntegerAttr[U64])
    word_host_base_register = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["dma_config_any"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_dma_wait_any(IRDLOperation):
    name = "atlas_isa.dma_wait_any"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_channel = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["dma_wait_any"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmatpush_w_mxu0(IRDLOperation):
    name = "atlas_isa.vmatpush_w_mxu0"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_source = attr_def(IntegerAttr[U64])
    word_weight_slot = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmatpush_w_mxu0"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmatpush_afp8_mxu0(IRDLOperation):
    name = "atlas_isa.vmatpush_afp8_mxu0"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_source = attr_def(IntegerAttr[U64])
    word_accumulator = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmatpush_afp8_mxu0"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmatpush_abf16_mxu0(IRDLOperation):
    name = "atlas_isa.vmatpush_abf16_mxu0"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_source = attr_def(IntegerAttr[U64])
    word_accumulator = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmatpush_abf16_mxu0"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmatpop_fp8_mxu0(IRDLOperation):
    name = "atlas_isa.vmatpop_fp8_mxu0"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_scale_register = attr_def(IntegerAttr[U64])
    word_accumulator = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmatpop_fp8_mxu0"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmatpop_bf16_mxu0(IRDLOperation):
    name = "atlas_isa.vmatpop_bf16_mxu0"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_accumulator = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmatpop_bf16_mxu0"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmatmul_mxu0(IRDLOperation):
    name = "atlas_isa.vmatmul_mxu0"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_activation = attr_def(IntegerAttr[U64])
    word_accumulator = attr_def(IntegerAttr[U64])
    word_weight_slot = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmatmul_mxu0"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmatmul_acc_mxu0(IRDLOperation):
    name = "atlas_isa.vmatmul_acc_mxu0"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_activation = attr_def(IntegerAttr[U64])
    word_accumulator = attr_def(IntegerAttr[U64])
    word_weight_slot = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmatmul_acc_mxu0"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmatpush_w_mxu1(IRDLOperation):
    name = "atlas_isa.vmatpush_w_mxu1"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_source = attr_def(IntegerAttr[U64])
    word_weight_slot = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmatpush_w_mxu1"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmatpush_afp8_mxu1(IRDLOperation):
    name = "atlas_isa.vmatpush_afp8_mxu1"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_source = attr_def(IntegerAttr[U64])
    word_accumulator = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmatpush_afp8_mxu1"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmatpush_abf16_mxu1(IRDLOperation):
    name = "atlas_isa.vmatpush_abf16_mxu1"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_source = attr_def(IntegerAttr[U64])
    word_accumulator = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmatpush_abf16_mxu1"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmatpop_fp8_mxu1(IRDLOperation):
    name = "atlas_isa.vmatpop_fp8_mxu1"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_scale_register = attr_def(IntegerAttr[U64])
    word_accumulator = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmatpop_fp8_mxu1"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmatpop_bf16_mxu1(IRDLOperation):
    name = "atlas_isa.vmatpop_bf16_mxu1"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_accumulator = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmatpop_bf16_mxu1"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmatmul_mxu1(IRDLOperation):
    name = "atlas_isa.vmatmul_mxu1"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_activation = attr_def(IntegerAttr[U64])
    word_accumulator = attr_def(IntegerAttr[U64])
    word_weight_slot = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmatmul_mxu1"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmatmul_acc_mxu1(IRDLOperation):
    name = "atlas_isa.vmatmul_acc_mxu1"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_activation = attr_def(IntegerAttr[U64])
    word_accumulator = attr_def(IntegerAttr[U64])
    word_weight_slot = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmatmul_acc_mxu1"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vadd_bf16(IRDLOperation):
    name = "atlas_isa.vadd_bf16"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_lhs = attr_def(IntegerAttr[U64])
    word_rhs = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vadd_bf16"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vsub_bf16(IRDLOperation):
    name = "atlas_isa.vsub_bf16"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_lhs = attr_def(IntegerAttr[U64])
    word_rhs = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vsub_bf16"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmul_bf16(IRDLOperation):
    name = "atlas_isa.vmul_bf16"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_lhs = attr_def(IntegerAttr[U64])
    word_rhs = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmul_bf16"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmin_bf16(IRDLOperation):
    name = "atlas_isa.vmin_bf16"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_lhs = attr_def(IntegerAttr[U64])
    word_rhs = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmin_bf16"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmax_bf16(IRDLOperation):
    name = "atlas_isa.vmax_bf16"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_lhs = attr_def(IntegerAttr[U64])
    word_rhs = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmax_bf16"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vredsum_bf16(IRDLOperation):
    name = "atlas_isa.vredsum_bf16"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vredsum_bf16"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vredmin_bf16(IRDLOperation):
    name = "atlas_isa.vredmin_bf16"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vredmin_bf16"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vredmax_bf16(IRDLOperation):
    name = "atlas_isa.vredmax_bf16"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vredmax_bf16"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vredsum_row_bf16(IRDLOperation):
    name = "atlas_isa.vredsum_row_bf16"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vredsum_row_bf16"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vredmin_row_bf16(IRDLOperation):
    name = "atlas_isa.vredmin_row_bf16"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vredmin_row_bf16"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vredmax_row_bf16(IRDLOperation):
    name = "atlas_isa.vredmax_row_bf16"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vredmax_row_bf16"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vmov(IRDLOperation):
    name = "atlas_isa.vmov"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vmov"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vrecip_bf16(IRDLOperation):
    name = "atlas_isa.vrecip_bf16"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vrecip_bf16"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vexp(IRDLOperation):
    name = "atlas_isa.vexp"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vexp"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vexp2(IRDLOperation):
    name = "atlas_isa.vexp2"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vexp2"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vsquare_bf16(IRDLOperation):
    name = "atlas_isa.vsquare_bf16"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vsquare_bf16"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vcube_bf16(IRDLOperation):
    name = "atlas_isa.vcube_bf16"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vcube_bf16"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vfp8pack(IRDLOperation):
    name = "atlas_isa.vfp8pack"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_scale_register = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vfp8pack"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vfp8unpack(IRDLOperation):
    name = "atlas_isa.vfp8unpack"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_scale_register = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vfp8unpack"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vrelu(IRDLOperation):
    name = "atlas_isa.vrelu"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vrelu"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vsin(IRDLOperation):
    name = "atlas_isa.vsin"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vsin"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vcos(IRDLOperation):
    name = "atlas_isa.vcos"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vcos"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vtanh(IRDLOperation):
    name = "atlas_isa.vtanh"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vtanh"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vlog2(IRDLOperation):
    name = "atlas_isa.vlog2"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vlog2"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vsqrt(IRDLOperation):
    name = "atlas_isa.vsqrt"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vsqrt"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vli_all(IRDLOperation):
    name = "atlas_isa.vli_all"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vli_all"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vli_row(IRDLOperation):
    name = "atlas_isa.vli_row"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vli_row"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vli_col(IRDLOperation):
    name = "atlas_isa.vli_col"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vli_col"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vli_one(IRDLOperation):
    name = "atlas_isa.vli_one"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_immediate = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vli_one"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

@irdl_op_definition
class Inst_vtrpose_xlu(IRDLOperation):
    name = "atlas_isa.vtrpose_xlu"
    before = opt_operand_def(State)
    after = opt_result_def(State)
    word_destination = attr_def(IntegerAttr[U64])
    word_source = attr_def(IntegerAttr[U64])
    def encoded(self):
        op = catalog["operations"]["vtrpose_xlu"]
        values = {key: self.attributes[key].value.data for key in op["attributes"]}
        return encode_operation(catalog["instructions"], op, values)
    def verify_(self):
        try:
            self.encoded()
        except ValueError as error:
            raise VerifyException(str(error)) from error

Machine = Dialect("atlas_isa", [Inst_add, Inst_sub, Inst_sll, Inst_slt, Inst_sltu, Inst_xor, Inst_srl, Inst_sra, Inst_or, Inst_and, Inst_addi, Inst_slti, Inst_sltiu, Inst_xori, Inst_ori, Inst_andi, Inst_slli, Inst_srli, Inst_srai, Inst_beq, Inst_bne, Inst_blt, Inst_bge, Inst_bltu, Inst_bgeu, Inst_jal, Inst_jalr, Inst_delay, Inst_lui, Inst_auipc, Inst_csrrw, Inst_csrrs, Inst_csrrc, Inst_csrrwi, Inst_csrrsi, Inst_csrrci, Inst_ecall, Inst_ebreak, Inst_fence, Inst_lb, Inst_lh, Inst_lw, Inst_lbu, Inst_lhu, Inst_seld, Inst_seli, Inst_sb, Inst_sh, Inst_sw, Inst_vload, Inst_vstore, Inst_dma_load_any, Inst_dma_store_any, Inst_dma_config_any, Inst_dma_wait_any, Inst_vmatpush_w_mxu0, Inst_vmatpush_afp8_mxu0, Inst_vmatpush_abf16_mxu0, Inst_vmatpop_fp8_mxu0, Inst_vmatpop_bf16_mxu0, Inst_vmatmul_mxu0, Inst_vmatmul_acc_mxu0, Inst_vmatpush_w_mxu1, Inst_vmatpush_afp8_mxu1, Inst_vmatpush_abf16_mxu1, Inst_vmatpop_fp8_mxu1, Inst_vmatpop_bf16_mxu1, Inst_vmatmul_mxu1, Inst_vmatmul_acc_mxu1, Inst_vadd_bf16, Inst_vsub_bf16, Inst_vmul_bf16, Inst_vmin_bf16, Inst_vmax_bf16, Inst_vredsum_bf16, Inst_vredmin_bf16, Inst_vredmax_bf16, Inst_vredsum_row_bf16, Inst_vredmin_row_bf16, Inst_vredmax_row_bf16, Inst_vmov, Inst_vrecip_bf16, Inst_vexp, Inst_vexp2, Inst_vsquare_bf16, Inst_vcube_bf16, Inst_vfp8pack, Inst_vfp8unpack, Inst_vrelu, Inst_vsin, Inst_vcos, Inst_vtanh, Inst_vlog2, Inst_vsqrt, Inst_vli_all, Inst_vli_row, Inst_vli_col, Inst_vli_one, Inst_vtrpose_xlu , Start], [State])
