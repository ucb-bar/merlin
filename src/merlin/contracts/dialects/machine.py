"""Generate concrete machine dialects from ordered ISA records.

Machine attributes denote unsigned encoded field values, including the pieces
of split immediates. Register payloads travel separately from instruction words.
An instruction the design forbids its compilers (``compiler_use``,
:mod:`merlin.contracts.isa.policy`) is still generated; its operation descriptor
in ``machine.json`` carries the policy and reason, and its TableGen summary and
xDSL docstring say it must not be emitted.
"""

import hashlib
import inspect
import json
from pathlib import Path

from merlin.common.text import identifier

from ..isa import encoding as isa
from ..isa import stream
from ..isa.encoding import encode, encode_payload
from ..isa.policy import KEY
from ..model import canonical
from . import virtual


def isa_digest(design) -> str:
    """sha256 of what the machine dialect is generated from: the target name and the ISA view.

    The view includes each instruction's ``compiler_use``, which the generated catalog carries and
    the generated ops of forbidden instructions state. The catalog records the digest as
    ``isa_sha256``; a change elsewhere in the design leaves it unchanged, so a generated dialect is
    stale exactly when this differs."""
    return hashlib.sha256(canonical({"target": design.name, "isa": design.isa})).hexdigest()


def _ident(name):
    if not identifier(name):
        raise ValueError(f"invalid machine identifier {name!r}")
    return name


def operations(design):
    result = {}
    for mode in design.isa["instructions"]:
        forms = mode.get("payloads") or [None]
        for form in forms:
            name = _ident(mode["id"]).lower()
            if len(forms) > 1:
                name += "_" + _ident(form["name"])
            if name in result:
                raise ValueError(f"ambiguous operation {name}")
            groups = {"word": mode["operands"]}
            if form:
                groups.update({r["register"]: r["fields"] for r in form["registers"]})
            attributes = {}
            for group, fields in groups.items():
                for field in fields:
                    key = _ident(group) + "_" + _ident(field["name"])
                    lo = field.get("minimum", 0)
                    hi = field.get("maximum", (1 << field["width"]) - 1)
                    selector = form and form.get("selector")
                    if selector and (group, field["name"]) == (
                        selector["register"],
                        selector["field"],
                    ):
                        lo = hi = selector["value"]
                    attributes[key] = [
                        lo,
                        hi,
                        field.get("step", 1),
                        group,
                        field["name"],
                        field["offset"],
                    ]
            earlier = [
                m
                for m in design.isa["instructions"][: mode["priority"]]
                if m["width"] == mode["width"]
                and not ((m["match"] ^ mode["match"]) & m["mask"] & mode["mask"])
            ]
            result[name] = dict(
                mode=mode["id"],
                payload=form["name"] if form else None,
                attributes=attributes,
                match=mode["match"],
                shadow=[[m["mask"], m["match"]] for m in earlier],
            )
            if mode.get("hw_ctrl"):
                result[name]["hw_ctrl"] = True
            if KEY in mode:
                result[name][KEY] = mode[KEY]
    return result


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


def machine_files(design) -> dict[str, str]:
    """The ISA sources and tests shared by standalone generation and OOT scaffolding."""
    target = _ident(design.name) + "_isa"
    ops = operations(design)
    table = [
        'include "mlir/IR/OpBase.td"',
        'include "mlir/IR/CommonAttrConstraints.td"',
        'def Machine : Dialect { let name = "'
        + target
        + '"; let cppNamespace = "::'
        + target
        + '"; }',
    ]
    rules = stream.stream_rules(design.isa)
    if rules:
        table.extend([
            'include "mlir/IR/AttrTypeBase.td"',
            'def State : TypeDef<Machine, "State"> { let mnemonic = "state"; let assemblyFormat = ""; }',
            'def Start : Op<Machine, "start"> { let results = (outs State:$state); }',
        ])
        table[2] = table[2].replace("; }", "; let useDefaultTypePrinterParser = 1; }")
    module = [
        "from collections.abc import Iterable, Mapping",
        "from typing import Any",
        "Record = dict[str, Any]",
        "from xdsl.dialects.builtin import IntegerAttr, IntegerType, Signedness",
        "from xdsl.ir import Dialect",
        "from xdsl.irdl import IRDLOperation, attr_def, irdl_op_definition, var_operand_def",
        "from xdsl.utils.exceptions import VerifyException",
        "import json",
        "from pathlib import Path",
        'catalog = json.loads(Path(__file__).with_name("machine.json").read_text())',
        "U64 = IntegerType(64, Signedness.UNSIGNED)",
        # Emit the same checked encoder used by the public design reader. An OOT install
        # needs only xDSL and its own catalog, including in the agent's isolated workspace.
        *(inspect.getsource(f) for f in (
            isa._pack, isa._extract, isa.ReservedBitsError, isa._check_padding,
            isa.decode, encode, isa.decode_payload, encode_payload, encode_operation
        )),
        "",
    ]
    if rules:
        module.extend([
            "from xdsl.ir import ParametrizedAttribute, TypeAttribute",
            "from xdsl.irdl import irdl_attr_definition, opt_operand_def, opt_result_def, result_def",
            "@irdl_attr_definition",
            "class State(ParametrizedAttribute, TypeAttribute):",
            f'    name = "{target}.state"',
            "@irdl_op_definition",
            "class Start(IRDLOperation):",
            f'    name = "{target}.start"',
            "    state = result_def(State)",
            inspect.getsource(stream.read_conflict),
            inspect.getsource(stream.verify_stream),
        ])
    catalog_modes = {m["id"]: m for m in design.isa["instructions"]}
    # Operands fit in UI64Attr. A packet can place them above bit 63.
    width = max((m["width"] for m in catalog_modes.values()), default=64)
    wide = width > 64
    result = "llvm::SmallVector<llvm::APInt>" if wide else "llvm::SmallVector<uint64_t>"

    def literal(value):
        return f'llvm::APInt({width}, "{value}", 10)' if wide else f"{value}ULL"

    fixtures = []
    straight_line = []
    for name, op in ops.items():
        cls = "Inst_" + name
        attrs = op["attributes"]
        # A forbidden instruction stays an op, so a compiler can name and recognize it; both
        # interfaces say it must not be emitted, and machine.json carries the reason.
        use = op.get(KEY, {})
        forbidden = f"Forbidden to compilers by isa.{op['mode']}.{KEY}" if use.get("policy") == "forbidden" else None
        mode = catalog_modes[op["mode"]]
        form = next((f for f in mode.get("payloads", ()) if f["name"] == op["payload"]), None)
        fields = ", ".join(field["name"] for field in mode["operands"])
        mnemonic = mode["id"] + ("." + form["name"] if form and len(mode["payloads"]) > 1 else "")
        signature = f"{mnemonic}({fields})"
        effect = (form or mode).get("effect", "")
        groups = [(r["register"], r["fields"]) for r in form["registers"]] if form else [("word", mode["operands"])]
        for group, operands in groups:
            for field in operands:
                if "choices" in field:
                    names = ", ".join(f"{i} {item}" for i, item in enumerate(field["choices"]))
                    effect += f"\n{group}.{field['name']} = {names}."
        doc = f"{signature}  {effect}".rstrip()
        if forbidden:
            doc = f"{forbidden}: {use['reason']}\n{doc}"
        table.append(f'def Op_{cls} : Op<Machine, "{name}"> {{')
        table.append(f'  let summary = {json.dumps(forbidden or signature)};')
        if effect:
            table.append(f'  let description = {json.dumps(effect, ensure_ascii=False)};')
        # A command whose operands sit in host registers may take their run-time values.
        registers = len(form["registers"]) if form and not rules else 0
        table.append(
            "  let arguments = (ins "
            + ", ".join((["Optional<State>:$before"] if rules else []) + (["Variadic<I64>:$registers"] if registers else [])
                        + ["UI64Attr:$" + key for key in attrs])
            + ");"
        )
        if rules:
            table.append("  let results = (outs Optional<State>:$after);")
        # Both interfaces run the same field and decode-priority obligations.
        checks = []
        if registers:
            checks.append(f'if (getNumOperands() != 0 && getNumOperands() != {registers}) '
                          f'return emitOpError("takes {registers} register values or none");')
        words = {"word": literal(op["match"])}
        if form:
            words.update({r["register"]: literal(0) for r in form["registers"]})
        for key, (lo, hi, step, group, _, offset) in attrs.items():
            if max(hi, step) >= 1 << 64:
                raise ValueError(f"{name}.{key}: machine operands require a 64-bit domain and step")
            accessor = f'(*this)->getAttrOfType<::mlir::IntegerAttr>("{key}").getValue()'
            checks.append(f"auto {key} = {accessor}.getZExtValue();")
            checks.append(
                f'if ({key} < {lo}ULL || {key} > {hi}ULL || {key} % {step}ULL) return emitOpError("invalid {key}");'
            )
            value = f"{accessor}.zext({width})" if wide else f"{accessor}.getZExtValue()"
            words[group] += f" | ({value} << {offset})"
        for mask, match in op["shadow"]:
            checks.append(
                f'if ((encodeWords().front() & {literal(mask)}) == {literal(match)}) return emitOpError("shadowed encoding");'
            )
        packed = ", ".join(words.values())
        table.extend(
            [
                f"  let extraClassDeclaration = [{{ ::mlir::LogicalResult verifyFields(); {result} encodeWords(); }}];",
                "  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {",
                *checks,
                "return ::mlir::success(); }",
                f"{result} $cppClass::encodeWords() {{ return {{{packed}}}; }} }}];",
                "  let hasVerifier = 1;",
                "}",
            ]
        )
        module.extend(
            [
                "@irdl_op_definition",
                f"class {cls}(IRDLOperation):",
                f"    {doc!r}",
                f'    name = "{target}.{name}"',
                *(["    before = opt_operand_def(State)", "    after = opt_result_def(State)"] if rules else []),
                *(["    registers = var_operand_def(IntegerType(64))"] if registers else []),
                *(f"    {key} = attr_def(IntegerAttr[U64])" for key in attrs),
                "    def encoded(self):",
                f'        op = catalog["operations"]["{name}"]',
                '        values = {key: self.attributes[key].value.data for key in op["attributes"]}',
                '        return encode_operation(catalog["instructions"], op, values)',
                "    def verify_(self):",
                *([f"        if len(self.registers) not in (0, {registers}):",
                   f'            raise VerifyException("takes {registers} register values or none")'] if registers else []),
                "        try:",
                "            self.encoded()",
                "        except ValueError as error:",
                "            raise VerifyException(str(error)) from error",
                "",
            ]
        )
        values = {key: lo + (-lo % step) for key, (lo, _, step, *_) in attrs.items()}
        encode_operation(design.isa["instructions"], op, values)
        fields = ", ".join(f"{k} = {v} : ui64" for k, v in values.items())
        fixtures.append(f'  "{target}.{name}"() {{{fields}}} : () -> ()')
        if rules and not rules[op["mode"]].get("access"):
            straight_line.append((f'"{target}.{name}"', fields, rules[op["mode"]].get("redirect", False)))
    module.append(
        f'Machine = Dialect("{target}", ['
        + ", ".join("Inst_" + n for n in ops)
        + (" , Start], [State])" if rules else "], [])")
    )
    catalog = dict(
        schema="merlin.machine",
        target=design.name,
        design_sha256=design.sha256,
        isa_sha256=isa_digest(design),
        instructions=design.isa["instructions"],
        operations=ops,
    )
    if "controllers" in design.isa:
        catalog["controllers"] = design.isa["controllers"]
    if rules:
        catalog.update(delay_slots=design.isa["stream"]["delay_slots"], stream_rules=rules)
    native = [
        '#include "mlir/Parser/Parser.h"',
        '#include "mlir/IR/BuiltinOps.h"',
        '#include "mlir/Bytecode/BytecodeOpInterface.h"',
        '#include "mlir/IR/Builders.h"',
        '#include "mlir/IR/DialectImplementation.h"',
        '#include "mlir/Tools/mlir-opt/MlirOptMain.h"',
        '#include "MachineDialect.h.inc"',
        *(['#include "llvm/ADT/TypeSwitch.h"', '#include "mlir/IR/OpImplementation.h"',
           "#define GET_TYPEDEF_CLASSES", '#include "MachineTypes.h.inc"',
           "#define GET_TYPEDEF_CLASSES", '#include "MachineTypes.cpp.inc"'] if rules else []),
        "#define GET_OP_CLASSES",
        '#include "MachineOps.h.inc"',
        '#include "MachineDialect.cpp.inc"',
        "#define GET_OP_CLASSES",
        '#include "MachineOps.cpp.inc"',
        f"using namespace {target};",
        "void Machine::initialize() {", *(["addTypes<StateType>();"] if rules else []), "addOperations<",
        "#define GET_OP_LIST",
        '#include "MachineOps.cpp.inc"',
        ">(); }",
        *(
            f"mlir::LogicalResult Inst_{n}::verify() {{ return verifyFields(); }}"
            for n in ops
        ),
        *([stream.native_stream(target, ops, rules, catalog["delay_slots"])] if rules else []),
        "int main(int argc, char **argv) { mlir::DialectRegistry r; r.insert<Machine>();",
        'if (argc == 3 && (llvm::StringRef(argv[1]) == "--encode" || llvm::StringRef(argv[1]) == "--encode-words")) { mlir::MLIRContext ctx(r);',
        "auto module = mlir::parseSourceFile<mlir::ModuleOp>(argv[2], &ctx); if (!module) return 1;",
        *(['if (llvm::StringRef(argv[1]) == "--encode" && !verifyStream(*module)) return 1;'] if rules else []),
        f"module->walk([&](mlir::Operation *op) {{ {result} words;",
        *(
            f"if (auto inst = llvm::dyn_cast<Inst_{n}>(op)) words = inst.encodeWords();"
            for n in ops
        ),
        'if (!words.empty()) { llvm::outs() << op->getName(); for (const auto &word : words) { llvm::outs() << " ";',
        'word.print(llvm::outs(), false); }' if wide else 'llvm::outs() << word; }',
        'llvm::outs() << "\\n"; } }); return 0; }',
        'return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "machine verifier", r)); }',
    ]
    files = {
        "dialect/isa/Machine.td": "\n".join(table),
        "dialect/isa/machine.py": "\n".join(module),
        "dialect/isa/machine.json": json.dumps(catalog, indent=1),
        "dialect/isa/machine-opt.cpp": "\n".join(native),
        "dialect/isa/CMakeLists.txt": CMAKE.replace("add_public_tablegen_target", (
            "mlir_tablegen(MachineTypes.h.inc -gen-typedef-decls)\n"
            "mlir_tablegen(MachineTypes.cpp.inc -gen-typedef-defs)\n" if rules else ""
        ) + "add_public_tablegen_target"),
        "tests/machine/all.mlir": "module {\n" + "\n".join(fixtures) + "\n}",
    }
    if straight_line:
        state = "!" + target + ".state"
        ordinary = next((inst for inst in straight_line if not inst[2]), None)
        transfer = next((inst for inst in straight_line if inst[2]), None)
        if ordinary:
            sequence = [transfer, *([ordinary] * catalog["delay_slots"])] if transfer else [ordinary]
            lines = ['module {', f'  %s0 = "{target}.start"() : () -> {state}']
            for i, (op, fields, _) in enumerate(sequence):
                lines.append(f"  %s{i+1} = {op}(%s{i}) {{{fields}}} : ({state}) -> {state}")
            files["tests/machine/stream.mlir"] = "\n".join([*lines, "}"])
    tiles = virtual.virtual_files(design)
    if tiles:
        files.update(tiles)
        files["tools/run_tile.py"] = Path(__file__).with_name("tile_runner.py").read_text()
        files["dialect/tile/tile-opt.cpp"] = virtual.native_driver(design.name)
        files["dialect/isa/CMakeLists.txt"] += '\nif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tile/Tile.td")\n' + virtual.TILE_CMAKE + "endif()\n"
    # The agent can run the generated fixture in a standalone OOT checkout.
    checker = Path(__file__).with_name("machine_check.py").read_text()
    files["tests/machine/test_machine.py"] = checker + (
        "\n\ndef test_machine():\n    import os\n"
        "    check(Path(__file__).resolve().parents[2], os.environ.get('MACHINE_OPT'))"
    )
    return {path: content + "\n" for path, content in files.items()}


def generate_machine(design, out: Path):
    files = machine_files(design)
    out.mkdir(parents=True, exist_ok=False)
    for path, content in files.items():
        dest = out / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content)


CMAKE = """cmake_minimum_required(VERSION 3.20)
project(MachineDialect LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(MLIR REQUIRED CONFIG)
list(APPEND CMAKE_MODULE_PATH ${MLIR_CMAKE_DIR} ${LLVM_CMAKE_DIR})
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS} ${CMAKE_CURRENT_BINARY_DIR})
set(LLVM_TARGET_DEFINITIONS Machine.td)
mlir_tablegen(MachineOps.h.inc -gen-op-decls)
mlir_tablegen(MachineOps.cpp.inc -gen-op-defs)
mlir_tablegen(MachineDialect.h.inc -gen-dialect-decls)
mlir_tablegen(MachineDialect.cpp.inc -gen-dialect-defs)
add_public_tablegen_target(MachineIncGen)
add_executable(machine-opt machine-opt.cpp)
add_dependencies(machine-opt MachineIncGen)
llvm_update_compile_flags(machine-opt)
target_link_libraries(machine-opt PRIVATE MLIROptLib MLIRIR)"""
