"""Generate stream checks from register spans, control-transfer operand roles and register access rules."""


def stream_rules(isa):
    if "stream" not in isa:
        return {}
    contract = isa["stream"]
    if (not isinstance(contract, dict)
            or set(contract) - {"delay_slots", "redirect_offset_unit", "aligned_register_files", "register_access"}
            or type(contract.get("delay_slots")) is not int or contract["delay_slots"] < 0):
        raise ValueError("invalid machine stream contract")
    modes = {mode["id"]: mode for mode in isa["instructions"]}
    unit = contract.get("redirect_offset_unit")
    if contract["delay_slots"] and (not isinstance(unit, str) or not any(
        d.get("unit") == unit for mode in modes.values() for d in mode.get("operand_domains", ())
    )):
        raise ValueError("stream delay slots need a declared control-transfer offset unit")
    aligned = contract.get("aligned_register_files", [])
    if not isinstance(aligned, list) or not all(isinstance(a, str) for a in aligned) or not set(aligned) <= {
        r["register_file"] for mode in modes.values() for r in mode.get("register_operands", ())
    }:
        raise ValueError("unknown aligned register file")
    access = contract.get("register_access")
    if access is not None:
        if not isinstance(access, dict) or set(access) != {"index_unit", "writable", "read_only", "zero_source_reads"}:
            raise ValueError("invalid register access declaration")
        indexes = {m["id"]: f for m in modes.values() for f in m["operands"] if f.get("unit") == access["index_unit"]}
        if (not all(isinstance(access[k], list) for k in ("writable", "read_only"))
                or not isinstance(access["zero_source_reads"], dict)):
            raise ValueError("invalid physical register access domains")
        addresses = access["writable"] + access["read_only"]
        if (not indexes or any(type(v) is not int or not 0 <= v < (1 << f["width"])
                               for f in indexes.values() for v in addresses) or len(set(addresses)) != len(addresses)):
            raise ValueError("invalid physical register access domains")
        for mode, source in access["zero_source_reads"].items():
            if mode not in indexes or source not in {f["name"] for f in modes[mode]["operands"]}:
                raise ValueError("unknown register read mode or source operand")
    rules = {}
    for mode in modes.values():
        rule = {}
        if unit and any(d["unit"] == unit for d in mode.get("operand_domains", ())):
            rule["redirect"] = True
        rule["align"] = {}
        fields = {f["name"] for f in mode["operands"]}
        for reg in mode.get("register_operands", ()):
            if reg["register_file"] in aligned:
                if reg["field"] not in fields or type(reg["span"]) is not int or reg["span"] < 1:
                    raise ValueError("invalid aligned register operand or span")
                if reg["span"] > 1:
                    rule["align"]["word_" + reg["field"]] = reg["span"]
        for field in mode["operands"]:
            if access and field.get("unit") == access["index_unit"]:
                source = access["zero_source_reads"].get(mode["id"])
                rule["access"] = {"field": "word_" + field["name"], "writable": access["writable"],
                                  "read_only": access["read_only"], "source": "word_" + source if source else None}
        rules[mode["id"]] = rule
    return rules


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


def native_stream(target, ops, rules, slots):
    checks = []
    for name, descriptor in ops.items():
        rule = rules[descriptor["mode"]]
        guard = []
        for key, alignment in rule["align"].items():
            guard.append(f'if (field("{key}") % {alignment}) return fail("unaligned register group");')
        if access := rule.get("access"):
            guard.append(f'auto address = field("{access["field"]}");')
            allowed = [f"address == {v}" for v in access["writable"]]
            if access["source"]:
                read_only = " || ".join(f"address == {v}" for v in access["read_only"]) or "false"
                allowed.append(f'(({read_only}) && field("{access["source"]}") == 0)')
            guard.append('if (!(' + (' || '.join(allowed) or 'false') + ')) return fail("unsupported register access");')
        if rule.get("redirect"):
            guard.append("redirect = true;")
        if guard:
            checks.append(f'    if (name == "{target}.{name}") {{\n      ' + "\n      ".join(guard) + "\n    }")
    return """
static bool verifyStream(mlir::ModuleOp module) {
  mlir::Value previous;
  unsigned slots = 0, count = 0;
  auto fail = [&](llvm::StringRef message) { module.emitError(message); return false; };
  if (module->hasAttr("MARKER.generated_from_virtual"))
    return fail("a generated schedule requires separate timing verification");
  for (auto &op : module.getBody()->getOperations()) {
    auto name = op.getName().getStringRef();
    if (!previous) {
      if (name != "TARGET.start") return fail("expected a leading machine start");
      previous = op.getResult(0);
      continue;
    }
    if (op.getName().getDialectNamespace() != "TARGET" || op.getNumRegions() ||
        op.getNumOperands() != 1 || op.getOperand(0) != previous || op.getNumResults() != 1)
      return fail("expected a flat, linear machine state chain");
    auto field = [&](llvm::StringRef key) { return op.getAttrOfType<mlir::IntegerAttr>(key).getValue().getZExtValue(); };
    bool redirect = false;
CHECKS
    if (redirect && slots) return fail("control transfer in delay slot");
    if (redirect) slots = SLOTS;
    else if (slots) --slots;
    previous = op.getResult(0);
    ++count;
  }
  return (count && !slots) || fail("empty stream or missing delay-slot instruction");
}
""".replace("MARKER", target.removesuffix("_isa")).replace("TARGET", target).replace("CHECKS", "\n".join(checks)).replace("SLOTS", str(slots))
