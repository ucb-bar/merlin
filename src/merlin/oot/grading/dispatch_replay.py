"""Replay compiler binding checks and inspect paired evaluator evidence without running a candidate."""

from collections import Counter
from pathlib import Path
from struct import error as StructError
from subprocess import TimeoutExpired

from xdsl.dialects.llvm import FuncOp
from xdsl.utils.exceptions import ParseError, VerifyException

from merlin.common.digest import canonical_sha256, is_sha256, sha256_file, sha256_text
from merlin.compiler.frontend import ir
from merlin.oot.repository.dispatch_checks import requirements, verify, verify_program

from . import measurement as receipts


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _file(directory, name):
    path = (directory / name).resolve(strict=True)
    _require(path.is_relative_to(directory) and path.is_file(), "artifact outside evidence directory")
    return path


def verify_bindings(directory, program, design, *, contracts=None, placement=None):
    """Rebuild the host and device bindings from the prepared input and compiled stages."""
    def read(name):
        return receipts.read(_file(directory, name))

    lowering = read("input.lowering.json")
    _require(lowering["units"] == {design.name: design.sha256}, "different design")
    _require(lowering["normalized"]["prepared_sha256"] == program["sha256"], "different prepared program")
    source = _file(directory, "input.interface.mlir").read_text()
    _require(sha256_text(source) == lowering["interface"]["sha256"], "changed interface")
    record = read("compile.json")
    host = _file(directory, record["host_graph"]).read_text()
    stage = record["stages"][-1]
    _require(stage["level"] == "llvm", "unsupported final IR")
    final = _file(directory, stage["ir"]).read_text()
    module = ir.parse_stage(final)
    symbols = {op.sym_name.data for op in module.ops if isinstance(op, FuncOp) and op.body.blocks}
    proof = verify_program(source, host, record["program_bindings"], device_symbols=symbols)
    _require(proof and record["program_bindings"], "no program binding")
    proof["device_ir_sha256"] = sha256_text(final)
    _require(proof == read("program-schedule-lowering.json"), "program binding proof changed")
    needed = requirements(source, contracts=contracts, placement=placement)
    _require(record.get("dispatch_lowerings", {}) == {str(i): record["program_bindings"][str(i)] for i in needed},
             "program and dispatch bindings disagree")
    special = verify(needed, host, record, module, device_sha256=sha256_text(final))
    if special:
        _require(special == read("dispatch-lowering.json"), "dispatch proof changed")
    return {"interface_sha256": sha256_text(source), "device_ir_sha256": sha256_text(final),
            "bindings": record["program_bindings"], "schedules": [s["schedule"] for s in special],
            "proof_sha256": canonical_sha256([proof, special])}


def _counter(unit, row, identity):
    outcome = row["outcome"]
    cycles, profile = outcome["cycles"], outcome["profile"]
    _require(outcome["passed"] is True and outcome["reused"] is False and not outcome["pruned"]
             and receipts.genuine_cycles(cycles), "missing independent successful measurement")
    elf = _file(unit, outcome["elf"])
    timing = _file(unit, profile["report"])
    digest = sha256_file(elf)
    data = receipts.read(timing)
    _require(data["functional_status"] == "PASS" and data["execution_completed"] is True
             and data["timing_complete"] is True and profile["timing_complete"] is True, "incomplete execution")
    _require(profile["model_sha256"] == data["model_sha256"] == identity["engine"]["sha256"]["model"],
             "different timing model")
    scope = receipts.counter_scope(data)
    _require(scope and scope == row["scope"], "unbound counter window")
    _require(digest == outcome["sha256"] == data["elf_sha256"] == scope["elf_sha256"], "changed executable")
    _require(data["scope_sha256"] == scope["scope_sha256"], "different counter scope")
    window = data["counter_windows"][scope.get("occurrence", 0)]
    _require(cycles == data["estimated_cycles"] == profile["estimated_cycles"] == window["estimated_cycles"],
             "cycle count disagreement")
    evidence = _file(unit, timing.stem + "-scope-evidence.json")
    _require(sha256_file(evidence) == scope["evidence_sha256"], "changed scope evidence")
    observed = receipts.read(evidence)
    _require(all(observed[k] == scope[k] for k in ("elf_sha256", "begin_pc", "end_pc"))
             and all(observed[k] == v for k, v in identity["run"]["scope"].items()), "scope mismatch")
    return {"cycles": cycles, "instructions": window.get("instructions"), "elf_sha256": digest, "timing_sha256": sha256_file(timing),
            "capture_sha256": sha256_file(_file(unit, "capture.bin")),
            "harness_sha256": sha256_file(_file(unit, "harness.c"))}


def _addresses(unit, outcome, bindings):
    from merlin.tools.cca.lifting import load_elf

    image = load_elf(_file(unit, outcome["elf"]))
    _require(image.kind == "elf" and image.sha256 == outcome["sha256"], "expected the measured ELF")
    result = {}
    for symbol in bindings.values():
        address = image.symbols.get(symbol)
        _require(address is not None and any(start <= address < stop for start, stop in image.code),
                 f"missing executable entry for {symbol}")
        result[symbol] = address
    return result


def _arm(root, manifest, index, side, design):
    identity = manifest["identity"]
    program = identity["programs"][index]
    receipt = _file(root, f"receipts/{side}/{index:04d}.json")
    row = receipts.read(receipt)
    _require(row["status"] == "finished" and row["measurement_sha256"] == manifest["sha256"]
             and row["side"] == side and row["case"] == program["name"], "wrong or unfinished receipt")
    result = row["outcome"]
    _require((result["program"], result["family"], result["shape"]) ==
             (program["name"], program["family"], program["shape"]), "workload mismatch")
    unit = root / side / f"{index:03d}"
    _require(unit.resolve() == unit and (unit / "compile").resolve() == unit / "compile", "redirected case")
    counters = _counter(unit, row, identity)
    proof = verify_bindings(unit / "compile", program, design)
    return {"receipt_sha256": sha256_file(receipt), **counters, **proof,
            "entry_addresses": _addresses(unit, result, proof["bindings"])}


def replay(root: Path, design) -> dict:
    """One observation per case. A historical measurement cannot select a new schedule."""
    root = root.resolve()
    manifest = receipts.read(_file(root, receipts.INDEX))
    identity = manifest["identity"]
    _require(manifest["schema"] == receipts.SCHEMA and manifest["sha256"] == canonical_sha256(
        {"schema": receipts.SCHEMA, "identity": identity}), "measurement identity mismatch")
    _require(identity["protocol"] in (receipts.FIRST_PROTOCOL, receipts.WARM_PROTOCOL), "unknown protocol")
    _require(identity["engine"]["pinned"] is True and identity["engine"]["state"] == "match"
             and is_sha256(identity["engine"]["sha256"]["model"]), "unqualified timing model")
    _require(len(identity["toolchains"]) == 2 and identity["toolchains"][0] == identity["toolchains"][1],
             "different toolchains")
    _require(identity["programs"], "empty measurement")
    _require(all(is_sha256(p["sha256"]) for p in identity["programs"]), "invalid prepared program digest")
    cases = []
    for index, program in enumerate(identity["programs"]):
        case = {"index": index, "program": program}
        cases.append(case)
        try:
            for side in ("baseline", "candidate"):
                case[side] = _arm(root, manifest, index, side, design)
            a, b = case["baseline"], case["candidate"]
            _require(a["harness_sha256"] == b["harness_sha256"] and a["capture_sha256"] == b["capture_sha256"],
                     "different harness or inputs")
            if a["elf_sha256"] == b["elf_sha256"]:
                case.update(status="identical_binary")
            else:
                case.update(status="paired", speedup=a["cycles"] / b["cycles"])
        except (KeyError, TypeError, IndexError, AttributeError, OSError, ValueError, StructError,
                ParseError, VerifyException, TimeoutExpired) as error:
            case.update(status="refused", reason=str(error)[:300])
    return {"schema": "merlin.dispatch_replay.v1", "design_sha256": design.sha256,
            "measurement_sha256": manifest["sha256"], "protocol": identity["protocol"],
            "model_sha256": identity["engine"]["sha256"]["model"],
            "baseline": identity["baseline"], "candidate": identity["candidate"],
            "scope": "archived binding proofs and evaluator receipts", "recommendation": None,
            "counts": dict(Counter(case["status"] for case in cases)), "cases": cases}
