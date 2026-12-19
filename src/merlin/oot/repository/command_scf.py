"""Publish and check a placed dispatch's counted command plan and SCF emission input."""

from pathlib import Path

from xdsl.dialects.llvm import LLVM
from xdsl.utils.exceptions import ParseError, VerifyException

from merlin.common.digest import sha256_bytes, sha256_file, sha256_text, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.ir.certificates import ir_digest

FILENAME = "command-scf-lowering.json"
SCHEMA = "merlin.oot.command_scf.v1"
FIELD = "command_scf"


def publish(out, dispatch, index, routine, kernel, module, *, ports):
    """Save the exact plan and SCF supplied to the target emitter."""
    relative = Path("command-scf") / str(index)
    directory = out / relative
    directory.mkdir(parents=True, exist_ok=False)
    plan, scf = directory / "plan.kernel", directory / "commands.mlir"
    plan.write_text(kernel.text())
    scf.write_text(ir.print_generic(module) + "\n")
    return {
        "dispatch": index,
        "dispatch_sha256": ir_digest(dispatch.function),
        "routine": routine,
        "ports": list(ports),
        "plan": {"path": (relative / plan.name).as_posix(), "sha256": sha256_file(plan)},
        "ir": {"path": (relative / scf.name).as_posix(), "sha256": sha256_file(scf)},
    }


def _read(out, artifact):
    if not isinstance(artifact, dict) or artifact.keys() != {"path", "sha256"}:
        raise ValueError("command plan and IR must declare an output path and digest")
    name = Path(artifact["path"])
    path = (out / name).resolve()
    if name.is_absolute() or not path.is_relative_to(out.resolve()) or not path.is_file():
        raise ValueError("command plan and IR must be files inside the compile directory")
    content = path.read_bytes()
    if sha256_bytes(content) != artifact["sha256"]:
        raise ValueError(f"{name} differs from its compile receipt digest")
    return content.decode()


def read_published(receipt, *, dispatch=None):
    """Recover one recorded command module from a verified publication directory."""
    import json

    receipt = Path(receipt)
    data = json.loads(receipt.read_text())
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("expected an OOT command-SCF verification receipt")
    rows = data.get("dispatches")
    if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("invalid OOT command-SCF dispatch receipts")
    if dispatch is None:
        if len(rows) != 1:
            raise ValueError(f"select --dispatch from {[row.get('dispatch') for row in rows]}")
        selected, = rows
    else:
        matches = [row for row in rows if row.get("dispatch") == dispatch]
        if len(matches) != 1:
            raise ValueError(f"no unique command SCF was published for dispatch {dispatch}")
        selected, = matches
    return _read(receipt.parent, selected.get("ir"))


def verify(out, record, source, design, *, defined, emitted, dialects=(), input_sha256=None):
    """Replay plan materialization and bind the exact SCF and tensor ABI to a real device routine."""
    from merlin.compiler.dialects.runtime import get_dialect
    from merlin.compiler.schedule.kernel_ir.parse import parse_kernel
    from merlin.compiler.target.common.loops.scf_commands import verify_scf_materialization
    from merlin.oot.placement import PlacedProgram

    rows = record[FIELD]
    if not isinstance(rows, list) or not rows:
        raise ValueError("command_scf must list one or more emitted dispatches")
    if source is None or not isinstance(record.get("program_bindings"), dict):
        raise ValueError("command SCF publication requires placed source and verified singleton bindings")
    digest = sha256_text(source)
    if record.get("input_sha256") != digest or (input_sha256 is not None and input_sha256 != digest):
        raise ValueError("command SCF publication does not bind the exact placed input")
    dispatches = PlacedProgram(source, design, dialects=dialects).dispatches
    actual = []
    seen = set()
    required = {"dispatch", "dispatch_sha256", "routine", "ports", "plan", "ir"}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != required:
            raise ValueError("invalid command SCF publication")
        index, routine, ports = row["dispatch"], row["routine"], row["ports"]
        if type(index) is not int or not 0 <= index < len(dispatches) or index in seen:
            raise ValueError("command SCF requires a distinct lexical placed dispatch index")
        if (not isinstance(routine, str) or routine not in defined
                or record["program_bindings"].get(str(index)) != routine):
            raise ValueError("command SCF routine is missing or does not lower the selected dispatch")
        dispatch = dispatches[index]
        if row["dispatch_sha256"] != ir_digest(dispatch.function):
            raise ValueError("command SCF does not bind the selected dispatch function")
        inputs, outputs = tuple(dispatch.call.operands), tuple(dispatch.call.results)
        types = [value.type for value in (*inputs, *outputs)]
        kernel = parse_kernel(_read(out, row["plan"]))
        if (not isinstance(ports, list) or any(type(port) is not int for port in ports)
                or sorted(ports) != list(range(len(types))) or len(ports) != len(kernel.args)):
            raise ValueError("command SCF ports must bind every original dispatch operand and result once")
        for argument, port in zip(kernel.args, ports, strict=True):
            dtype = types[port]
            if (ir.element_type(dtype) != argument.dtype or tuple(dtype.get_shape()) != argument.shape
                    or argument.access != ("read" if port < len(inputs) else "write")):
                raise ValueError("command plan argument differs from its dispatch port type or access")
        module = ir.parse(_read(out, row["ir"]), dialects=(LLVM, get_dialect()))
        checked = verify_scf_materialization(module, kernel)
        seen.add(index)
        actual.append({**row, "verification": checked})
    artifacts = {}
    for role, name in emitted.items():
        path = (out / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(out.resolve()) or not path.is_file():
            raise ValueError(f"emitted {role} file is outside the compile directory or missing")
        artifacts[role] = {"path": Path(name).as_posix(), "sha256": sha256_file(path)}
    return {"schema": SCHEMA, "placed_sha256": digest, "design_sha256": design.sha256,
            "dispatches": sorted(actual, key=lambda row: row["dispatch"]), "emission_artifacts": artifacts}


def verify_and_write(out, record, source, design, *, defined, emitted, dialects=(), input_sha256=None):
    """Write the independently replayed static report beside the compile receipt."""
    receipt = verify(out, record, source, design, defined=defined, emitted=emitted,
                     dialects=dialects, input_sha256=input_sha256)
    write_pretty_json(out / FILENAME, receipt)
    return receipt


ERRORS = (OSError, ValueError, TypeError, KeyError, ParseError, VerifyException)
