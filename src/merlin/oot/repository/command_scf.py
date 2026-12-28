"""Publish the exact SCF supplied to a placed dispatch's target emitter."""

from pathlib import Path

from xdsl.dialects.llvm import LLVM
from xdsl.utils.exceptions import ParseError, VerifyException

from merlin.common.digest import sha256_bytes, sha256_file, sha256_text, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.ir.certificates import ir_digest

FILENAME = "command-scf-lowering.json"
SCHEMA = "merlin.oot.command_scf.v2"
FIELD = "command_scf"


def publish(out, dispatch, index, routine, kernel, module, *, ports, schedule=None):
    """Save the exact plan and SCF supplied to the target emitter."""
    relative = Path("command-scf") / str(index)
    directory = out / relative
    directory.mkdir(parents=True, exist_ok=False)
    plan, scf = directory / "command-plan.txt", directory / "commands.mlir"
    plan.write_text(kernel.text())
    scf.write_text(ir.print_generic(module) + "\n")
    result = {
        "dispatch": index,
        "dispatch_sha256": ir_digest(dispatch.function),
        "routine": routine,
        "ports": list(ports),
        "plan": {"path": (relative / plan.name).as_posix(), "sha256": sha256_file(plan)},
        "ir": {"path": (relative / scf.name).as_posix(), "sha256": sha256_file(scf)},
    }
    if schedule is not None:
        decision = directory / "schedule.mlir"
        decision.write_text(schedule)
        result["schedule"] = {"path": (relative / decision.name).as_posix(), "sha256": sha256_file(decision)}
    return result


def _artifact_path(out, artifact):
    if not isinstance(artifact, dict) or artifact.keys() != {"path", "sha256"}:
        raise ValueError("command plan and IR must declare an output path and digest")
    name = Path(artifact["path"])
    path = (out / name).resolve()
    if name.is_absolute() or ".." in name.parts or not path.is_relative_to(out.resolve()) or not path.is_file():
        raise ValueError("command plan and IR must be files inside the compile directory")
    return path


def _read(out, artifact):
    path = _artifact_path(out, artifact)
    content = path.read_bytes()
    if sha256_bytes(content) != artifact["sha256"]:
        raise ValueError(f"{artifact['path']} differs from its compile receipt digest")
    return content.decode()


def _published_row(receipt, dispatch):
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
    return data, selected


def read_published(receipt, *, dispatch=None):
    """Recover one recorded command module from a verified publication directory."""
    _, selected = _published_row(receipt, dispatch)
    return _read(Path(receipt).parent, selected.get("ir"))


def export_published(receipt, destination):
    """Copy only the digest-bound command evidence from a checked compile."""
    import json
    from shutil import copyfile

    receipt = Path(receipt)
    data = json.loads(receipt.read_text())
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("expected a verified command-SCF receipt")
    files = {}
    for item in [*data["emission_artifacts"].values(),
                 *(row[key] for row in data["dispatches"]
                   for key in ("schedule", "plan", "ir") if key in row)]:
        path = _artifact_path(receipt.parent, item)
        if sha256_file(path) != item["sha256"]:
            raise ValueError(f"{item['path']} differs from its compile receipt digest")
        name = Path(item["path"])
        if name == Path(FILENAME):
            raise ValueError("command evidence cannot replace its publication receipt")
        files[name] = path
    destination.mkdir(parents=True, exist_ok=False)
    for name, path in files.items():
        output = destination / name
        output.parent.mkdir(parents=True, exist_ok=True)
        copyfile(path, output)
    write_pretty_json(destination / FILENAME, data)


def check_applied(receipt, proposal, *, dispatch=None):
    """Recheck an authored proposal and the current files recorded by a compiler."""
    from merlin.compiler.dialects.runtime import get_dialect
    from merlin.compiler.schedule.commands.parse import parse_command_schedule
    from merlin.compiler.target.common.loops.scf_commands import verify_scf_materialization
    from merlin.compiler.target.systolic.dense.plans import check_dense_schedule_proposal, dense_schedule_text

    directory = Path(receipt).parent
    data, row = _published_row(receipt, dispatch)
    kernel = parse_command_schedule(_read(directory, row.get("plan")))
    authored, source = check_dense_schedule_proposal(proposal, kernel=kernel)
    selected, selected_source = check_dense_schedule_proposal(_read(directory, row.get("schedule")))
    canonical = dense_schedule_text(authored)
    if source != selected_source or source != row.get("dispatch_sha256") or canonical != dense_schedule_text(selected):
        raise ValueError("the compiler receipt records a different bound schedule proposal")
    module = ir.parse(_read(directory, row.get("ir")), dialects=(LLVM, get_dialect()))
    checked = verify_scf_materialization(module, kernel)
    if checked != row.get("verification"):
        raise ValueError("command SCF replay differs from the compile receipt")
    artifacts = data.get("emission_artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("command SCF receipt has no emitted artifacts")
    for artifact in artifacts.values():
        if sha256_file(_artifact_path(directory, artifact)) != artifact["sha256"]:
            raise ValueError(f"{artifact['path']} differs from its compile receipt digest")
    return {"dispatch": row["dispatch"], "dispatch_sha256": source, "routine": row["routine"],
            "proposal_sha256": sha256_text(canonical), **checked}


def verify(out, record, source, design, *, defined, emitted, dialects=(), input_sha256=None):
    """Replay plan materialization and bind the exact SCF and tensor ABI to a real device routine."""
    from merlin.compiler.dialects.runtime import get_dialect
    from merlin.compiler.schedule.commands.parse import parse_command_schedule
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
        if not isinstance(row, dict) or row.keys() - {"schedule"} != required:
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
        kernel = parse_command_schedule(_read(out, row["plan"]))
        if "schedule" in row:
            from merlin.compiler.target.systolic.dense.plans import check_dense_schedule_proposal

            _, binding = check_dense_schedule_proposal(_read(out, row["schedule"]), kernel=kernel)
            if binding != row["dispatch_sha256"]:
                raise ValueError("authored schedule binds a different placed dispatch")
        inputs, outputs = tuple(dispatch.call.operands), tuple(dispatch.call.results)
        types = [value.type for value in (*inputs, *outputs)]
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
