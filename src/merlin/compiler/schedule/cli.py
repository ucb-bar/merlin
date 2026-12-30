"""Inspect placed program schedules and verify device schedule plans."""

import json
from pathlib import Path


def register(commands):
    verify = commands.add_parser("verify", help="Check an executable dense schedule proposal")
    verify.add_argument("schedule", type=Path)
    verify.add_argument("--source", type=Path, help="also check the claimed binding against placed MLIR")
    verify.add_argument("--dispatch", type=int, help="lexical dispatch index in the placed input")
    verify.set_defaults(func=_verify)

    applied = commands.add_parser("applied", help="Recheck a proposal against a compiler's SCF emission receipt")
    applied.add_argument("schedule", type=Path)
    applied.add_argument("--receipt", required=True, type=Path)
    applied.add_argument("--dispatch", type=int)
    applied.set_defaults(func=_applied)

    commands_ir = commands.add_parser("commands", help="Check storage lifetimes and event dependencies in SCF commands")
    commands_ir.add_argument("source", type=Path)
    commands_ir.add_argument("--effects", action="store_true", help="show verified lexical event edges and storage ranges")
    commands_ir.add_argument("--physical-storage", action="store_true",
                             help="check exact local Stage ranges from constant command operands and bound RTL")
    commands_ir.add_argument("--design", type=Path, help="also check explicit waits against the target spec")
    commands_ir.add_argument("--facts", type=Path, help="CIRCT facts for the selected target")
    commands_ir.add_argument("--commands", type=Path, help="target command bindings for those CIRCT facts")
    commands_ir.add_argument("--receipt", action="store_true",
                             help="read an OOT command-SCF verification receipt and verify its published IR")
    commands_ir.add_argument("--dispatch", type=int, help="lexical routine index in commands MLIR or an OOT command-SCF receipt")
    commands_ir.add_argument("--stream-out", type=Path, help="write the bounded buffer-relative operand stream")
    commands_ir.set_defaults(func=_commands)

    products = commands.add_parser("products", help="Replay the OOT commands level for matrix products")
    products.add_argument("source", type=Path, help="MLIR from the commands level of the OOT pipeline")
    products.add_argument("--design", required=True, type=Path)
    products.add_argument("--before", type=Path, help="commands MLIR before a pass whose result is being checked")
    products.set_defaults(func=_products)

    dma = commands.add_parser("dma", help="Lower native Affine and verify tagged SCF/MemRef transfers")
    dma.add_argument("source", type=Path, help="Affine DMA input or SCF/MemRef after lower-affine")
    dma.add_argument("--out", required=True, type=Path)
    pipeline = dma.add_mutually_exclusive_group()
    pipeline.add_argument("--pipeline", action="store_true", help="first run upstream affine-pipeline-data-transfer")
    pipeline.add_argument("--overlap", action="store_true", help="try overlapping checked static SCF DMA transfers")
    dma.add_argument("--external-buffers-disjoint", action="store_true",
                     help="declare pairwise disjoint caller buffers")
    dma.add_argument("--max-operations", type=int, default=100_000)
    dma.add_argument("--host", action="store_true", help="emit the verified eager host fallback")
    dma.set_defaults(func=_dma)

    transform = commands.add_parser("transform", help="Apply a named MLIR Transform sequence to a payload")
    transform.add_argument("source", type=Path)
    transform.add_argument("--sequence", required=True, type=Path)
    transform.add_argument("--out", required=True, type=Path)
    transform.set_defaults(func=_transform)

    placed = commands.add_parser("program", help="Inspect the ordered schedule of a placed MLIR program")
    placed.add_argument("source", type=Path)
    placed.add_argument("--schedule", type=Path)
    placed.add_argument("--group", action="append", type=int, default=[],
                        metavar="INDEX", help="a lexical dispatch index in one checked group (repeat for each member)")
    placed.add_argument("--group-ports", action="store_true", help="explain ownership of each selected group port")
    placed.add_argument("--group-candidates", action="store_true", help="list structurally legal connected groups")
    placed.add_argument("--out", type=Path)
    placed.set_defaults(func=_program)

    rolling = commands.add_parser("rolling", help="Check rolling-window MLIR against its placed dispatch and plan")
    rolling.add_argument("source", type=Path, help="the placed MLIR fed to the backend")
    rolling.add_argument("schedule", type=Path, help="the emitted rolling-window MLIR")
    rolling.add_argument("--compile-record", required=True, type=Path, help="the backend record with the original plan")
    rolling.add_argument("--dispatch", type=int, default=0, help="position of the dispatch in the placed program")
    rolling.set_defaults(func=_rolling)


def _verify(args):
    from xdsl.utils.exceptions import ParseError, VerifyException

    from merlin.compiler.frontend import ir
    from merlin.compiler.ir.certificates import ir_digest
    from merlin.compiler.placement import outlined
    from merlin.compiler.target.systolic.dense.plans import check_dense_schedule_proposal

    try:
        proposal, binding = check_dense_schedule_proposal(args.schedule.read_text())
        if args.source is not None:
            module = ir.parse_stage(args.source.read_text())
            outlined.verify(module)
            sites = tuple(outlined.dispatches(module))
            index = 0 if args.dispatch is None and len(sites) == 1 else args.dispatch
            if index is None or not 0 <= index < len(sites):
                raise ValueError("select a lexical dispatch index in the placed input")
            if binding != ir_digest(sites[index].function):
                raise ValueError("schedule proposal binds a different placed dispatch")
        elif args.dispatch is not None:
            raise ValueError("--dispatch requires --source")
    except (OSError, ValueError, ParseError, VerifyException) as exc:
        raise SystemExit(f"schedule verify: {exc}") from None
    print(ir.print_generic(proposal))


def _applied(args):
    from merlin.oot.repository.command_scf import ERRORS, check_applied

    try:
        record = check_applied(args.receipt, args.schedule.read_text(), dispatch=args.dispatch)
    except ERRORS as exc:
        raise SystemExit(f"schedule applied: {exc}") from None
    if getattr(args, "broker_evidence", None) is not None:
        args.broker_evidence.update(record)
    print(json.dumps(record, indent=2))


def _program(args):
    from dataclasses import asdict

    from xdsl.utils.exceptions import ParseError, VerifyException

    from merlin.common.digest import write_pretty_json
    from merlin.compiler.frontend import ir
    from merlin.compiler.schedule import program

    try:
        module = ir.parse_stage(args.source.read_text())
        checked = program.read(args.schedule.read_text(), module) if args.schedule else program.build(module)
    except (OSError, ValueError, ParseError, VerifyException) as exc:
        raise SystemExit(f"schedule program: {exc}") from None
    record = checked.record()
    if args.group:
        try:
            group = program.group(checked, args.group)
        except ValueError as exc:
            raise SystemExit(f"schedule program: {exc}. Use --group-candidates to inspect admissible groups.") from None
        record["group"] = asdict(group)
        if args.group_ports:
            record["group_ports"] = program.group_ports(checked, group)
    elif args.group_ports:
        raise ValueError("--group-ports requires a checked --group")
    if args.group_candidates:
        candidates = program.group_candidates(checked)
        record["group_candidates"] = candidates | {"groups": [asdict(group) for group in candidates["groups"]]}
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / program.FILENAME).write_text(checked.text)
        write_pretty_json(args.out / "program-schedule.json", record)
    print(json.dumps(record, indent=2))


def _commands(args):
    from xdsl.dialects.llvm import LLVM
    from xdsl.utils.exceptions import ParseError, VerifyException

    from merlin.compiler.dialects.runtime import get_dialect
    from merlin.compiler.frontend import ir
    from merlin.compiler.target.common.loops.scf_commands import (
        describe_scf_commands,
        replay_scf_commands,
        select_program,
        verify_scf_commands,
        verify_scf_completion,
    )

    inspect = describe_scf_commands if args.effects else verify_scf_commands
    try:
        source = args.source
        if args.receipt:
            from merlin.oot.repository.command_scf import read_published

            command_text = read_published(source, dispatch=args.dispatch)
        else:
            command_text = source.read_text()
        module = ir.parse(command_text, dialects=(LLVM, get_dialect()))
        if not args.receipt:
            module = select_program(module, args.dispatch)
        report = inspect(module)
        options = (args.design, args.facts, args.commands)
        if any(options) or args.physical_storage:
            if not all(options):
                raise ValueError("target effect checks require --design, --facts and --commands together")
            from merlin.compiler.schedule.derive import from_design
            from merlin.contracts import load_design

            design = load_design(args.design)
            if args.physical_storage:
                from merlin.compiler.target.common.loops.physical_storage import verify_scf_command_storage

                checked = verify_scf_command_storage(module, design, args.facts, args.commands)
                report["physical_storage_binding"] = checked["physical_storage_binding"]
            else:
                machine = from_design(design, args.facts, args.commands)
                if not machine.syncs:
                    raise ValueError("target command bindings provide no qualified completion instructions")
                checked = verify_scf_completion(module, machine)
            report["completion_binding"] = checked["completion_binding"]
        if args.stream_out is not None:
            from merlin.common.digest import write_pretty_json

            stream = replay_scf_commands(module)
            write_pretty_json(args.stream_out, {"command_ir_sha256": report["command_ir_sha256"], "commands": stream})
            report["replayed_command_count"] = len(stream)
    except (OSError, ValueError, ParseError, VerifyException) as exc:
        raise SystemExit(f"schedule commands: {exc}") from None
    print(json.dumps(report, indent=2))


def _products(args):
    from merlin.common.digest import sha256_text
    from merlin.contracts import load_design
    from merlin.compiler.lower.checks import check_schedules

    try:
        source = args.source.read_text()
        before = args.before.read_text() if args.before is not None else None
        design = load_design(args.design)
        routines = check_schedules(before, source, design, profile=True)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"schedule products: {exc}") from None
    result = {"design_sha256": design.sha256, "commands_sha256": sha256_text(source), "routines": routines}
    if before is not None:
        result["before_sha256"] = sha256_text(before)
    if getattr(args, "broker_evidence", None) is not None:
        args.broker_evidence.update(result)
    print(json.dumps(result, indent=2))


def _dma(args):
    import tempfile

    from xdsl.utils.exceptions import ParseError, VerifyException

    from merlin.common.digest import sha256_file, sha256_text, write_pretty_json
    from merlin.compiler.frontend.ir import print_custom
    from merlin.compiler.schedule import dma
    from merlin.infra.processes import run
    from merlin.runtime.artifact import llvm_tool

    try:
        if args.out.exists():
            raise ValueError("DMA output directory must be new")
        source = args.source.read_text()
        tool = llvm_tool("mlir-opt")
        options = ("--affine-pipeline-data-transfer",) if args.pipeline else ()
        with tempfile.TemporaryDirectory(prefix="merlin-dma-") as scratch:
            path = Path(scratch) / "input.mlir"
            path.write_text(source)
            lowered = run([tool, path, *options, "--lower-affine", "--mlir-print-op-generic"],
                          timeout=120).output
        module = dma.parse_native_dma(lowered)
        bounds = dict(external_buffers_disjoint=args.external_buffers_disjoint, max_operations=args.max_operations)
        optimization = None
        if args.overlap:
            from merlin.compiler.frontend.ir import print_generic
            from merlin.compiler.schedule.dma_pipeline import overlap_transfers

            module, optimization = overlap_transfers(module, **bounds)
            if optimization["status"] == "applied":
                lowered = print_generic(module)
        host = None
        if args.host:
            host, proof = dma.lower_host(module, **bounds)
            host = print_custom(host)
        else:
            proof = dma.verify(module, **bounds)
        report = proof | {
            "input_sha256": sha256_text(source), "mlir_opt_sha256": sha256_file(tool),
            "passes": [*options, "--lower-affine"], "checked_ir": "dma.mlir",
        }
        if optimization is not None:
            report["optimization"] = optimization
        if host is not None:
            report["host_ir"] = "host.mlir"
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "dma.mlir").write_text(lowered)
        if host is not None:
            (args.out / "host.mlir").write_text(host)
        write_pretty_json(args.out / "dma-proof.json", report)
    except (OSError, RuntimeError, ValueError, ParseError, VerifyException) as exc:
        raise SystemExit(f"schedule dma: {exc}") from None
    print(json.dumps({key: value for key, value in report.items() if key != "events"}, indent=2))


def _transform(args):
    from subprocess import TimeoutExpired

    from merlin.common.digest import sha256_bytes, sha256_file, sha256_text, write_pretty_json
    from merlin.compiler.schedule.transform import apply_sequence
    from merlin.infra.toolchains import ToolNotFound
    from merlin.runtime.artifact import llvm_tool

    try:
        if args.out.exists():
            raise ValueError("Transform output directory must be new")
        source = args.source.read_bytes()
        sequence = sha256_file(args.sequence)
        tool = llvm_tool("mlir-opt")
        compiler = sha256_file(tool)
        transformed = apply_sequence(source.decode("utf-8"), args.sequence, tool=tool)
        if sha256_file(args.sequence) != sequence or sha256_file(tool) != compiler:
            raise ValueError("Transform sequence or tool changed during application")
        report = {"schema": "merlin.schedule.transform.v1", "input_sha256": sha256_bytes(source),
                  "sequence_sha256": sequence, "mlir_opt_sha256": compiler,
                  "output_sha256": sha256_text(transformed), "payload": "payload.mlir"}
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / report["payload"]).write_bytes(transformed.encode("utf-8"))
        write_pretty_json(args.out / "transform.json", report)
    except (OSError, ValueError, TimeoutExpired, ToolNotFound) as exc:
        raise SystemExit(f"schedule transform: {exc}") from None
    print(json.dumps(report, indent=2))


def _rolling(args):
    from merlin.oot.repository.rolling import check_schedule, placed_dispatch

    source = args.source.read_bytes().decode("utf-8")
    record = json.loads(args.compile_record.read_text())
    dispatch, emitted = placed_dispatch(source, record, args.dispatch)
    _, proof = check_schedule(dispatch, emitted, args.schedule.read_text())
    print(json.dumps(proof, indent=2))
