"""Inspect placed program schedules and verify device schedule plans."""

import json
from pathlib import Path


def register(commands):
    verify = commands.add_parser("verify", help="Verify a dense device schedule")
    verify.add_argument("schedule", type=Path)
    verify.set_defaults(func=_verify)

    placed = commands.add_parser("program", help="Inspect the ordered schedule of a placed MLIR program")
    placed.add_argument("source", type=Path)
    placed.add_argument("--schedule", type=Path)
    placed.add_argument("--out", type=Path)
    placed.set_defaults(func=_program)


def _verify(args):
    from merlin.compiler.dialects.schedule import PlanOp
    from merlin.compiler.frontend.ir import print_generic
    from merlin.compiler.target.systolic.dense.plans import parse_dense_schedule_plan

    module = parse_dense_schedule_plan(args.schedule.read_text())
    module.verify()
    if not any(isinstance(op, PlanOp) for op in module.ops):
        raise ValueError("expected a checked schedule plan")
    print(print_generic(module))


def _program(args):
    from merlin.common.digest import write_pretty_json
    from merlin.compiler.frontend import ir
    from merlin.compiler.schedule import program

    module = ir.parse_stage(args.source.read_text())
    checked = program.read(args.schedule.read_text(), module) if args.schedule else program.build(module)
    record = checked.record()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / program.FILENAME).write_text(checked.text)
        write_pretty_json(args.out / "program-schedule.json", record)
    print(json.dumps(record, indent=2))
