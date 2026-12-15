"""Read and verify an author-written checked schedule."""

from pathlib import Path

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

TOOLS = (
    ToolSpec("schedule", "Verify checked dense schedule IR", Transport.BROKER, module=__name__, actions=(
        Action("schedule_verify", "Parse and verify an authored dense schedule.", ("verify",),
               (Param("schedule", "path", "MLIR schedule from the workspace", positional=True, required=True),)),
    )),
)


def register(commands):
    verify = commands.add_parser("verify")
    verify.add_argument("schedule", type=Path)
    verify.set_defaults(func=_verify)


def _verify(args):
    from merlin.compiler.frontend.ir import print_generic
    from merlin.compiler.dialects.schedule import PlanOp
    from merlin.compiler.target.systolic.dense.plans import parse_dense_schedule_plan

    module = parse_dense_schedule_plan(args.schedule.read_text())
    module.verify()
    if not any(isinstance(op, PlanOp) for op in module.ops):
        raise ValueError("expected a checked schedule plan")
    print(print_generic(module))
