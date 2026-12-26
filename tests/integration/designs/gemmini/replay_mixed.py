"""Rebuild trusted mixed-dispatch fixtures against the current spec and replay both simulators."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re
from shutil import copyfile

from conversion.input_to_matrix.command_pipeline import load_pipeline
from conversion.input_to_matrix.mixed import compile_mixed, supports_region
from merlin.common.digest import write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared, write
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.oot.repository import hooks, scaffold
from merlin.runtime.elf import replay_elf
from merlin.runtime.toolchain import Tools

SPEC = Path(__file__).resolve().parents[4] / "examples/designs/gemmini" / "spec"


def replay(source, dest):
    dest = dest.resolve()
    dest.mkdir(parents=True)
    design = load_design(SPEC)
    tools = Tools.find()

    def harness(path):
        capture = dest / path / "capture.bin"
        copyfile(source / path / "capture.bin", capture)
        copyfile(source / path / "harness.c", capture.with_name("harness.c"))
        asm = (source / path / "capture.S").read_text()
        asm = re.sub(r'(?m)^\.incbin "[^"]*capture\.bin"', lambda _: f'.incbin "{capture}"', asm)
        capture.with_suffix(".S").write_text(asm)
        return [capture.with_name("harness.c"), capture.with_suffix(".S")]

    def run(inputs, artifact, folder, reports):
        elf = folder / "forward.elf"
        if error := tools.link([*inputs, artifact], elf, host=True):
            raise ValueError(error)
        engines = ("spike", "spike-timing")
        record = replay_elf(elf, design.name, engines, folder / reports, design=SPEC.parent, tools=tools, timeout_s=120)
        if len(record["runs"]) != len(engines) or not all(row["passed"] for row in record["runs"]):
            raise ValueError(f"failed mixed replay in {folder}")

    path = Path("oot-commands-integration/nested-mixed-command-replay")
    matrix = dest / path
    for trips in ("trips-0", "trips-7"):
        (matrix / trips).mkdir(parents=True)
        copyfile(source / path / trips / "inputs.npz", matrix / trips / "inputs.npz")
    module = ir.parse((source / path / "placed.mlir").read_text())
    outlined.verify(module)
    outlined.stamp(module, {design.name: design.sha256})
    outlined.verify(module, [design])
    placed = matrix / "placed.mlir"
    placed.write_text(ir.print_custom(module))
    repo = dest / "compiler"
    scaffold.create(repo, target=design.name, flavor="xdsl", levels=["commands", "isa"], design=SPEC,
                    input="merlin.placed")
    previous = json.loads((source / path / "compile/commands/command-schedules.json").read_bytes())
    passes = [{"name": row["pass"], "after": "commands", "library": row["implementation"]["library"]}
              for row in previous["passes"]]
    write_pretty_json(repo / "dialect/transforms/pipeline.json", {"schema": hooks.PIPELINE_SCHEMA, "passes": passes})
    record = compile_mixed(placed, SPEC, matrix / "compile", command_passes=load_pipeline(repo))
    run(harness(path / "trips-7"), matrix / "compile" / record["artifact"], matrix / "trips-7", "replay")

    path = Path("rolling-command-replay/stride2-narrow/forward")
    program = FrontendProgram.from_prepared_ir("forward", (source / path.parent / "received.mlir").read_text())
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["direct_convolution"]}}}}
    lowered = lower_prepared(program, [design], plan, supports_region=supports_region)
    write([lowered], dest / path.parent, plan)
    inputs = harness(path)
    for route in ("rolling", "rolling_grouped"):
        folder = dest / path / route
        record = compile_mixed(dest / path / "interface.mlir", SPEC, folder, convolution=route)
        run(inputs, folder / record["artifact"], folder, "run")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    replay(**vars(parser.parse_args()))
