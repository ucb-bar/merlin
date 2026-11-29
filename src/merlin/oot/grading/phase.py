"""Grade complete prepared phases on the stored inputs and independent outputs of an admitted bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from merlin.api import load_bundle, prepare
from merlin.compiler.frontend import ir
from merlin.oot.grading import run as execution
from merlin.oot.grading.probe import Program, _jail, _run
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import load
from merlin.verification import reference
from merlin.verification.numerical import load_program


def harness(dest, params, inputs, goldens):
    """Embed the captured bytes in the ELF. Compare each output element, including float bits."""
    if not goldens:
        raise ValueError("whole-phase grading needs at least one stored result")
    asm, declarations, checks, call = [], [], [], []
    payload = dest / "capture.bin"
    with payload.open("wb") as stream:

        def embed(name, value, writable=False):
            section = ".data" if writable else ".section .rodata"
            count, offset = value.nbytes, stream.tell()
            value.tofile(stream)
            asm.extend([section, ".balign 64", f".globl {name}", f"{name}:"])
            if count:
                asm.append(
                    f".incbin {json.dumps(str(payload.resolve()), ensure_ascii=False)}, {offset}, {count}"
                )
            else:
                asm.append(".byte 0")
            declarations.append(f"extern unsigned char {name}[];")

        for i, (param, value) in enumerate(
            zip(params, [*inputs, *goldens], strict=True)
        ):
            if param.shape != value.shape or value.dtype != reference.storage_dtype(
                param.element
            ):
                raise ValueError(
                    f"captured tensor {i} differs from the compiled phase signature"
                )
            name = f"merlin_arg{i}"
            call.append(name)
            if param.output:
                embed(name + "_expected", value)
                # Every output byte starts different from its golden, including zero/NaN results.
                embed(
                    name,
                    np.bitwise_not(np.frombuffer(value.tobytes(), dtype=np.uint8)),
                    writable=True,
                )
                checks.append(
                    f"  for (size_t i = 0; i < {value.size}; ++i)\n"
                    f"    for (size_t j = 0; j < {value.itemsize}; ++j) {{\n"
                    f"      size_t offset = i * {value.itemsize} + j;\n"
                    f"      if ({name}[offset] != {name}_expected[offset]) {{ ++bad; break; }}\n    }}\n"
                )
            else:
                embed(name, value)
    sources = [dest / "harness.c", dest / "capture.S"]
    sources[1].write_text("\n".join(asm) + "\n")
    # merlin.c.v1 passes one RV64 pointer per tensor. Byte arrays preserve every storage representation.
    prototype = (
        "void forward("
        + ", ".join("void *" if p.output else "const void *" for p in params)
        + ")"
    )
    sources[0].write_text(
        execution.HARNESS.format(
            name="whole phase",
            prototype=prototype,
            arrays="\n".join(declarations),
            call=", ".join(call),
            checks="".join(checks),
            marker=execution.MARKER,
        )
    )
    return sources


def qualify_phase(
    repo: Path,
    bundle: Path,
    *,
    program=None,
    engine=None,
    fidelity=None,
    sandbox=False,
    out=None,
    timeout_s=600.0,
    isa=None,
    tools=None,
    unpinned=False,
    sims=None,
    design=None,
):
    admitted = load_bundle(bundle)
    phases = [p for p in prepare(admitted) if program is None or p.name == program]
    if not phases:
        raise ValueError(f"no captured phase matching {program!r}")
    manifest, plan = load(repo), resolve(repo)
    tools = tools or execution.Tools.find()
    if engine is None and fidelity is None:
        fidelity = "cycle-accurate"
    choice = execution.select(manifest.target, fidelity=fidelity, engine=engine, tools=tools, unpinned=unpinned,
                              sims=sims, design=design)  # fmt: skip
    engine = choice.engine.name
    digest = hashlib.sha256((admitted.path / "bundle.json").read_bytes()).hexdigest()
    out = (
        out or execution.default_out(f"phase-{engine}", int(digest[:8], 16))
    ).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"whole-phase output must be empty: {out}")
    # Inputs and output oracle live outside the candidate. Only the prepared IR goes to compile.
    jail = _jail((admitted.path, out)) if sandbox else None
    env = tools.compile_env()
    report = execution.RunReport.chosen(choice, 0, [], str(out))
    if manifest.build:
        report.build_error = (
            _run(manifest.build, repo, {}, timeout_s * 4, jail, env) or None
        )
    for index, phase in enumerate(phases if not report.build_error else ()):
        captured = load_program(admitted.path, phase.name, io_only=True)
        # Keep compiler-facing filenames independent of the model/phase name.
        text = phase.prepared_text
        if phase.entry != "forward":
            from xdsl.dialects.builtin import StringAttr

            module = phase.module.clone()
            ir.entry_function(module).properties["sym_name"] = StringAttr("forward")
            text = ir.print_generic(module)
        case = Program("forward", text, {}, "whole_phase")
        report.programs.append(
            {
                **case.describe(),
                "phase": phase.name,
                "prepared_sha256": phase.prepared_sha256,
                "results": len(captured.goldens),
                "arguments": len(captured.arguments),
            }
        )
        result = execution._one(
            repo,
            manifest.compile,
            plan,
            case,
            index,
            0,
            out / f"phase-{index}",
            tools=tools,
            engine=choice.engine,
            target=manifest.target,
            timeout_s=timeout_s,
            jail=jail,
            env=env,
            isa=isa,
            inputs=captured.arguments,
            goldens=captured.goldens,
        )
        result.program = phase.name
        report.results.append(result)
    verdict = execution.verdict(report)
    verdict.update(
        bundle_sha256=digest,
        workload=admitted.workload,
        programs=report.programs,
        oracle="stored output bytes per captured phase",
        out=str(out),
    )
    return verdict
