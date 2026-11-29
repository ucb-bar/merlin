"""Grade complete prepared phases on the stored inputs and independent outputs of an admitted bundle."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from merlin.api import load_bundle, prepare
from merlin.common import cache
from merlin.compiler.frontend import ir
from merlin.oot.grading import forbidden
from merlin.oot.grading import run as execution
from merlin.oot.grading.probe import Program, _jail, _run
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import load
from merlin.verification import reference
from merlin.verification.numerical import FloatPolicy, load_program

#: The harness of ``merlin oot run`` with one step before the timed call: :data:`PREPARE` fills the
#: outputs. The anchor is the line that starts the clock.
_CLOCK = "  uint64_t start = cycle();"
PREPARE = "  merlin_prepare();\n"


def harness(dest, params, inputs, goldens, policy: FloatPolicy = FloatPolicy()):
    """Embed the captured bytes in the ELF. Compare integer and boolean outputs byte for byte, and
    ``f32``/``f64`` outputs under ``policy`` (:func:`float_check`), as ``merlin.verification`` does.

    ``capture.bin`` holds the inputs and the expected outputs once; the ELF reads them with
    ``.incbin``. The outputs themselves are zero-initialized arrays (no bytes in the ELF) that
    ``merlin_prepare()`` sets to the complement of their expected bytes before the clock starts, so
    every output byte starts different from its golden, including zero and NaN results.
    """
    if not goldens:
        raise ValueError("whole-phase grading needs at least one stored result")
    if _CLOCK not in execution.HARNESS:
        raise RuntimeError("merlin oot run's harness changed: whole-phase grading cannot place merlin_prepare()")
    asm, declarations, checks, call, prepare_lines = [], [], [], [], []
    payload = dest / "capture.bin"
    with payload.open("wb") as stream:

        def embed(name, value):
            count, offset = value.nbytes, stream.tell()
            value.tofile(stream)
            asm.extend([".section .rodata", ".balign 64", f".globl {name}", f"{name}:"])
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
                declarations.append(
                    f"static unsigned char {name}[{max(value.nbytes, 1)}] __attribute__((aligned(64)));"
                )
                prepare_lines.append(
                    f"  for (size_t i = 0; i < {value.nbytes}; ++i) "
                    f"{name}[i] = (unsigned char)~{name}_expected[i];\n"
                )
                if value.dtype in FLOAT_CTYPES:
                    checks.append(float_check(name, value, policy))
                else:
                    checks.append(
                        f"  for (size_t i = 0; i < {value.size}; ++i)\n"
                        f"    for (size_t j = 0; j < {value.itemsize}; ++j) {{\n"
                        f"      size_t offset = i * {value.itemsize} + j;\n"
                        f"      if ({name}[offset] != {name}_expected[offset]) {{ ++bad; break; }}\n    }}\n"
                    )
            else:
                embed(name, value)
    declarations.append("static void merlin_prepare(void) {\n" + "".join(prepare_lines) + "}")
    sources = [dest / "harness.c", dest / "capture.S"]
    sources[1].write_text("\n".join(asm) + "\n")
    # merlin.c passes one RV64 pointer per tensor. Byte arrays preserve every storage representation.
    prototype = (
        "void forward("
        + ", ".join("void *" if p.output else "const void *" for p in params)
        + ")"
    )
    template = execution.HARNESS.replace(_CLOCK, PREPARE + _CLOCK, 1)
    sources[0].write_text(
        "#include <stddef.h>\n"
        + template.format(
            name="whole phase",
            prototype=prototype,
            arrays="\n".join(declarations),
            call=", ".join(call),
            checks="".join(checks),
            marker=execution.MARKER,
        )
    )
    return sources


FLOAT_CTYPES = {np.dtype(np.float32): "float", np.dtype(np.float64): "double"}


def float_check(name: str, value: np.ndarray, policy: FloatPolicy) -> str:
    """C that adds one mismatch when a float output fails ``policy`` (``numerical.compare``).

    Agreement is exact bits, or: the same non-finite values at the same places, and over the
    finite pairs a cosine of at least ``policy.min_cosine`` and a relative L2 error of at most
    ``policy.max_rel_l2``. The harness has no libm, so both are compared squared, in double.
    The stored outputs come from the framework's own kernels: a compiler that follows the IR
    exactly can still differ from them in the last bits (summation order, ``exp``), which
    ``merlin.verification`` accepts under the same policy.
    """
    ctype, c2, r2 = FLOAT_CTYPES[value.dtype], policy.min_cosine**2, policy.max_rel_l2**2
    return (
        f"  {{\n    const {ctype} *a = (const {ctype} *){name}, *e = (const {ctype} *){name}_expected;\n"
        f"    double ae = 0, aa = 0, ee = 0, dd = 0; int exact = 1, nonfinite = 0;\n"
        f"    for (size_t i = 0; i < {value.size}; ++i) {{\n"
        f"      for (size_t j = 0; j < sizeof({ctype}); ++j)\n"
        f"        if (((const unsigned char *)(a + i))[j] != ((const unsigned char *)(e + i))[j]) exact = 0;\n"
        f"      double x = a[i], y = e[i];\n"
        f"      int fx = x - x == 0, fy = y - y == 0;  /* finite: inf - inf and NaN are NaN */\n"
        f"      if (!fx || !fy) {{\n"
        f"        int same = (x != x && y != y) || x == y;\n"
        f"        if (!same) nonfinite = 1;\n"
        f"        continue;\n      }}\n"
        f"      ae += x * y; aa += x * x; ee += y * y; dd += (x - y) * (x - y);\n    }}\n"
        f"    int cosine = aa * ee == 0 ? dd == 0 : ae >= 0 && ae * ae >= {c2!r} * aa * ee;\n"
        f"    int rel = dd <= {r2!r} * (ee == 0 ? 1.0 : ee);\n"
        f"    if (!exact && (nonfinite || !cosine || !rel)) ++bad;\n  }}\n"
    )


def tidy(dest: Path, passed: bool, *, keep: bool = False) -> bool:
    """Shrink a graded phase's directory; True when its ELF and objects were removed.

    ``capture.bin`` goes as soon as the phase ran: the ELF holds the same bytes, and the bundle
    regenerates it. A passing phase then keeps only its records (as ``merlin oot run`` does); a
    failing one keeps its ELF, linked into the shared cache so identical ELFs share their bytes.
    ``keep``, ``$MERLIN_OOT_KEEP=1`` and a final tier (``MERLIN_FINAL=1``) keep everything.
    """
    if keep or os.environ.get(execution.KEEP_ENV) == "1" or os.environ.get("MERLIN_FINAL") == "1":
        return False
    if not dest.is_dir():
        return False
    (dest / "capture.bin").unlink(missing_ok=True)
    if passed:
        execution._thin(dest)
        return True
    for elf in dest.glob("*.elf"):
        cache.store(elf, adopt=True)  # the ELF and the object become one inode
    return False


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
    keep=False,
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
    policy = forbidden.load(manifest.target, design)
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
        forbidden.fail_outcome(result, out / f"phase-{index}" / "compile", policy, plan)
        result.pruned = tidy(out / f"phase-{index}", result.passed, keep=keep)
        report.results.append(result)
    verdict = execution.verdict(report)
    verdict.update(
        bundle_sha256=digest,
        workload=admitted.workload,
        programs=report.programs,
        oracle=("stored outputs per captured phase: integers byte for byte, floats under "
                f"merlin.verification's float policy {FloatPolicy()}"),
        out=str(out),
    )
    return verdict
