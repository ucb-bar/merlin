"""Limit how much the code of a compiled program grows with its tensors.

A compiler that writes out one command per tile, instead of a loop, computes the right result and produces code in
proportion to the tensor. This check compiles the same computation at two sizes and compares the bytes of
instructions and constants.

The sides of the large program are 4 times as long as those of the small one, so it needs at least 16 times the
commands. Loops keep the size about the same, and writing out only one dimension makes it 4 times as large. The limit
is half of that. The small program already spans 8 tiles, because shorter ones need fewer loops and less code.
"""

import json
import subprocess
import tempfile
from pathlib import Path

from xdsl.dialects.builtin import IntegerType, TensorType

from merlin.common import cpu_pool
from merlin.compiler.interface import regions
from merlin.contracts import load_design
from merlin.oot.grading import run as execution
from merlin.oot.grading.host_work import READELF, SECTION
from merlin.oot.grading.input import compile_case, design_path
from merlin.oot.grading.probe import PROGRAMS, Program, _run
from merlin.oot.repository import forms
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import load
from merlin.runtime.abi import signature

TILES = 8, 32
LIMIT = 2.0
PRODUCTS = ("matmul", "matmul_bias", "matmul_chain")


def computations(design, manifest, path: Path | None = None) -> dict:
    """``{name: side -> Program}`` for each product form and region mapping that ``manifest`` accepts, where ``side`` is
    the length of every dimension. ``path`` selects the design for the compiler, as it does when grading."""

    def product(kind):
        def program(side):
            if not forms.is_form(kind):
                text = PROGRAMS[kind](side, side, side)
            else:
                batch = {"batch": 2} if "batched" in forms.parse_form(kind) else {}
                text = (forms.placed_program(kind, side, side, side, design=design, **batch) if manifest.outlined_dispatches
                        else forms.program(kind, side, side, side, unit=design.name, **batch))
            return Program("forward", text, {}, kind, design=path, interface=manifest.outlined_dispatches)
        return program

    def region(mapping):
        return lambda side: Program("forward", region_program(design, mapping, side), {}, "dispatch_region",
                                    design=path, interface=True)

    fixed = {"dispatch_tile", "dispatch_elementwise", "dispatch_region"}  # a form of one tile has no other size
    found = {kind: product(kind) for kind in manifest.accepts
             if kind in PRODUCTS or forms.is_form(kind) and kind not in fixed}
    if "dispatch_region" in manifest.accepts:
        found |= {mapping: region(mapping) for mapping in manifest.region_mappings}
    return found


def region_program(design, mapping: str, side: int) -> str:
    """Copy a square, or weigh and add each three neighbouring rows of one, with the mapping's first exit."""
    row = design.software["region_mappings"][mapping]
    exit = next(iter(design.software.get("readout_bindings", {}).get(mapping, (regions.COPY,))))
    if exit == regions.COPY:
        taps, matrix, source, weight, element = [], ((1, 0), (0, 1)), (side, side), 1, IntegerType(8)
    else:
        taps, matrix, source = [3], ((1, 0, 1), (0, 1, 0)), (side + 2, side)
        weight = min(2, row["weights"][1])
        element = IntegerType(design.numerics["formats"][row["inputs"][-1]]["bits"])
    body = regions.emit(design, (side, side), taps, [regions.Access(0, matrix, (0, 0), weight)],
                        [TensorType(element, source)], exit=exit)
    return forms.region_program(design, mapping, body)


def check(repo: Path, *, design: Path | None = None, tools=None, jail=None, timeout_s: float = 60.0,
          jobs: int | None = None) -> list[dict]:
    """One graded check for each computation."""
    manifest, plan = load(repo), resolve(repo)
    loaded = load_design(design_path(manifest.target, design))
    tools = tools or execution.Tools.find(repo=repo)
    tile = max(extent for row in loaded.software["mappings"].values() for extent in row["tile"])
    sides = [tiles * tile + 1 for tiles in TILES]  # both end in a partial tile
    found = computations(loaded, manifest, design)

    def measure(name):
        with cpu_pool.slot(label=f"code growth {name}"):
            sizes = [_size(repo, manifest, plan, found[name](side), tools, jail, timeout_s) for side in sides]
        errors = [f"side {side}: {size}" for side, size in zip(sides, sizes) if isinstance(size, str)]
        if errors:
            passed, detail = False, "; ".join(errors)
        else:
            small, large = sizes
            passed = large <= LIMIT * small
            detail = (f"{small} bytes of instructions and constants where each dimension is {sides[0]}, and {large} where "
                      f"it is {sides[1]}: {large / small:.2f} times as many (limit {LIMIT})")
            if not passed:
                detail += (". The code grows with the tensor (fix: put the repeated commands in counted loops, and compute "
                           "their addresses there instead of storing a table)")
        return {"name": f"code growth of {name}", "passed": passed, "detail": detail}

    return execution.ordered(measure, found, execution.jobs_for(len(found), jobs))


def _size(repo, manifest, plan, program, tools, jail, timeout_s) -> int | str:
    """The bytes that the compiled ``program`` loads into memory, without zeroed buffers, or why it has none."""
    with tempfile.TemporaryDirectory(prefix="merlin-oot-growth-", ignore_cleanup_errors=True) as work:
        out = Path(work) / "out"
        out.mkdir()
        error = compile_case(_run, manifest.compile, repo, plan, program, Path(work) / "forward.mlir", out, timeout_s,
                             jail, tools.compile_env())
        if error:
            return f"compile: {error}"
        record = json.loads((out / "compile.json").read_text())
        try:
            artifact, _ = execution._grading_artifact(out, record, len(signature(program.text)), tools, repo)
        except ValueError as exc:
            return f"artifact: {exc}"
        if artifact.suffix != ".o":
            source, artifact = artifact, Path(work) / "forward.o"
            built = subprocess.run([tools.cc, *tools.cflags, "-c", source, "-o", artifact], capture_output=True, text=True)
            if built.returncode:
                return f"assemble: {built.stderr[-500:]}"
        sections = subprocess.run([tools.bin / READELF, "-SW", artifact], capture_output=True, text=True, check=True).stdout
    return sum(int(size, 16) for kind, _, size, flags in SECTION.findall(sections) if "A" in flags and kind != "NOBITS")
