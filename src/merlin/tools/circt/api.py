"""Extract RTL facts from elaborated FIRRTL or generic HW IR, and inspect them."""

from __future__ import annotations

from pathlib import Path

from merlin.tools.circt import compute, decode, hierarchy, operands, storage
from merlin.tools.circt.dataflow import Flow, parse_sources
from merlin.tools.circt.facts import FactSet
from merlin.tools.circt.ir import Design
from merlin.tools.circt.lower import lower, sha256
from merlin.tools.circt.report import render, show as show_text
from merlin.tools.circt.sources import Sources


def extract(*, top: str, out: Path, source_root: Path, fir: Path | None = None, hw: Path | None = None,
            commands: list[str] = (), name: str | None = None, firtool: str | None = None,
            circt_opt: str | None = None) -> FactSet:
    """Write ``facts.json`` and ``report.html`` to ``out`` and return the facts.

    ``fir`` is lowered with CIRCT first. ``hw`` is already generic HW IR with locations.
    ``commands`` name command sources as ``PATH:PORT`` or ``PATH:PREFIX*``.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (fir is None) == (hw is None):
        raise ValueError("pass exactly one of fir or hw")
    if fir is not None:
        lowered = lower(Path(fir), top, out, firtool=firtool, circt_opt=circt_opt)
        generic, inputs = lowered.generic, dict(lowered.inputs)
    else:
        generic = Path(hw)
        inputs = {"hw": {"path": str(generic.resolve()), "sha256": sha256(generic)}, "top": top}
    inputs.update({"source_root": str(Path(source_root).resolve()), "commands": list(commands)})

    design = Design.load(generic, top)
    sources = Sources(source_root)
    facts = FactSet(name or top, top, inputs)
    if commands:
        flow = Flow(design, parse_sources(design, list(commands)))
        decoded = decode.extract(design, flow, sources)
        facts.facts += decoded
        facts.facts += operands.extract(design, flow, sources, decoded)
    facts.facts += storage.extract(design, sources)
    facts.facts += compute.extract(design)
    facts.facts += hierarchy.extract(design, sources)
    facts.write(out / "facts.json")
    (out / "report.html").write_text(render(facts, sources))
    return facts


def load(out: Path) -> tuple[FactSet, Sources]:
    facts = FactSet.read(Path(out) / "facts.json")
    return facts, Sources(Path(facts.inputs["source_root"]))


def show(out: Path, fact_id: str) -> str:
    facts, sources = load(out)
    return show_text(facts, facts.get(fact_id), sources)
