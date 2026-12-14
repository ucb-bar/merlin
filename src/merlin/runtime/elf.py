"""Replay a self-checking RV64 harness on the selected runtime engines."""

from pathlib import Path
from shutil import copy2

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.oot.engines import Job, Outcome, select


def replay_elf(elf, target, engines, out, *, sha256=None, design=None, tools=None, timeout_s=120):
    """Run identical ELF bytes on every named engine and retain each receipt.

    The ELF must report its result using Merlin's numerical harness protocol.
    The functional engine supplies a correctness result without a cycle measurement.
    """
    elf = Path(elf).resolve(strict=True)
    out = Path(out).resolve()
    names = tuple(engines)
    if not names or len(set(names)) != len(names):
        raise ValueError("select distinct simulator engines")
    digest = sha256_file(elf)
    if sha256 is not None and digest != sha256:
        raise ValueError("ELF hash differs from the expected artifact")
    choices = [select(target, engine=name, tools=tools, design=design) for name in names]
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for choice in choices:
        engine = choice.engine
        destination = out / engine.name
        destination.mkdir()
        executable = destination / elf.name
        copy2(elf, executable)
        if sha256_file(executable) != digest:
            raise ValueError("ELF bytes changed while preparing the replay")
        outcome = Outcome(elf.stem, "", {}, False)
        with engine.hold(label=f"ELF replay: {elf.name}"):
            engine.execute(tools, [Job(executable, destination, target, outcome)], timeout_s)
        results.append({
            "engine": engine.name, "fidelity": engine.fidelity, "passed": outcome.passed,
            "timed_cycles": None if engine.fidelity == "functional" else outcome.cycles,
            "detail": outcome.detail, "engine_build": choice.engine_build, "profile": outcome.profile,
        })
    report = {"elf_sha256": digest, "runs": results}
    write_pretty_json(out / "elf-replay.json", report)
    return report
