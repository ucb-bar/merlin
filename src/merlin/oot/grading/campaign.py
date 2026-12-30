"""Replay historical checks in one boot per slot before full-program evaluation."""

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from merlin.common.cache import tree_digest
from merlin.common.digest import canonical_sha256, sha256_file
from merlin.oot.engines import engine
from merlin.oot.grading import frozen, measurement as m, sequence, session
from merlin.oot.repository import versions
from merlin.runtime.toolchain import Tools


def _check_layout(plan):
    rows, boots = plan["cases"], plan["boots"]
    if (not rows or not boots or len(boots) > plan["hardware"]["run"]["batch"]
            or any(r["tier"] != "historical" or r["protocol"] != m.WARM_PROTOCOL for r in rows)
            or len({r["name"] for r in rows}) != len(rows)):
        raise ValueError("invalid historical panel")
    for boot, indices in zip(boots, sequence.partition(rows, len(boots)), strict=True):
        expected = [dict(name=rows[i]["name"], elf_sha256=rows[i]["elf_sha256"]) for i in indices]
        if boot["guests"] != expected:
            raise ValueError("guest roster or order changed")


def boot_results(directory, plan):
    """Revalidate each slot, then attribute one measurement to each original ELF."""
    _check_layout(plan)
    results, hashes = {}, {}
    for i, boot in enumerate(plan["boots"]):
        dest = directory / "receipts" / f"{i:04d}"
        source = dest / "result.json"
        if not source.exists():
            continue
        if sha256_file(directory / f"sequence-{i}.elf") != boot["elf_sha256"]:
            raise ValueError("sequence image changed")
        receipt = m.read(source)
        frozen._validate(receipt, boot, canonical_sha256(plan), plan["hardware"], plan["limit"], dest)
        for guest, cycles in zip(boot["guests"], receipt["guest_cycles"], strict=True):
            results[guest["name"]] = dict(guest, cycles=cycles, passed=True, status="timed",
                                           detail=f"FireSim sequence {i}", boot_sha256=boot["elf_sha256"])
            hashes[guest["name"]] = sha256_file(source)
    return results, hashes


def _preflight(path, boot, simulator, log):
    # The original per-case timing windows were already qualified by frozen.prepare.
    # The multi-program boot checks only execution, with timing disabled.
    argv, _ = simulator._command_prefix(None)
    with log.open("w") as stream:
        subprocess.run([*argv, path], timeout=1800, check=True, stdout=stream, stderr=subprocess.STDOUT)
    sequence.timings(log.read_text(), [g["elf_sha256"] for g in boot["guests"]])


def historical(out, *, execute=False, **inputs):
    plan, tasks, device = frozen.prepare(**inputs)
    chosen = [(p, r) for p, r in tasks if r["tier"] == "historical"]
    rows = [r for _, r in chosen]
    if (not rows or len(rows) != len(m.read(inputs["catalog"])["cases"])
            or not all(m.genuine_cycles(r["model_cycles"]) for r in rows)):
        raise ValueError("require all independent historical checks before hardware replay")
    with m.claim(out):
        tools = Tools.find()
        simulator = engine("spike-timing", plan["target"], sims=inputs["design"] / "sims")
        manifest = out / "plan.json"
        if execute and not manifest.exists():
            raise ValueError("prepare the historical sequences before executing")
        plan.update(cases=rows, boots=[], boot_protocol="merlin.rv64.sequential.v1")
        batch = []
        for i, indices in enumerate(sequence.partition(rows, device.batch)):
            members = [(chosen[k][0], rows[k]["elf_sha256"]) for k in indices]
            guests = [dict(name=rows[k]["name"], elf_sha256=rows[k]["elf_sha256"]) for k in indices]
            path = out / f"sequence-{i}.elf"
            log = out / f"sequence-{i}.log"
            if manifest.exists():
                with TemporaryDirectory(prefix="merlin-recheck-") as tmp:
                    digest = sequence.link(members, Path(tmp) / path.name, tools=tools)
                if sha256_file(path) != digest:
                    raise ValueError("boot differs from the reviewed ELFs")
                sequence.timings(log.read_text(), [d for _, d in members])
            else:
                digest = sequence.link(members, path, tools=tools)
            boot = dict(name=f"boot/{i}", tier="historical", elf_sha256=digest, guests=guests)
            if not manifest.exists():
                _preflight(path, boot, simulator, log)
            boot["local_log_sha256"] = sha256_file(log)
            plan["boots"].append(boot)
            batch.append((i, path, boot))
        _check_layout(plan)
        if manifest.exists() and m.read(manifest) != plan:
            raise ValueError("historical plan changed")
        if not manifest.exists():
            m.write(manifest, plan)
        results, _ = boot_results(out, plan)
        if execute and len(results) != len(rows):
            if results:
                raise ValueError("partial hardware receipts, inspect the previous submission before recovery")
            if os.getenv("MERLIN_ALLOW_FPGA") != "1":
                raise ValueError("hardware evaluation is disabled")
            frozen._submit(batch, device, out, canonical_sha256(plan))
            results, _ = boot_results(out, plan)
        report = frozen.summary(plan, results)
        m.write(out / "status.json", report)
        return report


def _extra_session(run, source, digest, dest, plan):
    if tree_digest(source) != digest:
        raise ValueError("additional session differs from the sealed input")
    verdict = dest / "verdict.json"
    if not verdict.exists():
        with TemporaryDirectory(prefix="merlin-frozen-session-") as tmp:
            repo = Path(tmp)
            versions.extract(run / "oot.git", plan["commit"], repo)
            if m.compiler_identity(repo) != plan["compiler_sha256"]:
                raise ValueError("additional session compiler differs from promotion")
            graded = session.grade(repo, source, out=dest, link_only=True)
            if not graded["passed"]:
                raise ValueError(f"additional session could not be linked: {graded.get('summary')}")
    result = m.read(verdict)
    metrics = result["metrics"]
    artifact, = result["artifacts"]
    if (result["passed"] is not True or result["checks"] or metrics["evaluation"] != "pending_fpga"
            or artifact["kind"] != "session-link" or metrics["session"]["input_sha256"] != digest
            or metrics["session"]["declaration"] != m.read(source / "session.json")):
        raise ValueError("invalid linked session")
    case = metrics["session"]["declaration"]["name"]
    path = frozen._checked_elf(artifact["path"], dest, artifact["sha256"])
    row = dict(name=f"model-session/{case}", tier="model-session", elf_sha256=artifact["sha256"],
               protocol=metrics["invocation_protocol"], model_cycles=None, simulation="not_run")
    frozen._session(path, row, metrics, plan["compiler_sha256"], case)
    return path, row


def models(out, history, *, extra, execute=False, **inputs):
    """This campaign evaluates the declared primary model and the sealed sessions only."""
    plan, tasks, device = frozen.prepare(**inputs)
    panel = m.read(history / "plan.json")
    expected = [r for _, r in tasks if r["tier"] == "historical"]
    if (not expected or panel["cases"] != expected
            or any(panel[k] != v for k, v in plan.items() if k != "cases")):
        raise ValueError("model and historical evaluations must share one frozen compiler and platform")
    results, hashes = boot_results(history, panel)
    if len(results) != len(expected):
        raise ValueError("model replay requires every historical hardware result")
    selected = [(p, r) for p, r in tasks if r["tier"] in ("model-heldout", "model-session")]
    if sorted(r["tier"] for _, r in selected) != ["model-heldout", "model-session"]:
        raise ValueError("require one primary model and one promoted session")
    for i, (source, digest) in enumerate(extra):
        selected.append(_extra_session(inputs["run"], source, digest, out / f"link-{i}", plan))
    if len({r["name"] for _, r in selected}) != len(selected) or len(selected) > device.batch:
        raise ValueError("model set does not fit a single submission or has duplicates")
    plan.update(cases=[r for _, r in selected], historical_plan=canonical_sha256(panel),
                historical_receipts=hashes)
    return frozen._run_plan(out, plan, selected, device, execute=execute)
